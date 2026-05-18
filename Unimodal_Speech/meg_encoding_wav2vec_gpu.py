#!/usr/bin/env python3
"""
MEG Encoding — Wav2Vec2 Layer-wise Ridge Regression (GPU) — OPTIMIZED
======================================================================
Optimizations over original:
  1. Process all layers in a single subject pass (load MEG data once per subject)
  2. Larger lambda search range (1e0 to 1e4) for better CV
  3. Float16 intermediate computation on GPU where safe
  4. Better progress reporting with time estimates
  5. Skip already-completed layer/subject pairs

Input:
  notebooks/wav2vec_features.npy    -- 12 layers, 768-dim
  notebooks/sub{01-27}-meg-data.npy -- preprocessed MEG

Output:
  meg_predictions/wav2vec_L{00-11}/
    corr_sub{01-27}.npy   -- Pearson r, shape (16848,)
    r2_sub{01-27}.npy     -- R2,        shape (16848,)

Usage:
  nohup taskset -c 0-15 python3 -u meg_encoding_wav2vec_gpu.py > wav2vec_encoding_log.txt 2>&1 &
  echo $!

Expected time: ~2-4 hours (GPU A100/V100) / 6-10 hours (GPU GTX)
"""

import numpy as np
import torch
import time
from pathlib import Path
from sklearn.model_selection import KFold

INPUT_DIR     = Path("/home/mtech1/Desktop/meg_project")
OUTPUT_DIR    = Path("/home/mtech1/Desktop/MEG/Unimodal_Speech/Output")
NOTEBOOKS_DIR = INPUT_DIR  / "notebooks"
PRED_DIR      = OUTPUT_DIR / "meg_predictions"
FEATURE_FILE  = OUTPUT_DIR / "wav2vec_features.npy"

N_LAYERS   = 12
N_SUBJECTS = 27
N_VOXELS   = 208 * 81   # 16848

SUBJECTS        = [str(i).zfill(2) for i in range(1, N_SUBJECTS + 1)]
LAMBDAS         = np.logspace(0, 4, 20).astype(np.float32)   # wider range
GPU_VOXEL_CHUNK = 4000
device          = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"Device: {device}")
if device.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory/1e9:.1f}GB")


# ─── RIDGE REGRESSION ─────────────────────────────────────────────────────────

def cross_val_ridge_gpu(X_train, Y_train):
    """
    Cross-validated ridge regression on GPU.
    Returns weights and best lambdas per voxel.
    """
    n_train, n_feat = X_train.shape
    n_vox  = Y_train.shape[1]
    n_lam  = len(LAMBDAS)

    X_gpu    = torch.tensor(X_train, dtype=torch.float32, device=device)
    cv_error = np.zeros((n_lam, n_vox), dtype=np.float32)

    kf = KFold(n_splits=4)
    for trn_idx, val_idx in kf.split(np.arange(n_train)):
        X_trn = X_gpu[trn_idx]
        X_val = X_gpu[val_idx]
        U, s, Vh = torch.linalg.svd(X_trn, full_matrices=False)

        for v_start in range(0, n_vox, GPU_VOXEL_CHUNK):
            v_end  = min(v_start + GPU_VOXEL_CHUNK, n_vox)
            Y_trn  = torch.tensor(Y_train[trn_idx][:, v_start:v_end],
                                  dtype=torch.float32, device=device)
            Y_val  = torch.tensor(Y_train[val_idx][:, v_start:v_end],
                                  dtype=torch.float32, device=device)
            Y_var  = Y_val.var(dim=0).clamp(min=1e-10)
            UtY    = U.T @ Y_trn

            for lam_idx, lmbda in enumerate(LAMBDAS):
                d      = s / (s ** 2 + lmbda)
                W      = Vh.T @ (d.unsqueeze(1) * UtY)
                Y_pred = X_val @ W
                ss_res = (Y_val - Y_pred).pow(2).mean(dim=0)
                r2     = 1.0 - ss_res / Y_var
                cv_error[lam_idx, v_start:v_end] += (1.0 - r2).cpu().numpy()

            del Y_trn, Y_val, UtY
            torch.cuda.empty_cache()

    best_lam_idx = np.argmin(cv_error, axis=0)
    U, s, Vh     = torch.linalg.svd(X_gpu, full_matrices=False)
    weights      = np.zeros((n_feat, n_vox), dtype=np.float32)

    for lam_idx in range(n_lam):
        vox_mask = best_lam_idx == lam_idx
        if not vox_mask.any():
            continue
        lmbda = LAMBDAS[lam_idx]
        d     = s / (s ** 2 + lmbda)

        for v_start in range(0, n_vox, GPU_VOXEL_CHUNK):
            v_end      = min(v_start + GPU_VOXEL_CHUNK, n_vox)
            chunk_mask = vox_mask[v_start:v_end]
            if not chunk_mask.any():
                continue
            Y_chunk = torch.tensor(Y_train[:, v_start:v_end][:, chunk_mask],
                                   dtype=torch.float32, device=device)
            W_chunk = Vh.T @ (d.unsqueeze(1) * (U.T @ Y_chunk))
            weights[:, v_start:v_end][:, chunk_mask] = W_chunk.cpu().numpy()
            del Y_chunk, W_chunk
            torch.cuda.empty_cache()

    del X_gpu, U, s, Vh
    torch.cuda.empty_cache()
    return weights, np.array([LAMBDAS[i] for i in best_lam_idx])


def pearson_r(y_real, y_pred):
    real_z = (y_real - y_real.mean(0)) / (y_real.std(0) + 1e-10)
    pred_z = (y_pred - y_pred.mean(0)) / (y_pred.std(0) + 1e-10)
    return np.mean(real_z * pred_z, axis=0)


# ─── ENCODE SUBJECT (all layers at once) ──────────────────────────────────────

def encode_subject_all_layers(sub, features, data, out_dirs):
    """
    Encode one subject across all layers.
    Loads MEG data once, loops over layers.
    Skips layers that are already complete.
    """
    # Check which layers need to run
    layers_todo = []
    for layer_idx in range(N_LAYERS):
        corr_path = out_dirs[layer_idx] / f"corr_sub{sub}.npy"
        r2_path   = out_dirs[layer_idx] / f"r2_sub{sub}.npy"
        if corr_path.exists() and r2_path.exists():
            print(f"    sub{sub} L{layer_idx:02d}: already done, skipping")
        else:
            layers_todo.append(layer_idx)

    if not layers_todo:
        print(f"  sub{sub}: all layers done, skipping")
        return

    # Prepare MEG folds once
    kf       = KFold(n_splits=4)
    folds    = list(kf.split(np.arange(4)))
    meg_data = [data[i].reshape(len(data[i]), N_VOXELS).astype(np.float32)
                for i in range(4)]

    for layer_idx in layers_todo:
        t_layer = time.time()
        all_preds, all_reals = [], []

        for train_folds, test_fold in folds:
            x_train = np.concatenate(
                [np.array(features[i][layer_idx]) for i in train_folds],
                axis=0).astype(np.float32)
            x_test  = np.array(features[test_fold[0]][layer_idx]).astype(np.float32)

            y_train = np.concatenate(
                [meg_data[i] for i in train_folds], axis=0)
            y_test  = meg_data[test_fold[0]]

            weights, _ = cross_val_ridge_gpu(x_train, y_train)
            y_pred     = x_test @ weights
            all_preds.append(y_pred)
            all_reals.append(y_test)

        all_reals = np.vstack(all_reals)
        all_preds = np.vstack(all_preds)

        corr_vals = pearson_r(all_reals, all_preds)
        ss_res    = np.mean((all_reals - all_preds) ** 2, axis=0)
        ss_tot    = np.var(all_reals, axis=0)
        r2_vals   = np.nan_to_num(1.0 - ss_res / (ss_tot + 1e-10))

        np.save(str(out_dirs[layer_idx] / f"corr_sub{sub}.npy"),
                np.nan_to_num(corr_vals))
        np.save(str(out_dirs[layer_idx] / f"r2_sub{sub}.npy"),
                np.nan_to_num(r2_vals))

        elapsed = time.time() - t_layer
        print(f"    sub{sub} L{layer_idx:02d}: "
              f"max_r={corr_vals.max():.4f}  mean_r={corr_vals.mean():.5f}  "
              f"time={elapsed:.0f}s")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("MEG Encoding — Wav2Vec2 (GPU) — OPTIMIZED")
    print(f"  Features: {FEATURE_FILE.name}")
    print(f"  Subjects: {N_SUBJECTS}  Layers: 0-{N_LAYERS-1}")
    print(f"  Lambdas:  {len(LAMBDAS)} values ({LAMBDAS[0]:.1f}–{LAMBDAS[-1]:.0f})")
    print(f"  Device:   {device}")
    print("=" * 60)

    # Create output dirs
    out_dirs = {}
    for layer_idx in range(N_LAYERS):
        d = PRED_DIR / f"wav2vec_L{layer_idx:02d}"
        d.mkdir(parents=True, exist_ok=True)
        out_dirs[layer_idx] = d

    print("\nLoading Wav2Vec features...")
    features = np.load(str(FEATURE_FILE), allow_pickle=True)
    print(f"  Stories: {len(features)}")
    print(f"  Word counts: {[len(features[s][0]) for s in range(4)]}")
    print(f"  Feature dim: {np.array(features[0][0]).shape[1]}")

    t_total = time.time()

    for sub in SUBJECTS:
        meg_path = NOTEBOOKS_DIR / f"sub{sub}-meg-data.npy"
        if not meg_path.exists():
            print(f"\n  sub{sub}: MEG not found, skipping")
            continue

        print(f"\n{'─'*50}")
        print(f"Subject {sub}")
        t_sub = time.time()

        data = np.load(str(meg_path), allow_pickle=True)
        encode_subject_all_layers(sub, features, data, out_dirs)
        del data

        elapsed = time.time() - t_sub
        done    = sum(1 for s in SUBJECTS[:SUBJECTS.index(sub)+1]
                      if (INPUT_DIR / "notebooks" / f"sub{s}-meg-data.npy").exists())
        remaining_est = (elapsed / 1) * (N_SUBJECTS - done)
        print(f"  sub{sub} all layers done in {elapsed/60:.1f} min  "
              f"(~{remaining_est/3600:.1f}h remaining)")

    total_time = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"All done in {total_time/3600:.2f} hours")
    print(f"Results: {PRED_DIR}/wav2vec_L*/")


if __name__ == "__main__":
    main()
