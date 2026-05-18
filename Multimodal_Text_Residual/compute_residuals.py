#!/usr/bin/env python3
"""
Residual Feature Computation: CLAP Text - Wav2Vec
==================================================
Removes the linear contribution of unimodal speech (Wav2Vec2) from
multimodal text (CLAP text) embeddings.

Input:
  MULTIMODAL_DIR/clap_text_features_synth.npy  -- CLAP text, 12 layers
  UNIMODAL_SPEECH_DIR/wav2vec_features.npy     -- Wav2Vec2, 12 layers

Output:
  MULTIMODAL_DIR/clap_text_residual_wav2vec.npy

Usage:
  nohup taskset -c 0-15 python -u compute_residuals.py > residual_log.txt 2>&1 &
  echo $!

Expected time: ~30-60 min (CPU)
"""

import numpy as np
from numpy.linalg import svd
from sklearn.model_selection import KFold
import time
from pathlib import Path

INPUT_DIR           = Path("/home/mtech1/Desktop/meg_project")
UNIMODAL_SPEECH_DIR = Path("/home/mtech1/Desktop/MEG") / "Unimodal_Speech" / "Output"
MULTIMODAL_DIR      = Path("/home/mtech1/Desktop/MEG") / "Multimodal" / "Output"

CLAP_TEXT_FILE = MULTIMODAL_DIR      / "clap_text_features_synth.npy"
WAV2VEC_FILE   = UNIMODAL_SPEECH_DIR / "wav2vec_features.npy"
OUTPUT_DIR  = Path("/home/mtech1/Desktop/MEG") / "Multimodal_Text_Residual" / "Output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "clap_text_residual_wav2vec.npy"

N_LAYERS_CLAP    = 12
N_LAYERS_WAV2VEC = 12
LAMBDAS          = np.logspace(1, 3, 16)


def ridge_svd(X, Y, lmbda):
    U, s, Vt = svd(X, full_matrices=False)
    d = s / (s ** 2 + lmbda)
    return Vt.T @ (np.diag(d) @ (U.T @ Y))


def cross_val_ridge_predict(X_train, Y_train, X_test):
    n_train, n_feat = X_train.shape
    n_out = Y_train.shape[1]
    n_lam = len(LAMBDAS)

    cv_error = np.zeros((n_lam, n_out))
    kf = KFold(n_splits=4)

    for trn_idx, val_idx in kf.split(np.arange(n_train)):
        X_trn, X_val = X_train[trn_idx], X_train[val_idx]
        Y_trn, Y_val = Y_train[trn_idx], Y_train[val_idx]
        Y_var = Y_val.var(axis=0).clip(min=1e-10)
        U, s, Vt = svd(X_trn, full_matrices=False)
        for lam_idx, lmbda in enumerate(LAMBDAS):
            d      = s / (s ** 2 + lmbda)
            W      = Vt.T @ (np.diag(d) @ (U.T @ Y_trn))
            Y_pred = X_val @ W
            ss_res = np.mean((Y_val - Y_pred) ** 2, axis=0)
            cv_error[lam_idx] += 1.0 - ss_res / Y_var

    best_lam_idx = np.argmax(cv_error, axis=0)
    weights = np.zeros((n_feat, n_out))
    for lam_idx in range(n_lam):
        mask = best_lam_idx == lam_idx
        if not mask.any():
            continue
        weights[:, mask] = ridge_svd(X_train, Y_train[:, mask], LAMBDAS[lam_idx])

    return X_test @ weights


def compute_residuals_one_layer(clap_text_stories, wav2vec_stories,
                                 clap_layer_idx, wav2vec_layer_idx):
    kf = KFold(n_splits=4)
    residuals_by_story = [None] * 4

    for train_folds, test_fold in kf.split(np.arange(4)):
        test_idx = test_fold[0]

        X_train = np.concatenate(
            [wav2vec_stories[i][wav2vec_layer_idx] for i in train_folds], axis=0
        ).astype(np.float32)
        X_test = wav2vec_stories[test_idx][wav2vec_layer_idx].astype(np.float32)

        Y_train = np.concatenate(
            [clap_text_stories[i][clap_layer_idx] for i in train_folds], axis=0
        ).astype(np.float32)
        Y_test = clap_text_stories[test_idx][clap_layer_idx].astype(np.float32)

        Y_pred   = cross_val_ridge_predict(X_train, Y_train, X_test)
        residual = Y_test - Y_pred
        residuals_by_story[test_idx] = residual

    return residuals_by_story


def main():
    print("=" * 60)
    print("Residual Computation: CLAP Text - Wav2Vec")
    print(f"  CLAP text:  {CLAP_TEXT_FILE}")
    print(f"  Wav2Vec:    {WAV2VEC_FILE}")
    print(f"  Output:     {OUTPUT_FILE}")
    print("=" * 60)

    if OUTPUT_FILE.exists():
        print(f"\nOutput already exists: {OUTPUT_FILE}")
        print("Delete to re-run.")
        return

    if not CLAP_TEXT_FILE.exists():
        print(f"\nERROR: {CLAP_TEXT_FILE} not found.")
        print("Run clap_feature_extraction_synth.py first.")
        return

    if not WAV2VEC_FILE.exists():
        print(f"\nERROR: {WAV2VEC_FILE} not found.")
        print("Run wav2vec_feature_extraction.py first.")
        return

    print(f"\nLoading CLAP text features...")
    clap_text = np.load(str(CLAP_TEXT_FILE), allow_pickle=True)
    print(f"  Word counts: {[clap_text[s][0].shape[0] for s in range(4)]}")

    print(f"\nLoading Wav2Vec features...")
    wav2vec = np.load(str(WAV2VEC_FILE), allow_pickle=True)
    print(f"  Word counts: {[wav2vec[s][0].shape[0] for s in range(4)]}")

    residual_features = [{} for _ in range(4)]
    t_total = time.time()

    for layer_idx in range(N_LAYERS_CLAP):
        print(f"\nLayer {layer_idx:02d}...")
        t_layer = time.time()

        residuals_by_story = compute_residuals_one_layer(
            clap_text, wav2vec,
            clap_layer_idx=layer_idx,
            wav2vec_layer_idx=layer_idx,
        )

        for story_idx in range(4):
            residual_features[story_idx][layer_idx] = residuals_by_story[story_idx]

        all_res = np.concatenate(residuals_by_story, axis=0)
        orig    = np.concatenate([clap_text[s][layer_idx] for s in range(4)], axis=0)
        print(f"  Original CLAP text: mean={orig.mean():.4f}  std={orig.std():.4f}")
        print(f"  Residual:           mean={all_res.mean():.4f}  std={all_res.std():.4f}")
        print(f"  Variance removed:   {(1 - all_res.var()/orig.var())*100:.1f}%")
        print(f"  Time: {(time.time()-t_layer)/60:.1f} min")

    print(f"\n{'='*60}")
    print(f"All layers done in {(time.time()-t_total)/60:.1f} min")
    print("\nSaving...")
    np.save(str(OUTPUT_FILE), np.array(residual_features, dtype=object))
    print(f"  Saved: {OUTPUT_FILE}")

    print("\nVerifying...")
    loaded = np.load(str(OUTPUT_FILE), allow_pickle=True)
    for s in range(4):
        print(f"  Story {s}: L6={loaded[s][6].shape}")
    print("\nDone. Next: run meg_encoding_clap_residual_gpu.py")


if __name__ == "__main__":
    main()
