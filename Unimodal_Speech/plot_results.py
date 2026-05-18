#!/usr/bin/env python3
"""
Wav2Vec Plotting — Layer Profile + All 12 Layers Timecourse
============================================================
Plots:
  1. wav2vec_layer_profile.png  — mean normalized predictivity per layer
  2. wav2vec_all_layers.png     — timecourse for all 12 layers (like bert_all_layers)

Ceiling loading (3-tier fallback):
  Tier 1: ceiling_kfold.npy          (best — run noise_ceiling_phase2.py)
  Tier 2: subject_{i}_kernel_ridge.npy files
  Tier 3: approximate from predict_*_with_*.npy (Phase 1 outputs — available now)

Usage:
  cd ~/Desktop/MEG/Unimodal_Speech
  python plot_results.py
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict

matplotlib.rcParams.update({
    'font.size':         12,
    'axes.titlesize':    13,
    'axes.labelsize':    12,
    'legend.fontsize':   10,
    'figure.dpi':        150,
    'font.family':       'sans-serif',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

INPUT_DIR  = Path("/home/mtech1/Desktop/meg_project")
OUTPUT_DIR = Path("/home/mtech1/Desktop/MEG") / "Unimodal_Speech" / "Output"
PRED_DIR   = OUTPUT_DIR / "meg_predictions"
CEIL_DIR   = OUTPUT_DIR / "noise_ceiling_preds"
PLOTS_DIR  = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

N_SUBJECTS     = 27
N_SENSORS      = 208
N_TIMES        = 81
N_LAYERS       = 12
SUBJECTS       = [str(i).zfill(2) for i in range(1, N_SUBJECTS + 1)]
TIME           = np.linspace(-0.2, 0.6, N_TIMES)
CEIL_THRESHOLD = 0.01
SMOOTH_SIGMA   = 1.0   # set 0 to disable smoothing


# --- DATA LOADING -------------------------------------------------------------

def load_ceiling():
    # Tier 1: ideal — precomputed ceiling_kfold.npy
    p1 = CEIL_DIR / "ceiling_kfold.npy"
    if p1.exists():
        print("  Using ceiling_kfold.npy")
        return np.load(str(p1))

    # Tier 2: per-subject kernel ridge files
    ceilings = []
    for i in range(1, N_SUBJECTS + 1):
        p2 = CEIL_DIR / f"subject_{i}_kernel_ridge.npy"
        if p2.exists():
            ceilings.append(np.load(str(p2)))
    if ceilings:
        print(f"  Using {len(ceilings)} subject_*_kernel_ridge.npy files")
        return np.array(ceilings).mean(axis=0)

    # Tier 3: approximate from predict_*_with_*.npy (Phase 1 outputs)
    pred_files = sorted(CEIL_DIR.glob("predict_*_with_*.npy"))
    if not pred_files:
        raise FileNotFoundError(
            f"No ceiling or predict files found in:\n  {CEIL_DIR}\n"
            "Run noise_ceiling.py (Phase 1) and noise_ceiling_phase2.py first."
        )
    print(f"  WARNING: ceiling_kfold.npy not found.")
    print(f"  Using approximate ceiling from {len(pred_files)} predict_*_with_*.npy files.")
    print(f"  Run noise_ceiling_phase2.py for accurate normalized plots.")

    target_preds = defaultdict(list)
    for f in pred_files:
        # filename pattern: predict_XX_with_YY.npy
        target = f.stem.split("_with_")[0].replace("predict_", "")
        target_preds[target].append(np.load(str(f)))

    per_subject = [np.array(v).mean(axis=0) for v in target_preds.values()]
    ceiling = np.array(per_subject).mean(axis=0)
    print(f"  Approximate ceiling: mean={ceiling.mean():.4f}  max={ceiling.max():.4f}")
    return ceiling.astype(np.float32)


def load_model_corrs(model_name, layer_idx):
    layer_dir = PRED_DIR / f"{model_name}_L{layer_idx:02d}"
    corrs = []
    for sub in SUBJECTS:
        path = layer_dir / f"corr_sub{sub}.npy"
        if path.exists():
            corrs.append(np.load(str(path)).reshape(N_SENSORS, N_TIMES))
    return np.array(corrs) if corrs else None   # (n_subs, 208, 81)


# --- TIMECOURSE ---------------------------------------------------------------

def smooth(tc):
    if SMOOTH_SIGMA > 0:
        return gaussian_filter1d(tc, sigma=SMOOTH_SIGMA)
    return tc


def timecourse_normalized(corrs, ceiling):
    ceiling_2d = ceiling.reshape(N_SENSORS, N_TIMES)
    sig_mask   = ceiling_2d > CEIL_THRESHOLD
    sub_tcs    = []
    for sub_corr in corrs:
        norm = np.where(sig_mask, sub_corr / (ceiling_2d + 1e-10), np.nan)
        norm = np.clip(norm, -0.5, 1.0)
        tc   = np.nanmean(norm, axis=0)
        tc   = tc - np.nanmean(tc[:20])   # baseline correct
        sub_tcs.append(tc)
    sub_tcs = np.array(sub_tcs)
    return smooth(sub_tcs.mean(0)), smooth(sub_tcs.std(0) / np.sqrt(len(sub_tcs)))


# --- SAVE ---------------------------------------------------------------------

def _save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(str(PLOTS_DIR / f"{name}.{ext}"),
                    dpi=150, bbox_inches='tight')
    print(f"  Saved: {PLOTS_DIR}/{name}.png")
    plt.close(fig)


# --- PLOT 1: LAYER PROFILE ----------------------------------------------------

def plot_wav2vec_layer_profile(ceiling):
    print("\nPlotting Wav2Vec layer profile...")
    color = 'forestgreen'
    means, sems = [], []

    for layer_idx in range(N_LAYERS):
        corrs = load_model_corrs('wav2vec', layer_idx)
        if corrs is None:
            print(f"  WARNING: wav2vec L{layer_idx:02d} not found")
            means.append(np.nan)
            sems.append(np.nan)
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        means.append(mean_tc.mean())
        sems.append(sem_tc.mean())

    layers = list(range(N_LAYERS))
    means  = np.array(means)
    sems   = np.array(sems)
    best   = int(np.nanargmax(means))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(layers, means, color=color, linewidth=2,
            marker='o', markersize=7, zorder=3)
    ax.fill_between(layers, means - sems, means + sems,
                    alpha=0.2, color=color, zorder=2)
    ax.axvline(best, linestyle='--', color=color, alpha=0.6, linewidth=1.2)
    ax.annotate(f'L{best}', xy=(best, means[best]),
                xytext=(best + 0.3, means[best] + 0.003),
                fontsize=10, color=color, fontweight='bold')
    ax.axhline(0, linestyle='-', color='gray', alpha=0.3, linewidth=0.8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Normalized Predictivity")
    ax.set_title(f"Wav2Vec Layer Profile — N={N_SUBJECTS} subjects, ±SEM")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{i}" for i in layers], fontsize=9)
    plt.tight_layout()
    _save(fig, "wav2vec_layer_profile")

    print(f"  Best layer: L{best}  mean={means[best]:.4f}")
    for i, (m, s) in enumerate(zip(means, sems)):
        print(f"  L{i:02d}: mean={m:.4f}  sem={s:.5f}")


# --- PLOT 2: ALL 12 LAYERS TIMECOURSE -----------------------------------------

def plot_wav2vec_all_layers(ceiling):
    print("\nPlotting Wav2Vec all 12 layers timecourse...")
    colors = cm.viridis(np.linspace(0.1, 0.9, N_LAYERS))

    fig, ax = plt.subplots(figsize=(11, 5))
    for layer_idx in range(N_LAYERS):
        corrs = load_model_corrs('wav2vec', layer_idx)
        if corrs is None:
            print(f"  WARNING: wav2vec L{layer_idx:02d} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=colors[layer_idx],
                linewidth=1.5, label=f"L{layer_idx}")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.06, color=colors[layer_idx])

    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.3, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"Wav2Vec All Layers — N={N_SUBJECTS} subjects")
    ax.legend(fontsize=8, ncol=3, loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    plt.tight_layout()
    _save(fig, "wav2vec_all_layers")


# --- MAIN ---------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Wav2Vec Plotting — Layer Profile + All Layers")
    print(f"  Output:    {PLOTS_DIR}/")
    print(f"  Smoothing: sigma={SMOOTH_SIGMA}")
    print("=" * 60)

    print("\nLoading noise ceiling...")
    ceiling = load_ceiling()
    sig = (ceiling > CEIL_THRESHOLD).mean() * 100
    print(f"  mean={ceiling.mean():.4f}  max={ceiling.max():.4f}")
    print(f"  Significant voxels (>{CEIL_THRESHOLD}): {sig:.1f}%")

    avail = sum(1 for l in range(N_LAYERS)
                if (PRED_DIR / f"wav2vec_L{l:02d}").exists())
    print(f"\n  wav2vec: {avail}/{N_LAYERS} layers found")
    if avail == 0:
        print("  ERROR: No wav2vec prediction folders found. Run encoding first.")
        return

    plot_wav2vec_layer_profile(ceiling)
    plot_wav2vec_all_layers(ceiling)

    print(f"\n{'='*60}")
    print("Done. Plots saved:")
    print(f"  {PLOTS_DIR}/wav2vec_layer_profile.png")
    print(f"  {PLOTS_DIR}/wav2vec_all_layers.png")


if __name__ == "__main__":
    main()
