#!/usr/bin/env python3
"""
Plot: Multimodal Text - Unimodal Speech Residual
=================================================
Plots:
  1. text_residual_timecourse.png  — CLAP Text vs CLAP Text - Wav2Vec (normalized)
  2. text_residual_layer_profile.png — layer profile of residual vs original
  3. text_residual_all_layers.png  — all 12 residual layers timecourse

Usage:
  python plot_results.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from collections import defaultdict

plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 13,
    'axes.labelsize': 12, 'legend.fontsize': 10,
    'figure.dpi': 150,
    'axes.spines.top': False, 'axes.spines.right': False,
})

# ─── DIRECTORIES ──────────────────────────────────────────────────────────────

MULTIMODAL_DIR         = Path("/home/mtech1/Desktop/MEG") / "Multimodal" / "Output"
TEXT_RESIDUAL_DIR      = Path("/home/mtech1/Desktop/MEG") / "Multimodal_Text_Residual" / "Output"
UNIMODAL_SPEECH_DIR    = Path("/home/mtech1/Desktop/MEG") / "Unimodal_Speech" / "Output"
CEIL_DIR               = UNIMODAL_SPEECH_DIR / "noise_ceiling_preds"
PLOTS_DIR              = TEXT_RESIDUAL_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

PRED_DIRS = {
    'clap_text':          MULTIMODAL_DIR    / "meg_predictions",
    'clap_text_residual': TEXT_RESIDUAL_DIR / "meg_predictions",
}

# ─── CONSTANTS ────────────────────────────────────────────────────────────────

N_SUBJECTS     = 27
N_SENSORS      = 208
N_TIMES        = 81
N_LAYERS       = 12
SUBJECTS       = [str(i).zfill(2) for i in range(1, N_SUBJECTS + 1)]
TIME           = np.linspace(-0.2, 0.6, N_TIMES)
CEIL_THRESHOLD = 0.01
BEST_LAYER     = 2   # best layer for CLAP text (from layer profile)


# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def load_ceiling():
    p1 = CEIL_DIR / "ceiling_kfold.npy"
    if p1.exists():
        print("  Using ceiling_kfold.npy")
        return np.load(str(p1))
    ceilings = []
    for i in range(1, N_SUBJECTS + 1):
        p2 = CEIL_DIR / f"subject_{i}_kernel_ridge.npy"
        if p2.exists():
            ceilings.append(np.load(str(p2)))
    if ceilings:
        print(f"  Using {len(ceilings)} subject_*_kernel_ridge.npy files")
        return np.array(ceilings).mean(axis=0)
    pred_files = sorted(CEIL_DIR.glob("predict_*_with_*.npy"))
    if not pred_files:
        raise FileNotFoundError(f"No ceiling files found in {CEIL_DIR}")
    print(f"  WARNING: Using approximate ceiling from {len(pred_files)} predict files.")
    target_preds = defaultdict(list)
    for f in pred_files:
        target = f.stem.split("_with_")[0].replace("predict_", "")
        target_preds[target].append(np.load(str(f)))
    per_subject = [np.array(v).mean(axis=0) for v in target_preds.values()]
    return np.array(per_subject).mean(axis=0).astype(np.float32)


def load_model_corrs(model_name, layer_idx):
    pred_dir  = PRED_DIRS.get(model_name)
    if pred_dir is None:
        return None
    layer_dir = pred_dir / f"{model_name}_L{layer_idx:02d}"
    corrs = []
    for sub in SUBJECTS:
        path = layer_dir / f"corr_sub{sub}.npy"
        if path.exists():
            corrs.append(np.load(str(path)).reshape(N_SENSORS, N_TIMES))
    return np.array(corrs) if corrs else None


# ─── TIMECOURSE ───────────────────────────────────────────────────────────────

def timecourse_normalized(corrs, ceiling):
    ceiling_2d = ceiling.reshape(N_SENSORS, N_TIMES)
    sig_mask   = ceiling_2d > CEIL_THRESHOLD
    sub_tcs    = []
    for sub_corr in corrs:
        norm = np.where(sig_mask, sub_corr / (ceiling_2d + 1e-10), np.nan)
        norm = np.clip(norm, -0.5, 1.0)
        tc   = np.nanmean(norm, axis=0)
        tc   = tc - np.nanmean(tc[:20])
        sub_tcs.append(tc)
    sub_tcs = np.array(sub_tcs)
    return sub_tcs.mean(0), sub_tcs.std(0) / np.sqrt(len(sub_tcs))


def _save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(str(PLOTS_DIR / f"{name}.{ext}"), dpi=150, bbox_inches='tight')
    print(f"  Saved: {PLOTS_DIR}/{name}.png")
    plt.close(fig)


# ─── PLOT 1: TIMECOURSE (best layer) ──────────────────────────────────────────

def plot_timecourse(ceiling):
    print("\nPlotting timecourse (best layer)...")
    fig, ax = plt.subplots(figsize=(9, 4.5))

    for model_name, label, color, ls in [
        ('clap_text',          'Multimodal Text (CLAP)',                   'royalblue', '-'),
        ('clap_text_residual', 'Multimodal Text - Unimodal Speech (Wav2Vec)', 'steelblue', '--'),
    ]:
        corrs = load_model_corrs(model_name, BEST_LAYER)
        if corrs is None:
            print(f"  WARNING: {model_name} L{BEST_LAYER:02d} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=color, linewidth=2,
                linestyle=ls, label=f"{label} (L{BEST_LAYER})")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.15, color=color)
        peak_idx = np.argmax(np.where(TIME >= 0, mean_tc, -999))
        print(f"  {label}: peak={TIME[peak_idx]:.3f}s  max={mean_tc[peak_idx]:.4f}")

    ax.axvline(0,    linestyle='--', color='gray',   alpha=0.6, linewidth=1)
    ax.axvline(0.2,  linestyle=':',  color='gray',   alpha=0.4, linewidth=1)
    ax.axhline(0,    linestyle='-',  color='gray',   alpha=0.3, linewidth=0.8)
    ax.set_xlabel("Time relative to word onset (s)")
    ax.set_ylabel("Normalized Predictivity")
    ax.set_title("Impact of Removing Speech from Multimodal Text Embeddings\n"
                 f"N={N_SUBJECTS} subjects, ±SEM")
    ax.legend(loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    plt.tight_layout()
    _save(fig, "text_residual_timecourse")


# ─── PLOT 2: LAYER PROFILE ────────────────────────────────────────────────────

def plot_layer_profile(ceiling):
    print("\nPlotting layer profiles (original vs residual)...")
    fig, ax = plt.subplots(figsize=(9, 4.5))

    for model_name, label, color, marker in [
        ('clap_text',          'Multimodal Text (CLAP)',                      'royalblue', 'o'),
        ('clap_text_residual', 'Multimodal Text - Unimodal Speech (Wav2Vec)', 'steelblue', 's'),
    ]:
        means, sems = [], []
        for layer_idx in range(N_LAYERS):
            corrs = load_model_corrs(model_name, layer_idx)
            if corrs is None:
                means.append(np.nan); sems.append(np.nan); continue
            mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
            means.append(mean_tc.mean())
            sems.append(sem_tc.mean())
        layers = list(range(N_LAYERS))
        means  = np.array(means)
        sems   = np.array(sems)
        ax.plot(layers, means, color=color, linewidth=2,
                marker=marker, markersize=6, label=label)
        ax.fill_between(layers, means - sems, means + sems,
                        alpha=0.15, color=color)
        best = int(np.nanargmax(means))
        print(f"  {label}: best=L{best}  mean={means[best]:.4f}")

    ax.axhline(0, linestyle='-', color='gray', alpha=0.3, linewidth=0.8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Normalized Predictivity")
    ax.set_title(f"Layer Profile: CLAP Text vs Residual — N={N_SUBJECTS} subjects, ±SEM")
    ax.legend(loc='upper right')
    ax.set_xticks(list(range(N_LAYERS)))
    ax.set_xticklabels([f"L{i}" for i in range(N_LAYERS)], fontsize=9)
    plt.tight_layout()
    _save(fig, "text_residual_layer_profile")


# ─── PLOT 3: ALL LAYERS TIMECOURSE ────────────────────────────────────────────

def plot_all_layers(ceiling):
    print("\nPlotting all residual layers timecourse...")
    colors = cm.Blues(np.linspace(0.3, 0.95, N_LAYERS))

    fig, ax = plt.subplots(figsize=(11, 5))
    for layer_idx in range(N_LAYERS):
        corrs = load_model_corrs('clap_text_residual', layer_idx)
        if corrs is None:
            print(f"  WARNING: clap_text_residual L{layer_idx:02d} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=colors[layer_idx],
                linewidth=1.5, label=f"L{layer_idx}")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.06, color=colors[layer_idx])

    ax.axvline(0,   linestyle='--', color='gray', alpha=0.6)
    ax.axvline(0.2, linestyle=':',  color='gray', alpha=0.4, linewidth=1)
    ax.axhline(0,   linestyle='-',  color='gray', alpha=0.3, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"CLAP Text Residual All Layers — N={N_SUBJECTS} subjects")
    ax.legend(fontsize=8, ncol=3, loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    plt.tight_layout()
    _save(fig, "text_residual_all_layers")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Plot: Multimodal Text - Unimodal Speech Residual")
    print(f"  Plots output: {PLOTS_DIR}/")
    print(f"  Ceiling dir:  {CEIL_DIR}")
    print("=" * 60)

    print("\nLoading noise ceiling...")
    ceiling = load_ceiling()
    sig = (ceiling > CEIL_THRESHOLD).mean() * 100
    print(f"  mean={ceiling.mean():.4f}  max={ceiling.max():.4f}")
    print(f"  Significant voxels (>{CEIL_THRESHOLD}): {sig:.1f}%")

    print("\nAvailable layers:")
    for model_name in ['clap_text', 'clap_text_residual']:
        avail = sum(1 for l in range(N_LAYERS)
                    if load_model_corrs(model_name, l) is not None)
        print(f"  {model_name}: {avail}/{N_LAYERS} layers")

    plot_timecourse(ceiling)
    plot_layer_profile(ceiling)
    plot_all_layers(ceiling)

    print(f"\n{'='*60}")
    print("Done. Plots saved:")
    for f in sorted(PLOTS_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
