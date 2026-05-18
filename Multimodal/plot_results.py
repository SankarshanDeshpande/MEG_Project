#!/usr/bin/env python3
"""
Plotting Script v3 — MEG Brain Encoding Results
================================================
Directory structure:
  INPUT_DIR  = /home/mtech1/Desktop/meg_project
    - notebooks/  (unimodal text BERT predictions + ceiling)

  UNIMODAL_SPEECH_DIR = /home/mtech1/Desktop/MEG/Unimodal_Speech/Output
    - meg_predictions/wav2vec_L*/
    - noise_ceiling_preds/  (ceiling files — shared)

  MULTIMODAL_DIR = /home/mtech1/Desktop/MEG/Multimodal/Output
    - meg_predictions/clap_text_L*/
    - meg_predictions/clap_audio_synth_L*/

Plots generated:
  - fig3_timecourse_raw.png
  - fig3_timecourse_normalized.png
  - fig4_residual.png
  - layer_profiles_all_models.png
  - bert_all_layers.png
  - clap_all_layers.png   (text + audio side by side)
  - all_models_timecourse.png

Usage:
  python plot_results.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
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

INPUT_DIR           = Path("/home/mtech1/Desktop/meg_project")
UNIMODAL_SPEECH_DIR = Path("/home/mtech1/Desktop/MEG") / "Unimodal_Speech" / "Output"
MULTIMODAL_DIR      = Path("/home/mtech1/Desktop/MEG") / "Multimodal" / "Output"

# Prediction directories per model
PRED_DIRS = {
    'bert':                      INPUT_DIR / "meg_predictions",
    'wav2vec':                   UNIMODAL_SPEECH_DIR / "meg_predictions",
    'clap_text':                 MULTIMODAL_DIR / "meg_predictions",
    'clap_audio_synth':          MULTIMODAL_DIR / "meg_predictions",
    'clap_text_residual':        MULTIMODAL_DIR / "meg_predictions",
    'clap_audio_residual_synth': MULTIMODAL_DIR / "meg_predictions",
}

# Ceiling lives in unimodal speech output (already computed there)
CEIL_DIR  = UNIMODAL_SPEECH_DIR / "noise_ceiling_preds"

# Plots saved to a shared output folder
PLOTS_DIR = Path("/home/mtech1/Desktop/MEG") / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────

N_SUBJECTS     = 27
N_SENSORS      = 208
N_TIMES        = 81
SUBJECTS       = [str(i).zfill(2) for i in range(1, N_SUBJECTS + 1)]
TIME           = np.linspace(-0.2, 0.6, N_TIMES)
CEIL_THRESHOLD = 0.01

BEST_LAYERS = {
    'bert':                      4,
    'clap_text':                 2,
    'clap_audio_synth':          1,
    'wav2vec':                   9,
    'clap_text_residual':        2,
    'clap_audio_residual_synth': 1,
}

N_LAYERS_MAP = {
    'bert':                      12,
    'clap_text':                 12,
    'clap_audio_synth':           5,
    'wav2vec':                   12,
    'clap_text_residual':        12,
    'clap_audio_residual_synth':  5,
}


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

    # Fallback: approximate from predict_*_with_*.npy
    pred_files = sorted(CEIL_DIR.glob("predict_*_with_*.npy"))
    if not pred_files:
        raise FileNotFoundError(f"No ceiling files found in {CEIL_DIR}")
    print(f"  WARNING: Using approximate ceiling from {len(pred_files)} predict files.")
    target_preds = defaultdict(list)
    for f in pred_files:
        target = f.stem.split("_with_")[0].replace("predict_", "")
        target_preds[target].append(np.load(str(f)))
    per_subject = [np.array(v).mean(axis=0) for v in target_preds.values()]
    ceiling = np.array(per_subject).mean(axis=0)
    print(f"  Approximate ceiling: mean={ceiling.mean():.4f}")
    return ceiling.astype(np.float32)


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


# ─── TIMECOURSE HELPERS ───────────────────────────────────────────────────────

def timecourse_raw(corrs):
    sub_tcs = []
    for sub_corr in corrs:
        sc = sub_corr.copy()
        for t in range(N_TIMES):
            sc[sc[:, t] < 0, t] = 0
        sub_tcs.append(np.nanmean(sc, axis=0))
    sub_tcs = np.array(sub_tcs)
    return sub_tcs.mean(0), sub_tcs.std(0) / np.sqrt(len(sub_tcs))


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


# ─── FIGURE 3: NORMALIZED ─────────────────────────────────────────────────────

def plot_fig3_normalized(ceiling):
    print("\nPlotting Figure 3 — Normalized...")
    models = [
        ('clap_text',       'Multimodal Text (CLAP)',    'royalblue',   '-'),
        ('clap_audio_synth','Multimodal Speech (CLAP)',  'tomato',      '-'),
        ('bert',            'Unimodal Text (BERT)',       'darkorange',  '--'),
        ('wav2vec',         'Unimodal Speech (Wav2Vec)', 'forestgreen', '--'),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for model_name, label, color, ls in models:
        layer = BEST_LAYERS[model_name]
        corrs = load_model_corrs(model_name, layer)
        if corrs is None:
            print(f"  WARNING: {model_name} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=color, linewidth=2,
                linestyle=ls, label=f"{label} (L{layer})")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.15, color=color)
        peak_idx = np.argmax(np.where(TIME >= 0, mean_tc, -999))
        print(f"  {label}: peak={TIME[peak_idx]:.3f}s  max={mean_tc[peak_idx]:.4f}")
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time relative to word onset (s)")
    ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"Multimodal vs Unimodal — Normalized\nN={N_SUBJECTS} subjects, ±SEM")
    ax.legend(loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    plt.tight_layout()
    _save(fig, "fig3_timecourse_normalized")


# ─── FIGURE 3: RAW ────────────────────────────────────────────────────────────

def plot_fig3_raw():
    print("\nPlotting Figure 3 — Raw correlations...")
    models = [
        ('clap_text',       'Multimodal Text (CLAP)',    'blue',   '-'),
        ('clap_audio_synth','Multimodal Speech (CLAP)',  'red',    '-'),
        ('bert',            'Unimodal Text (BERT)',       'purple', '--'),
        ('wav2vec',         'Unimodal Speech (Wav2Vec)', 'brown',  '--'),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for model_name, label, color, ls in models:
        layer = BEST_LAYERS[model_name]
        corrs = load_model_corrs(model_name, layer)
        if corrs is None:
            print(f"  WARNING: {model_name} not found")
            continue
        mean_tc, sem_tc = timecourse_raw(corrs)
        ax.plot(TIME, mean_tc, color=color, linewidth=1.5,
                linestyle=ls, label=f"{label} (L{layer})")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.12, color=color)
        print(f"  {label}: peak={TIME[np.argmax(mean_tc)]:.3f}s  max={mean_tc.max():.6f}")
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle=':', color='gray', alpha=0.6, linewidth=1)
    ax.set_xlabel("Time relative to word onset (s)")
    ax.set_ylabel("Mean corr")
    ax.set_title(f"Multimodal vs Unimodal — Raw Correlations\nN={N_SUBJECTS} subjects, ±SEM")
    ax.legend(loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    mf = matplotlib.ticker.ScalarFormatter(useMathText=True)
    mf.set_powerlimits((-4, -4))
    ax.yaxis.set_major_formatter(mf)
    ax.yaxis.get_offset_text().set_size(10)
    plt.tight_layout()
    _save(fig, "fig3_timecourse_raw")


# ─── FIGURE 4: RESIDUAL ───────────────────────────────────────────────────────

def plot_fig4(ceiling):
    print("\nPlotting Figure 4 (residual analysis)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    ax = axes[0]
    for model_name, label, color, ls in [
        ('clap_text',         'Multimodal Text (CLAP)',            'royalblue', '-'),
        ('clap_text_residual','Multimodal Text - Unimodal Speech', 'steelblue', '--'),
    ]:
        layer = BEST_LAYERS[model_name]
        corrs = load_model_corrs(model_name, layer)
        if corrs is None:
            print(f"  WARNING: {model_name} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=color, linewidth=2,
                linestyle=ls, label=f"{label} (L{layer})")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.15, color=color)
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Predictivity")
    ax.set_title("Impact of Removing Speech from\nMultimodal Text Embeddings")
    ax.legend(fontsize=9); ax.set_xlim(-0.2, 0.6)

    ax = axes[1]
    for model_name, label, color, ls in [
        ('clap_audio_synth',         'Multimodal Speech (CLAP)',              'tomato', '-'),
        ('clap_audio_residual_synth','Multimodal Speech - Unimodal Text',     'salmon', '--'),
    ]:
        layer = BEST_LAYERS[model_name]
        corrs = load_model_corrs(model_name, layer)
        if corrs is None:
            print(f"  WARNING: {model_name} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=color, linewidth=2,
                linestyle=ls, label=f"{label} (L{layer})")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.15, color=color)
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Predictivity")
    ax.set_title("Impact of Removing Text from\nMultimodal Speech Embeddings")
    ax.legend(fontsize=9); ax.set_xlim(-0.2, 0.6)

    plt.suptitle("Residual Analysis: Asymmetric Knowledge Transfer",
                 y=1.02, fontsize=13)
    plt.tight_layout()
    _save(fig, "fig4_residual")


# ─── LAYER PROFILES ───────────────────────────────────────────────────────────

def plot_layer_profiles(ceiling):
    print("\nPlotting layer profiles...")
    models = [
        ('bert',            'BERT',       'darkorange',  12),
        ('clap_text',       'CLAP Text',  'royalblue',   12),
        ('clap_audio_synth','CLAP Audio', 'tomato',       5),
        ('wav2vec',         'Wav2Vec',    'forestgreen', 12),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (model_name, label, color, n_layers) in zip(axes, models):
        means, sems = [], []
        for layer_idx in range(n_layers):
            corrs = load_model_corrs(model_name, layer_idx)
            if corrs is None:
                means.append(np.nan); sems.append(np.nan); continue
            mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
            means.append(mean_tc.mean())
            sems.append(sem_tc.mean())
        layers = list(range(n_layers))
        means  = np.array(means); sems = np.array(sems)
        ax.plot(layers, means, color=color, linewidth=2, marker='o', markersize=6)
        ax.fill_between(layers, means - sems, means + sems, alpha=0.2, color=color)
        ax.axhline(0, linestyle='-', color='gray', alpha=0.4, linewidth=0.5)
        best = int(np.nanargmax(means))
        ax.axvline(best, linestyle='--', color=color, alpha=0.5, linewidth=1)
        ax.annotate(f'L{best}', xy=(best, means[best]),
                    xytext=(best + 0.3, means[best] + 0.005),
                    fontsize=9, color=color)
        ax.set_xlabel("Layer"); ax.set_ylabel("Mean Normalized Predictivity")
        ax.set_title(label)
        ax.set_xticks(layers)
        ax.set_xticklabels([f"L{i}" for i in layers], fontsize=8)
    plt.suptitle(f"Layer Profiles — N={N_SUBJECTS} subjects, ±SEM", fontsize=13)
    plt.tight_layout()
    _save(fig, "layer_profiles_all_models")


# ─── BERT ALL LAYERS ──────────────────────────────────────────────────────────

def plot_bert_all_layers(ceiling):
    print("\nPlotting BERT all layers...")
    colors = cm.plasma(np.linspace(0.1, 0.9, 12))
    fig, ax = plt.subplots(figsize=(11, 5))
    for layer_idx in range(12):
        corrs = load_model_corrs('bert', layer_idx)
        if corrs is None:
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=colors[layer_idx],
                linewidth=1.5, label=f"L{layer_idx}")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.06, color=colors[layer_idx])
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"BERT All Layers — N={N_SUBJECTS} subjects")
    ax.legend(fontsize=8, ncol=3, loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    plt.tight_layout()
    _save(fig, "bert_all_layers")


# ─── CLAP ALL LAYERS ──────────────────────────────────────────────────────────

def plot_clap_all_layers(ceiling):
    print("\nPlotting CLAP all layers (text + audio)...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))

    # CLAP Text — 12 layers
    ax = axes[0]
    colors_text = cm.Blues(np.linspace(0.3, 0.95, 12))
    for layer_idx in range(12):
        corrs = load_model_corrs('clap_text', layer_idx)
        if corrs is None:
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=colors_text[layer_idx],
                linewidth=1.5, label=f"L{layer_idx}")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.06, color=colors_text[layer_idx])
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"CLAP Text All Layers — N={N_SUBJECTS} subjects")
    ax.legend(fontsize=8, ncol=3, loc='upper right')
    ax.set_xlim(-0.2, 0.6)

    # CLAP Audio — 5 layers
    ax = axes[1]
    colors_audio = cm.Reds(np.linspace(0.3, 0.95, 5))
    for layer_idx in range(5):
        corrs = load_model_corrs('clap_audio_synth', layer_idx)
        if corrs is None:
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=colors_audio[layer_idx],
                linewidth=1.5, label=f"L{layer_idx}")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.08, color=colors_audio[layer_idx])
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"CLAP Audio All Layers — N={N_SUBJECTS} subjects")
    ax.legend(fontsize=8, ncol=1, loc='upper right')
    ax.set_xlim(-0.2, 0.6)

    plt.suptitle("CLAP All Layers", fontsize=13)
    plt.tight_layout()
    _save(fig, "clap_all_layers")


# ─── ALL MODELS BEST LAYER ────────────────────────────────────────────────────

def plot_all_models(ceiling):
    print("\nPlotting all models (best layer)...")
    models = [
        ('clap_text',       'CLAP Text',  'royalblue',   '-',  2.2),
        ('clap_audio_synth','CLAP Audio', 'tomato',      '-',  2.0),
        ('bert',            'BERT',       'darkorange',  '--', 2.0),
        ('wav2vec',         'Wav2Vec',    'forestgreen', '--', 2.0),
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    for model_name, label, color, ls, lw in models:
        layer = BEST_LAYERS[model_name]
        corrs = load_model_corrs(model_name, layer)
        if corrs is None:
            print(f"  WARNING: {model_name} not found")
            continue
        mean_tc, sem_tc = timecourse_normalized(corrs, ceiling)
        ax.plot(TIME, mean_tc, color=color, linewidth=lw,
                linestyle=ls, label=f"{label} (L{layer})")
        ax.fill_between(TIME, mean_tc - sem_tc, mean_tc + sem_tc,
                        alpha=0.12, color=color)
    ax.axvline(0, linestyle='--', color='gray', alpha=0.6)
    ax.axhline(0, linestyle='-',  color='gray', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Predictivity")
    ax.set_title(f"All Models (Best Layer) — N={N_SUBJECTS} subjects")
    ax.legend(loc='upper right')
    ax.set_xlim(-0.2, 0.6)
    plt.tight_layout()
    _save(fig, "all_models_timecourse")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Plotting MEG Encoding Results v3")
    print(f"  Plots output: {PLOTS_DIR}/")
    print(f"  Ceiling dir:  {CEIL_DIR}")
    print("=" * 60)

    print("\nLoading noise ceiling...")
    ceiling = load_ceiling()
    sig = (ceiling > CEIL_THRESHOLD).mean() * 100
    print(f"  mean={ceiling.mean():.4f}  max={ceiling.max():.4f}")
    print(f"  Significant voxels (>{CEIL_THRESHOLD}): {sig:.1f}%")

    print("\nAvailable models:")
    for model, n in N_LAYERS_MAP.items():
        pred_dir = PRED_DIRS.get(model)
        avail    = sum(1 for l in range(n)
                       if pred_dir and (pred_dir / f"{model}_L{l:02d}").exists())
        print(f"  {model}: {avail}/{n} layers  [{pred_dir}]")

    plot_fig3_raw()
    plot_fig3_normalized(ceiling)
    plot_fig4(ceiling)
    plot_layer_profiles(ceiling)
    plot_bert_all_layers(ceiling)
    plot_clap_all_layers(ceiling)
    plot_all_models(ceiling)

    print(f"\n{'='*60}")
    print(f"All plots saved to {PLOTS_DIR}/")
    for f in sorted(PLOTS_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
