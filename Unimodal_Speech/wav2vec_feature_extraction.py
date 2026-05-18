#!/usr/bin/env python3
"""
Wav2Vec2 Feature Extraction for MEG Brain Encoding — OPTIMIZED
===============================================================
Optimizations over original:
  1. GPU support (falls back to CPU if unavailable)
  2. Batch processing (BATCH_SIZE words at once) instead of word-by-word
  3. torch.inference_mode() + torch.cuda.amp for speed
  4. Pre-loads all audio per story once, avoids repeated resampling
  5. Progress bar with accurate ETA

Model: facebook/wav2vec2-base
  - 12 transformer layers, 768-dim hidden states
  - Input: raw audio waveform at 16000Hz
  - Mean pool over time frames → one vector per word per layer

Output:
  notebooks/wav2vec_features.npy
  Shape: np.array (4,) dtype=object
  Each element: dict {layer_idx 0-11: np.array (n_words, 768)}

Usage:
  nohup taskset -c 0-15 python -u wav2vec_feature_extraction.py > wav2vec_log.txt 2>&1 &
  echo $!

Expected time: ~20-40 min (GPU) / 3-5 hours (CPU)
"""

import numpy as np
import torch
import librosa
import pandas as pd
import glob
import time as tm
from pathlib import Path
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────

INPUT_DIR     = Path("/home/mtech1/Desktop/meg_project")
OUTPUT_DIR    = Path("/home/mtech1/Desktop/MEG")
DATA_DIR      = INPUT_DIR  / "data"
NOTEBOOKS_DIR = OUTPUT_DIR  / "Unimodal_Speech" / "Output"
AUDIO_DIR     = DATA_DIR   / "stimuli" / "audio"

WAV2VEC_MODEL_ID = "facebook/wav2vec2-base"
TARGET_SR        = 16000
CLIP_DURATION    = 1.0
N_LAYERS         = 12
BATCH_SIZE       = 32      # words per batch — increase if you have more VRAM

STORIES = {
    0: {"task": 0, "name": "cable_spool_fort", "chunks": list(range(6))},
    1: {"task": 1, "name": "easy_money",       "chunks": list(range(8))},
    2: {"task": 2, "name": "lw1",              "chunks": None},
    3: {"task": 3, "name": "the_black_willow", "chunks": list(range(12))},
}

STORY_WORD_COUNTS = {0: 668, 1: 1503, 2: 2637, 3: 3753}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory/1e9:.1f}GB")

# ─── WORD LIST + ONSETS ───────────────────────────────────────────────────────

def load_word_onsets(story_idx):
    task    = STORIES[story_idx]["task"]
    pattern = str(DATA_DIR / "sub-01" / "ses-0" / "meg" /
                  f"sub-01_ses-0_task-{task}_events.tsv")
    files   = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"events.tsv not found: {pattern}")

    df = pd.read_csv(files[0], sep='\t')
    if 'kind' not in df.columns and 'trial_type' in df.columns:
        parsed = df['trial_type'].apply(
            lambda x: eval(x) if isinstance(x, str) else {}
        )
        df = pd.concat([df.drop(columns=['trial_type']),
                        pd.DataFrame(list(parsed))], axis=1)

    words_df  = df[df['kind'] == 'word'].sort_values('onset').reset_index(drop=True)
    word_list = words_df['word'].tolist()
    onsets    = words_df['onset'].values
    durations = words_df['duration'].values if 'duration' in words_df.columns \
                else np.full(len(words_df), 0.3)
    offsets   = onsets + durations

    n = len(word_list)
    if n != STORY_WORD_COUNTS[story_idx]:
        print(f"  WARNING story {story_idx}: expected {STORY_WORD_COUNTS[story_idx]} words, got {n}")
    print(f"  Story {story_idx}: {n} words loaded")
    return word_list, list(zip(onsets, offsets))


# ─── AUDIO UTILITIES ──────────────────────────────────────────────────────────

def load_and_concat_audio(story_idx):
    info   = STORIES[story_idx]
    name   = info["name"]
    chunks = info["chunks"]

    if chunks is None:
        audio, sr = librosa.load(str(AUDIO_DIR / f"{name}.wav"), sr=None, mono=True)
    else:
        parts = []
        for c in chunks:
            candidates = sorted(AUDIO_DIR.glob(f"{name}_{c}*.wav"))
            if not candidates:
                raise FileNotFoundError(f"Missing chunk {c} for '{name}' in {AUDIO_DIR}")
            part, sr = librosa.load(str(candidates[0]), sr=None, mono=True)
            parts.append(part)
        audio = np.concatenate(parts)

    if sr != TARGET_SR:
        print(f"  Resampling {sr}Hz → {TARGET_SR}Hz...")
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

    print(f"  Story {story_idx} ({name}): {len(audio)/TARGET_SR:.1f}s loaded")
    return audio


def extract_word_clip(audio, onset_sec, offset_sec):
    clip_len     = int(CLIP_DURATION * TARGET_SR)
    onset_sample = int(onset_sec * TARGET_SR)
    raw          = audio[onset_sample : int(offset_sec * TARGET_SR)]
    clip         = np.zeros(clip_len, dtype=np.float32)
    clip[:min(len(raw), clip_len)] = raw[:clip_len]
    return clip


# ─── BATCH FEATURE EXTRACTION ─────────────────────────────────────────────────

@torch.inference_mode()
def extract_batch(clips_batch, model, processor):
    """
    Extract hidden states for a batch of audio clips.
    clips_batch: list of np.array (clip_len,)
    Returns: list of layer reps, each (batch_size, 768)
    """
    inputs = processor(
        clips_batch,
        return_tensors="pt",
        sampling_rate=TARGET_SR,
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    outputs = model(
        **inputs,
        output_hidden_states=True,
        return_dict=True,
    )
    # hidden_states: tuple of 13 — [CNN, L1..L12]
    hidden_states = outputs.hidden_states

    batch_layer_reps = []
    for layer_idx in range(N_LAYERS):
        h = hidden_states[layer_idx + 1]          # (batch, time_frames, 768)
        vec = h.mean(dim=1).cpu().numpy()          # mean pool → (batch, 768)
        batch_layer_reps.append(vec)

    return batch_layer_reps   # list of N_LAYERS arrays, each (batch, 768)


def extract_wav2vec_features_story(story_idx, model, processor, audio):
    word_list, word_onsets = load_word_onsets(story_idx)
    n_words = len(word_list)

    layer_reps = {l: [] for l in range(N_LAYERS)}
    start_time = tm.time()

    # Build all clips first
    all_clips = [
        extract_word_clip(audio, onset, offset)
        for onset, offset in word_onsets
    ]

    # Process in batches
    for batch_start in range(0, n_words, BATCH_SIZE):
        batch_end   = min(batch_start + BATCH_SIZE, n_words)
        clips_batch = all_clips[batch_start:batch_end]

        batch_reps = extract_batch(clips_batch, model, processor)

        for layer_idx in range(N_LAYERS):
            layer_reps[layer_idx].append(batch_reps[layer_idx])

        if (batch_end) % 200 == 0 or batch_end == n_words:
            elapsed   = tm.time() - start_time
            remaining = elapsed / batch_end * (n_words - batch_end)
            print(f"  [{batch_end}/{n_words}] elapsed={elapsed/60:.1f}m  "
                  f"remaining≈{remaining/60:.1f}m")

        # Free GPU cache every few batches
        if device.type == "cuda" and batch_start % (BATCH_SIZE * 8) == 0:
            torch.cuda.empty_cache()

    features = {l: np.vstack(layer_reps[l]) for l in range(N_LAYERS)}
    return features


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Wav2Vec2 Feature Extraction — OPTIMIZED")
    print(f"  Model:      {WAV2VEC_MODEL_ID}")
    print(f"  Device:     {device}")
    print(f"  Batch size: {BATCH_SIZE} words")
    print(f"  Layers:     0-{N_LAYERS-1} (768-dim, mean pooled over time)")
    print(f"  Audio:      {CLIP_DURATION}s clips @ {TARGET_SR}Hz")
    print("=" * 60)

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = NOTEBOOKS_DIR / "wav2vec_features.npy"
    if out_path.exists():
        print(f"\nOutput already exists: {out_path}")
        print("Delete to re-run.")
        return

    print(f"\nLoading Wav2Vec2 model ({WAV2VEC_MODEL_ID})...")
    processor = Wav2Vec2Processor.from_pretrained(WAV2VEC_MODEL_ID)
    model     = Wav2Vec2Model.from_pretrained(WAV2VEC_MODEL_ID).to(device)
    model.eval()
    print("Model loaded.")

    all_features = []
    t_total = tm.time()

    for story_idx in range(4):
        print(f"\n{'─'*50}")
        print(f"Story {story_idx}: {STORIES[story_idx]['name']}")
        t_story = tm.time()

        audio    = load_and_concat_audio(story_idx)
        features = extract_wav2vec_features_story(story_idx, model, processor, audio)
        all_features.append(features)

        print(f"  Story {story_idx} done in {(tm.time()-t_story)/60:.1f} min")
        for l in [0, 6, 11]:
            f = features[l]
            print(f"  L{l:02d}: {f.shape}  mean={f.mean():.4f}  std={f.std():.4f}")

    print(f"\n{'='*60}")
    print(f"All stories done in {(tm.time()-t_total)/60:.1f} min")
    print("Saving...")
    np.save(str(out_path), np.array(all_features, dtype=object))
    print(f"  Saved: {out_path}")

    print("\nVerifying...")
    loaded = np.load(str(out_path), allow_pickle=True)
    for s in range(4):
        print(f"  Story {s}: L6={loaded[s][6].shape}")
    print("\nDone.")


if __name__ == "__main__":
    main()
