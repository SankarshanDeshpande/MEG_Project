#!/usr/bin/env python3
"""
synthesize_word_audio.py
Synthesizes each unique word from all 4 stories into isolated .wav files
using gTTS (Google TTS) + ffmpeg for resampling.

Output: /home/mtech1/Desktop/MEG/Multimodal/synthesized_words/{word}.wav
Run: python3 synthesize_word_audio.py
"""

import os
import io
import time
import numpy as np
import pandas as pd
from pathlib import Path
from gtts import gTTS
import subprocess

INPUT_DIR  = Path("/home/mtech1/Desktop/meg_project")
OUTPUT_DIR = Path("/home/mtech1/Desktop/MEG") / "Multimodal" / "Output"
DATA_DIR   = INPUT_DIR / "data"
SYNTH_DIR  = OUTPUT_DIR / "synthesized_words"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR  = 48000   # CLAP expects 48kHz
TARGET_DUR = 48000   # 1 second = 48000 samples

SUBJECT = "01"
STORIES = [0, 1, 2, 3]


def get_all_words():
    all_words = set()
    for task in STORIES:
        events = list(DATA_DIR.glob(
            f"sub-{SUBJECT}/ses-0/meg/*task-{task}*_events.tsv"
        ))
        if not events:
            print(f"  No events.tsv for task {task}, skipping")
            continue
        df = pd.read_csv(events[0], sep='\t')
        for _, row in df.iterrows():
            try:
                desc = eval(row['trial_type'])
                if desc.get('kind') == 'word':
                    word = desc.get('word', '').lower().strip()
                    if word and word.isalpha():
                        all_words.add(word)
            except:
                continue
        print(f"  Story {task}: done")
    print(f"Total unique words: {len(all_words)}")
    return sorted(all_words)


def synthesize_word(word, out_path):
    if out_path.exists():
        return True

    try:
        tts    = gTTS(text=word, lang='en', slow=False)
        mp3_buf = io.BytesIO()
        tts.write_to_fp(mp3_buf)
        mp3_buf.seek(0)

        tmp_mp3 = str(out_path).replace('.wav', '_tmp.mp3')
        with open(tmp_mp3, 'wb') as f:
            f.write(mp3_buf.read())

        cmd = [
            'ffmpeg', '-y',
            '-i', tmp_mp3,
            '-ar', str(TARGET_SR),
            '-ac', '1',
            '-t', '1.0',
            str(out_path)
        ]
        subprocess.run(cmd, capture_output=True)

        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)

        if out_path.exists():
            import soundfile as sf
            audio, sr = sf.read(str(out_path))
            if len(audio) < TARGET_DUR:
                audio = np.pad(audio, (0, TARGET_DUR - len(audio)))
                sf.write(str(out_path), audio, TARGET_SR)
            return True

    except Exception as e:
        print(f"  ERROR on '{word}': {e}")
        return False

    return False


def main():
    print("=" * 60)
    print("Synthesize Word Audio")
    print(f"  Input:  {DATA_DIR}")
    print(f"  Output: {SYNTH_DIR}")
    print("=" * 60)

    print("\nCollecting words from all 4 stories...")
    words = get_all_words()

    remaining = [w for w in words if not (SYNTH_DIR / f"{w}.wav").exists()]
    print(f"Already done: {len(words) - len(remaining)}  |  Remaining: {len(remaining)}")

    print("\nSynthesizing...")
    failed = []
    for i, word in enumerate(remaining):
        out_path = SYNTH_DIR / f"{word}.wav"
        ok = synthesize_word(word, out_path)
        if not ok:
            failed.append(word)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(remaining)} done")
        time.sleep(0.3)

    print(f"\nDone. {len(remaining)-len(failed)} synthesized, {len(failed)} failed.")
    if failed:
        print(f"Failed words: {failed[:20]}")
        with open(SYNTH_DIR / "failed_words.txt", 'w') as f:
            f.write('\n'.join(failed))


if __name__ == "__main__":
    main()
