# Practical Lab 01: Exploring Human Speech

## Objective
Record the **exact same sentence** under five contrasting conditions, inspect your recordings in Python, and compare them against real Kashmiri recordings from the project corpus.

> **Prerequisite Note**: Keep your Python implementation minimal—use only file loading, basic statistics, playback, and waveform plotting.

---

## Part A: Five Classroom / Self-Recording Experiments

Choose one short sentence (4–6 words in Kashmiri, or a shared class sentence) and record it under the following conditions (`.wav` format):

| Experiment ID | Condition | What to Vary | What to Observe |
| :---: | :--- | :--- | :--- |
| **Exp 1** | **Different speakers** | Two or more students say the exact same sentence | Differences in overall waveform shape and amplitude |
| **Exp 2** | **Slow vs. fast speech** | Same speaker says the sentence slowly, then rapidly | Total duration ($T_{\text{dur}}$), pause lengths, compressed word boundaries |
| **Exp 3** | **Quiet vs. noisy room** | Record in silence, then near traffic / fan / chatter | Baseline noise floor during "silent" gaps |
| **Exp 4** | **Different devices** | Laptop microphone vs. mobile phone recording | Sample rate, stereo vs. mono, loudness, channel differences |
| **Exp 5** | **Read vs. spontaneous** | Read the sentence from paper, then say a similar thought naturally | Hesitations, fillers, uneven pacing, coarticulation |

---

## Part B: Minimal Python Comparison Script

Save your recordings in a local folder (e.g., `lab01_recordings/`) and run this script to compare metadata and waveforms side by side with a Kashmiri corpus sample:

```python
#!/usr/bin/env python3
# Practical Lab 01: Comparing Speech Recordings
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

files_to_inspect = [
    # Replace/add your own recorded .wav paths below:
    "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav",
    "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0001.wav",
]

fig, axes = plt.subplots(len(files_to_inspect), 1, figsize=(10, 3 * len(files_to_inspect)))
if len(files_to_inspect) == 1:
    axes = [axes]

print(f"{'Filename':45s} | {'SR (Hz)':>7s} | {'Ch':>2s} | {'Dur (s)':>7s} | {'Peak':>6s} | {'RMS':>6s}")
print("-" * 88)

for ax, path_str in zip(axes, files_to_inspect):
    path = Path(path_str)
    if not path.exists():
        print(f"[SKIP] Missing file: {path}")
        continue

    audio, sr = sf.read(str(path))
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=1)

    dur = len(mono) / sr
    peak = np.max(np.abs(mono))
    rms = np.sqrt(np.mean(mono ** 2))

    print(f"{path.name:45s} | {sr:7d} | {channels:2d} | {dur:7.2f} | {peak:6.3f} | {rms:6.3f}")

    t = np.arange(len(mono)) / sr
    ax.plot(t, mono, linewidth=0.5)
    ax.set_title(f"{path.name} ({sr} Hz, {dur:.2f} s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## Part C: Observation Deliverable

Write a brief (half-page) **Observation Report** answering:
1. Which condition changed the **duration** most dramatically?
2. Which condition made the **"silent" gaps** look non-zero in the waveform?
3. When listening to a Kashmiri corpus sample alongside your own recording, what differences in pacing, clarity, or background acoustics did you notice?
