# Code Walkthrough: Loading and Inspecting a Speech Waveform in Python

**Goal**: Keep code minimal and crystal clear. Students should see how an audio file on disk becomes a Python/NumPy array of numbers with measurable duration, sample count, sampling rate, and amplitude.

---

## 1. Loading an Audio File With `soundfile`

We use the `soundfile` library to read `.wav` or `.flac` files directly into NumPy arrays without hidden modifications:

```python
import numpy as np
import soundfile as sf

audio_path = "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav"

# Load the raw waveform array and its sampling rate
waveform, sample_rate = sf.read(audio_path)

# Inspect basic properties
num_samples = waveform.shape[0]
num_channels = 1 if waveform.ndim == 1 else waveform.shape[1]
duration_sec = num_samples / sample_rate

print(f"File:          {audio_path}")
print(f"Sampling rate: {sample_rate} Hz")
print(f"Channels:      {num_channels} ({'mono' if num_channels == 1 else 'stereo'})")
print(f"Sample count:  {num_samples}")
print(f"Duration:      {duration_sec:.3f} seconds")
print(f"Data type:     {waveform.dtype}")
```

### What Each Line Teaches:
- `sf.read(audio_path)` returns two items:
  1. `waveform`: a NumPy array of numbers representing amplitude over time.
  2. `sample_rate`: how many numbers correspond to 1 second of audio.
- `duration_sec = num_samples / sample_rate` directly applies $T_{\text{dur}} = N / f_s$.

---

## 2. Inspecting Amplitude and Plotting the Waveform

```python
import matplotlib.pyplot as plt

# Simple amplitude statistics
peak_amp = np.max(np.abs(waveform))
rms_amp = np.sqrt(np.mean(waveform ** 2))
print(f"Peak amplitude: {peak_amp:.4f}")
print(f"RMS amplitude:  {rms_amp:.4f}")

# Create a time axis in seconds
time_axis = np.arange(num_samples) / sample_rate

plt.figure(figsize=(10, 3))
plt.plot(time_axis, waveform, linewidth=0.6)
plt.title("First Computational View: Kashmiri Speech Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Normalized Amplitude")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Guiding Questions While Looking at the Plot:
1. Where are the pauses/silences (amplitude close to `0.0`)?
2. Where are the loudest bursts (vowels vs. quiet consonants)?
3. Can you read the words just by looking at the plotted squiggles? *(No—and that visual difficulty is a great intuitive preview of why ASR is hard!)*
