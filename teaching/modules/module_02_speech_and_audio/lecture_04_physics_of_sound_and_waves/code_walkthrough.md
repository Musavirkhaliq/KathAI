# Code Walkthrough: Generating Waves and Measuring Relative Digital Levels

This walkthrough demonstrates how to synthesize acoustic waves, simulate simple reflections and noise via superposition, and measure relative digital levels (`dBFS`) on real Kashmiri recordings.

---

## 1. Superposition, Phase Interference, and Harmonics

```python
import numpy as np

sr = 16000  # Playback/array rate in Hz (digital sampling theory comes in Module 03)
t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)

# 1. Pure tone at 200 Hz
tone_200 = 0.4 * np.sin(2 * np.pi * 200 * t)

# 2. Destructive interference (180 degrees = pi radians out of phase)
tone_200_inverted = 0.4 * np.sin(2 * np.pi * 200 * t + np.pi)
canceled = tone_200 + tone_200_inverted  # Max abs ~ 0.0

# 3. Harmonic complex sound (f0 = 150 Hz + 2nd, 3rd, 4th harmonics)
f0 = 150.0
complex_wave = sum(
    (0.5 / k) * np.sin(2 * np.pi * k * f0 * t)
    for k in range(1, 5)
)
```

---

## 2. Simulating Reflection (Echo) and Measuring Relative dBFS

```python
import soundfile as sf

audio, sr = sf.read("kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav")
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Simple single-reflection room simulation (delay = 40 ms, attenuation = 0.45)
delay_samples = int(0.040 * sr)
reflected = np.zeros_like(audio)
reflected[delay_samples:] = 0.45 * audio[:-delay_samples]
received_speech = audio + reflected

# Relative digital RMS and dBFS (never claim calibrated dB SPL without mic calibration!)
rms_orig = np.sqrt(np.mean(audio ** 2))
dbfs_orig = 20.0 * np.log10(max(rms_orig, 1e-12))
print(f"Original digital RMS: {rms_orig:.4f} ({dbfs_orig:.2f} dBFS)")
```
