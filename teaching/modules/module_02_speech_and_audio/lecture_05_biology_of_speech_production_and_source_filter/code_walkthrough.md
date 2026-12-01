# Code Walkthrough: Supplied Teaching Resonator Utility

In Lecture 05, students should **not** have to derive digital filter equations (which belong to Module 03). Instead, we inspect how a clean teaching helper wraps a resonator so students can focus on **biological/acoustic inputs and outputs**:

```python
import numpy as np
from scipy.signal import lfilter

def generate_pulse_source(f0: float, duration: float, sr: int = 16000) -> np.ndarray:
    # Generates a simple periodic glottal-like pulse train at fundamental frequency f0
    n_samples = int(duration * sr)
    t = np.arange(n_samples) / sr
    # Smooth impulse-like sum of harmonics (no Fourier math needed to use it)
    max_k = int((sr / 2) // f0)
    source = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, min(max_k, 30) + 1):
        source += (1.0 / k) * np.sin(2 * np.pi * k * f0 * t)
    return source / max(np.max(np.abs(source)), 1e-6)

def apply_vocal_tract_resonator(
    source: np.ndarray,
    formants_hz: list,
    bandwidths_hz: list,
    sr: int = 16000
) -> np.ndarray:
    # Teaching utility: shapes the excitation using resonant peaks (formants)
    out = source.copy()
    for f_res, bw in zip(formants_hz, bandwidths_hz):
        r = np.exp(-np.pi * bw / sr)
        theta = 2 * np.pi * f_res / sr
        a = [1.0, -2.0 * r * np.cos(theta), r * r]
        out = lfilter([1.0], a, out)
    # Normalize safely for playback
    peak = np.max(np.abs(out))
    return (0.5 * out / peak) if peak > 1e-6 else out
```

Notice the direct correspondence with Source-Filter Theory: `generate_pulse_source(...)` creates $E(f)$, and `apply_vocal_tract_resonator(...)` applies $H(f)$!
