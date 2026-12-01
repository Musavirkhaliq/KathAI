# Practical Lab 04: Exploring the Physics of Sound

**Safety Note**: Always keep headphone/speaker volume at a comfortable low-to-moderate level before playing synthesized pure tones!

---

## Lab Activities

| Experiment | Student Activity |
| :--- | :--- |
| **1. Pure tones** | Generate and listen to sinusoids at $150\text{ Hz}$, $500\text{ Hz}$, $1500\text{ Hz}$, and $4000\text{ Hz}$. |
| **2. Amplitude** | Vary amplitude ($0.05, 0.20, 0.60$) at fixed $440\text{ Hz}$ and observe perceived loudness. |
| **3. Phase** | Sum two $300\text{ Hz}$ tones with $\Delta\phi = 0$, $\Delta\phi = \pi/2$, and $\Delta\phi = \pi$ (cancellation). |
| **4. Harmonics** | Sum $k=1$, then $k=1..3$, then $k=1..8$ harmonics of $f_0 = 150\text{ Hz}$ and hear timbre change. |
| **5. Noise** | Mix a clean Kashmiri clip with controlled white noise at different relative levels. |
| **6. Reverberation** | Add multiple delayed, attenuated reflections to simulate speaking in an echoing hall. |
| **7. RMS / dBFS** | Compare relative RMS and dBFS across Kashmiri clips from different domains. |

---

## Runnable Lab Script (Generates Safe Waveforms & Compares Kashmiri Clips)

```python
#!/usr/bin/env python3
# Practical Lab 04: Exploring the Physics of Sound
from pathlib import Path
import numpy as np
import soundfile as sf

sr = 16000
t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)

# Experiment 3: Phase Interference
w1 = 0.3 * np.sin(2 * np.pi * 300 * t)
for name, phi in [("In-phase (0)", 0.0), ("Quadrature (pi/2)", np.pi / 2), ("Out-of-phase (pi)", np.pi)]:
    combined = w1 + 0.3 * np.sin(2 * np.pi * 300 * t + phi)
    rms = np.sqrt(np.mean(combined ** 2))
    print(f"Phase test [{name:18s}] -> RMS = {rms:.4f}")

# Experiment 7: Relative Digital Levels Across Kashmiri Recordings (dBFS)
samples = [
    "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav",
    "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0001.wav",
]

print("\nRelative Digital Levels (dBFS — uncalibrated digital scale):")
for p_str in samples:
    p = Path(p_str)
    if not p.exists():
        continue
    x, file_sr = sf.read(str(p))
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    rms = np.sqrt(np.mean(x ** 2))
    dbfs = 20.0 * np.log10(max(rms, 1e-12))
    print(f"  {p.name:38s} | RMS = {rms:.4f} | Level = {dbfs:6.2f} dBFS")
```
