# Practical Lab 05: Building a Simplified Human Voice

## Objective
Implement and experiment with a simplified **Source-Filter voice synthesizer** using the supplied resonator utility:
```
  [Pulse Train or Noise Source] ──► [Adjustable Resonance Parameters] ──► [Provided Resonator] ──► [Synthetic Vowel-Like Sound]
```

Independently vary:
1. **Fundamental frequency ($F_0$)** (e.g., `110 Hz` vs. `220 Hz`) while keeping resonances fixed—hear pitch change while vowel identity stays the same!
2. **Resonant frequencies $(F_1, F_2)$** while keeping $F_0 = 130\text{ Hz}$ fixed—hear the *same* glottal source transform into `/i/`-like, `/a/`-like, and `/u/`-like sounds!
3. **Excitation type** (periodic pulse train vs. white noise)—hear voiced vowels vs. whispered/turbulent sounds!
4. **Duration** (`0.15 s` short vs. `0.45 s` long).

---

## Runnable Lab Script

```python
#!/usr/bin/env python3
# Practical Lab 05: Simplified Source-Filter Voice Synthesizer
import numpy as np
import soundfile as sf
from scipy.signal import lfilter
from pathlib import Path

def pulse_source(f0: float, duration: float, sr: int = 16000) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    src = np.zeros(n, dtype=np.float32)
    for k in range(1, 25):
        if k * f0 < sr / 2:
            src += (1.0 / k) * np.sin(2 * np.pi * k * f0 * t)
    return src / max(np.max(np.abs(src)), 1e-6)

def noise_source(duration: float, sr: int = 16000) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0.0, 0.3, size=int(duration * sr)).astype(np.float32)

def simple_resonator(source: np.ndarray, formants_hz, bandwidths_hz=(70, 100, 140), sr: int = 16000):
    y = source.copy()
    for f_hz, bw in zip(formants_hz, bandwidths_hz):
        r = np.exp(-np.pi * bw / sr)
        theta = 2 * np.pi * f_hz / sr
        y = lfilter([1.0], [1.0, -2 * r * np.cos(theta), r * r], y)
    return 0.4 * y / max(np.max(np.abs(y)), 1e-6)

out_dir = Path("lab05_outputs")
out_dir.mkdir(exist_ok=True)

# 1. Same F0=130 Hz, different vocal tract resonances -> different vowels
vowel_configs = {
    "vowel_i_like": [300, 2200, 2900],
    "vowel_a_like": [750, 1150, 2500],
    "vowel_u_like": [320, 850, 2250],
    "central_like": [500, 1500, 2500],
}

src_voiced = pulse_source(f0=130.0, duration=0.45)
for name, fmts in vowel_configs.items():
    wav = simple_resonator(src_voiced, fmts)
    sf.write(out_dir / f"{name}_f0_130.wav", wav, 16000)
    print(f"Saved {name}_f0_130.wav with formants={fmts}")

# 2. Whispered central-like sound (turbulent noise source, same filter)
src_whisper = noise_source(duration=0.45)
wav_whisper = simple_resonator(src_whisper, vowel_configs["central_like"])
sf.write(out_dir / "central_like_whisper.wav", wav_whisper, 16000)
print("Saved central_like_whisper.wav")
```
