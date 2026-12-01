# Code Walkthrough: Measuring Speech With Parselmouth (Praat in Python)

In Practical Lab 06, we use **Praat** (or its Python wrapper `praat-parselmouth`) as an existing scientific measurement tool. We do **not** derive LPC or autocorrelation internals here—those belong to Module 03—but we **must** understand how to configure speaker-appropriate bounds and verify measurements visually.

```python
import parselmouth
import numpy as np

def measure_vowel_segment(wav_path: str, t_start: float, t_end: float, max_formant_hz: float = 5500.0):
    sound = parselmouth.Sound(wav_path)
    segment = sound.extract_part(from_time=t_start, to_time=t_end, preserve_times=True)
    midpoint = 0.5 * (t_start + t_end)

    # Pitch tracking (adjust floor/ceiling to speaker range)
    pitch = segment.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
    f0_val = pitch.get_value_at_time(midpoint)
    f0_hz = None if (f0_val is None or np.isnan(f0_val)) else float(f0_val)

    # Formant tracking (5500 Hz ceiling typical for adult female, 5000 Hz for adult male)
    formant = segment.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant_hz)
    f1_hz = float(formant.get_value_at_time(1, midpoint))
    f2_hz = float(formant.get_value_at_time(2, midpoint))

    return {
        "duration_ms": round((t_end - t_start) * 1000.0, 2),
        "f0_hz": None if f0_hz is None else round(f0_hz, 1),
        "f1_hz": None if np.isnan(f1_hz) else round(f1_hz, 1),
        "f2_hz": None if np.isnan(f2_hz) else round(f2_hz, 1),
    }
```

### Critical Practical Caution (Praat Formant FAQ):
Automatic formant trackers frequently misidentify harmonics as formants or merge $F_1$ and $F_2$ if `maximum_formant` is poorly chosen for the speaker's vocal tract length. **Always inspect suspicious measurements visually against the waveform/spectrum and record a `quality_flag`.**
