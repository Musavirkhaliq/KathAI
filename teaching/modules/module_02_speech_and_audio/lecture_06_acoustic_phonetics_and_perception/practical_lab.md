# Practical Lab 06: Measuring Real Kashmiri Speech

## Objectives
Using Praat (GUI) or `praat-parselmouth` (Python) on **verified Kashmiri speech recordings** (checking language/content so Arabic recitation is excluded):
1. Extract **pitch contours** and **$F_0$ estimates** (marking unvoiced regions as `N/A`, never `0`).
2. Measure **vowel durations** (short vs. long contrasts).
3. Estimate **$F_1$ and $F_2$** at steady vowel midpoints, plus **$F_1/F_2$ trajectories** for dynamic transitions (e.g., palatalization).
4. Measure **Voice Onset Time (VOT)** where clear stop bursts and annotations exist.
5. Visually verify every automatic tracker output and log results using the **16-field Standard Acoustic Measurement Protocol** in `research_connections.md`.

---

## Starter Python Script (Using `praat-parselmouth`)

```python
#!/usr/bin/env python3
# Practical Lab 06: Acoustic Measurement Starter (Requires: pip install praat-parselmouth)
import json
from pathlib import Path
import numpy as np

try:
    import parselmouth
except ImportError:
    raise SystemExit("Please install praat-parselmouth (`pip install praat-parselmouth`) or use Praat GUI.")

wav_path = "kashmiri_dataset/processed/audio/indicvoices_kashmiri/"  # Pick a verified Kashmiri .wav file
# Example workflow on a chosen file & manually verified vowel window [t_start, t_end]:
def extract_protocol_row(
    sample_id: str,
    speaker_id: str,
    dataset_source: str,
    transcript: str,
    phoneme_label: str,
    file_path: str,
    t_start: float,
    t_end: float,
    max_formant_hz: float = 5500.0,
    reviewer: str = "student_name"
):
    snd = parselmouth.Sound(file_path)
    mid = 0.5 * (t_start + t_end)

    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
    f0 = pitch.get_value_at_time(mid)
    f0_hz = None if (f0 is None or np.isnan(f0)) else round(float(f0), 1)

    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant_hz)
    f1 = formant.get_value_at_time(1, mid)
    f2 = formant.get_value_at_time(2, mid)

    return {
        "sample_id": sample_id,
        "speaker_id": speaker_id,
        "dataset_source": dataset_source,
        "transcript": transcript,
        "phoneme_label": phoneme_label,
        "start_time": t_start,
        "end_time": t_end,
        "duration_ms": round((t_end - t_start) * 1000.0, 2),
        "f0_hz": f0_hz,
        "f1_hz": None if np.isnan(f1) else round(float(f1), 1),
        "f2_hz": None if np.isnan(f2) else round(float(f2), 1),
        "measurement_method": "Praat/Parselmouth Burg + Autocorrelation Pitch",
        "analysis_parameters": f"max_formant={max_formant_hz}Hz, n_formants=5, midpoint={mid:.3f}s",
        "quality_flag": "PENDING_VISUAL_CHECK",
        "reviewer": reviewer,
        "observations": "Verify visually in Praat before marking VERIFIED."
    }

print("Protocol helper ready. Supply a verified Kashmiri .wav path and segment timestamps to log measurements.")
```
