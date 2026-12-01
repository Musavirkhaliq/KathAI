#!/usr/bin/env python3
"""
Fixes path resolution (REPO_ROOT), missing imports, and graceful optional-package
handling across L01-L06 notebooks so every code cell runs cleanly from any CWD.
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")

REPO_SETUP = """from pathlib import Path
import sys
REPO_ROOT = Path.cwd().resolve()
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))"""


def patch_nb(rel_path: str, cell_updates: dict):
    nb_path = BASE_DIR / rel_path
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for idx, new_src in cell_updates.items():
        lines = [line + "\n" for line in new_src.strip().splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        nb["cells"][idx]["source"] = lines
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Patched {rel_path}")


# Lecture 01: Fix REPO_ROOT in cells 5 and 10
patch_nb(
    "teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/lecture_01.ipynb",
    {
        5: REPO_SETUP + """
import numpy as np
import soundfile as sf

audio_path = REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav"

# Load the raw waveform array and its sampling rate
waveform, sample_rate = sf.read(str(audio_path))

# Inspect basic properties
num_samples = waveform.shape[0]
num_channels = 1 if waveform.ndim == 1 else waveform.shape[1]
duration_sec = num_samples / sample_rate

print(f"File:          {audio_path.name}")
print(f"Sampling rate: {sample_rate} Hz")
print(f"Channels:      {num_channels} ({'mono' if num_channels == 1 else 'stereo'})")
print(f"Sample count:  {num_samples}")
print(f"Duration:      {duration_sec:.3f} seconds")
print(f"Data type:     {waveform.dtype}")""",
        10: REPO_SETUP + """
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

files_to_inspect = [
    REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav",
    REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0001.wav",
]

fig, axes = plt.subplots(len(files_to_inspect), 1, figsize=(10, 3 * len(files_to_inspect)))
if len(files_to_inspect) == 1:
    axes = [axes]

print(f"{'Filename':45s} | {'SR (Hz)':>7s} | {'Ch':>2s} | {'Dur (s)':>7s} | {'Peak':>6s} | {'RMS':>6s}")
print("-" * 88)

for ax, path in zip(axes, files_to_inspect):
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
plt.show()""",
    },
)

# Lecture 02: Fix imports in cell 5 and REPO_ROOT in cell 10
patch_nb(
    "teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/lecture_02.ipynb",
    {
        5: REPO_SETUP + """
from typing import Dict, Any
from src.evaluation.metrics import levenshtein_distance
from src.normalization.normalizer import normalize_for_wer_evaluation

# Inspecting the structure of calculate_wer_and_cer from src/evaluation/metrics.py
def demo_wer(ref: str, hyp: str, normalize: bool = False) -> Dict[str, Any]:
    if normalize:
        ref = normalize_for_wer_evaluation(ref)
        hyp = normalize_for_wer_evaluation(hyp)

    ref_words = ref.strip().split()
    hyp_words = hyp.strip().split()

    if len(ref_words) == 0:
        wer = 1.0 if len(hyp_words) > 0 else 0.0
        word_dist = len(hyp_words)
        ref_word_count = 0
    else:
        word_dist = levenshtein_distance(ref_words, hyp_words)
        wer = word_dist / len(ref_words)
        ref_word_count = len(ref_words)
    return {"wer": wer, "word_dist": word_dist, "ref_words": ref_word_count}

print("Sample check:", demo_wer("مطلب", "مطلب"))""",
        10: REPO_SETUP + """
from src.evaluation.metrics import calculate_wer_and_cer

samples = [
    ("kac_001637 (Exact Match)", "مطلب", "مطلب"),
    ("waaz_759ca717 (Insertions > 100% WER)", "تس اوس راوُن خوش کران", "بنٛد تۄہہ سہ آس لون خۄش کران"),
    ("waaz_b1838a9f (Digits vs Spoken Number Words)", "دینا ناتھ اوس زامت 1908 مَنٛز تہِ مود 2006 مَنٛز", "دینہ ناتھ اوس زامت کنوہ شیتھ ٲٹھس منٛز تہٕ مود زٕ ساس شےٚ ہس منٛز"),
]

for label, ref, hyp in samples:
    raw = calculate_wer_and_cer(ref, hyp, normalize=False)
    norm = calculate_wer_and_cer(ref, hyp, normalize=True)
    print(f"=== {label} ===")
    print(f"  REF: {ref}")
    print(f"  HYP: {hyp}")
    print(f"  Raw  WER: {raw['wer']*100:.2f}% | CER: {raw['cer']*100:.2f}%")
    print(f"  Norm WER: {norm['wer']*100:.2f}% | CER: {norm['cer']*100:.2f}%\\n")""",
    },
)

# Lecture 03: Fix REPO_ROOT in cell 6
patch_nb(
    "teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/lecture_03.ipynb",
    {
        6: REPO_SETUP + """
import json
from src.evaluation.metrics import calculate_wer_and_cer

pred_file = REPO_ROOT / "kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl"

rows = []
with pred_file.open("r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("ref_text") and d["ref_text"] != "<unintelligible>":
            rows.append(d)
        if len(rows) >= 8:
            break

for r in rows:
    metrics = calculate_wer_and_cer(r["ref_text"], r["kenlm_text"], normalize=True)
    print(f"ID: {r['sample_id']} | Source: {r['source']} | Dur: {r['duration']}s")
    print(f"  REF   : {r['ref_text']}")
    print(f"  GREEDY: {r['greedy_text']}")
    print(f"  KENLM : {r['kenlm_text']}")
    print(f"  Norm WER: {metrics['wer']*100:.1f}% | Norm CER: {metrics['cer']*100:.1f}%\\n")""",
    },
)

# Lecture 04: Fix REPO_ROOT in cells 7 and 9
patch_nb(
    "teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/lecture_04.ipynb",
    {
        7: REPO_SETUP + """
import numpy as np
import soundfile as sf

audio_path = REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav"
audio, sr = sf.read(str(audio_path))
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Simple single-reflection room simulation (delay = 40 ms, attenuation = 0.45)
delay_samples = int(0.040 * sr)
reflected = np.zeros_like(audio)
reflected[delay_samples:] = 0.45 * audio[:-delay_samples]
received_speech = audio + reflected

rms_orig = np.sqrt(np.mean(audio ** 2))
dbfs_orig = 20.0 * np.log10(max(rms_orig, 1e-12))
print(f"Original digital RMS: {rms_orig:.4f} ({dbfs_orig:.2f} dBFS)")""",
        9: REPO_SETUP + """
import numpy as np
import soundfile as sf

sr = 16000
t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)

w1 = 0.3 * np.sin(2 * np.pi * 300 * t)
for name, phi in [("In-phase (0)", 0.0), ("Quadrature (pi/2)", np.pi / 2), ("Out-of-phase (pi)", np.pi)]:
    combined = w1 + 0.3 * np.sin(2 * np.pi * 300 * t + phi)
    rms = np.sqrt(np.mean(combined ** 2))
    print(f"Phase test [{name:18s}] -> RMS = {rms:.4f}")

samples = [
    REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav",
    REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0001.wav",
]

print("\\nRelative Digital Levels (dBFS — uncalibrated digital scale):")
for p in samples:
    if not p.exists():
        continue
    x, file_sr = sf.read(str(p))
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    rms = np.sqrt(np.mean(x ** 2))
    dbfs = 20.0 * np.log10(max(rms, 1e-12))
    print(f"  {p.name:38s} | RMS = {rms:.4f} | Level = {dbfs:6.2f} dBFS")""",
    },
)

# Lecture 06: Graceful optional parselmouth handling in cells 5 and 8
patch_nb(
    "teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/lecture_06.ipynb",
    {
        5: """import numpy as np
try:
    import parselmouth
    HAS_PARSELMOUTH = True
except ImportError:
    HAS_PARSELMOUTH = False
    print("[INFO] praat-parselmouth not installed (`pip install praat-parselmouth`). Helper defined for Praat environments.")

def measure_vowel_segment(wav_path: str, t_start: float, t_end: float, max_formant_hz: float = 5500.0):
    if not HAS_PARSELMOUTH:
        raise RuntimeError("Install praat-parselmouth to run acoustic extraction.")
    sound = parselmouth.Sound(wav_path)
    segment = sound.extract_part(from_time=t_start, to_time=t_end, preserve_times=True)
    midpoint = 0.5 * (t_start + t_end)

    pitch = segment.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
    f0_val = pitch.get_value_at_time(midpoint)
    f0_hz = None if (f0_val is None or np.isnan(f0_val)) else float(f0_val)

    formant = segment.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant_hz)
    f1_hz = float(formant.get_value_at_time(1, midpoint))
    f2_hz = float(formant.get_value_at_time(2, midpoint))

    return {
        "duration_ms": round((t_end - t_start) * 1000.0, 2),
        "f0_hz": None if f0_hz is None else round(f0_hz, 1),
        "f1_hz": None if np.isnan(f1_hz) else round(f1_hz, 1),
        "f2_hz": None if np.isnan(f2_hz) else round(f2_hz, 1),
    }""",
        8: REPO_SETUP + """
import json
import numpy as np

try:
    import parselmouth
    HAS_PARSELMOUTH = True
except ImportError:
    HAS_PARSELMOUTH = False
    print("[INFO] praat-parselmouth not installed (`pip install praat-parselmouth`) — use Praat GUI or install to execute.")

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
    if not HAS_PARSELMOUTH:
        return {}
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

print("Protocol helper ready. Supply a verified Kashmiri .wav path and segment timestamps to log measurements.")""",
    },
)
