#!/usr/bin/env python3
"""
Builds runnable Jupyter Notebooks (.ipynb) for all lectures in:
- Module 01 (L01, L02, L03)
- Module 02 (L04, L05, L06)

Each notebook combines structured Markdown explanations/equations with
executable Python code cells so every code explanation and lab experiment
can be run directly inline during teaching.
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MODULES_DIR = BASE_DIR / "teaching/modules"


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def save_notebook(path: Path, cells: list):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [+] Wrote {path.relative_to(BASE_DIR)} ({len(cells)} cells)")


# ===========================================================================
# MODULE 01, LECTURE 01
# ===========================================================================
L01_CELLS = [
    md_cell(r"""# Lecture 01: Understanding Human Speech, Language and Communication
**Module 01 — Understanding Speech and Our Research Problem**  
**Central Question**: *What happens when one human speaks and another human understands?*

> **Prerequisite Boundary**: Elementary math, basic probability, and introductory Python. No wave equations, Fourier transforms, neural networks, or CTC math appear here."""),
    md_cell(r"""## Part 1–4: Speech Communication, Information Layers & Kashmiri Corpus Listening
1. **Communication Chain**: Thought $\to$ Linguistic Formulation $\to$ Speech Production $\to$ Acoustic Signal $\to$ Human Hearing $\to$ Speech Perception $\to$ Language Understanding.
2. **Information Layers**: Linguistic content, speaker identity, emotion, prosody/timing, environment, and context.
3. **Why Speech Is Hard**: Speaker variability, speaking rate, coarticulation, acoustic ambiguity, environmental noise, channel variability, dialect variation, and code-switching.

Let's inspect our first computational view of a real Kashmiri `.wav` file using Python."""),
    code_cell(r"""from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# Point to the repository root if running from inside the lecture folder
REPO_ROOT = Path(".").resolve()
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

audio_path = REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav"
waveform, sr = sf.read(str(audio_path))
if waveform.ndim > 1:
    waveform = np.mean(waveform, axis=1)

num_samples = len(waveform)
duration_sec = num_samples / sr
peak_amp = float(np.max(np.abs(waveform)))
rms_amp = float(np.sqrt(np.mean(waveform ** 2)))

print(f"File:          {audio_path.name}")
print(f"Sampling rate: {sr} Hz")
print(f"Sample count:  {num_samples}")
print(f"Duration:      {duration_sec:.3f} s")
print(f"Peak / RMS:    {peak_amp:.4f} / {rms_amp:.4f}")"""),
    md_cell(r"""## Part 5 & Practical Lab 01: Plotting the Waveform
Notice that a computer sees only an array of numbers representing amplitude over time—no word boundaries or text symbols exist in the raw signal."""),
    code_cell(r"""time_axis = np.arange(num_samples) / sr

plt.figure(figsize=(11, 3))
plt.plot(time_axis, waveform, linewidth=0.6)
plt.title(f"First Computational View: {audio_path.name} ({sr} Hz, {duration_sec:.2f} s)")
plt.xlabel("Time (seconds)")
plt.ylabel("Normalized Amplitude")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()"""),
    md_cell(r"""### Optional Audio Playback (Inside Jupyter)
Run the cell below to listen to the clip directly in the notebook."""),
    code_cell(r"""from IPython.display import Audio, display
display(Audio(waveform, rate=sr))"""),
]

# ===========================================================================
# MODULE 01, LECTURE 02
# ===========================================================================
L02_CELLS = [
    md_cell(r"""# Lecture 02: Automatic Speech Recognition — Challenges and Mathematical Formulation
**Module 01 — Understanding Speech and Our Research Problem**  
**Central Question**: *Given an uncertain acoustic signal, how can a machine determine what was spoken?*"""),
    md_cell(r"""## Part 1–3: Variable-Length Transduction & Bayesian MAP Decoding
We seek the most probable word sequence $\hat{W}$ given observed acoustic signal $X$:
$$\hat{W} = \arg\max_W P(W \mid X) = \arg\max_W \underbrace{P(X \mid W)}_{\text{Acoustic Likelihood}} \cdot \underbrace{P(W)}_{\text{Language Prior}}$$

Let's run the **educational hypothetical example** to see why the candidate with the highest acoustic likelihood alone is not necessarily the winner."""),
    code_cell(r"""candidates = [
    {"name": "Sentence A (high acoustic, rare phrasing)",      "p_x_w": 0.70, "p_w": 0.10},
    {"name": "Sentence B (balanced acoustics & strong LM)",    "p_x_w": 0.50, "p_w": 0.40},
    {"name": "Sentence C (poor acoustics, very common phrase)","p_x_w": 0.20, "p_w": 0.50},
]

print(f"{'Candidate':48s} | {'P(X|W)':>6s} | {'P(W)':>6s} | {'Score':>7s}")
print("-" * 76)
for c in candidates:
    c["score"] = c["p_x_w"] * c["p_w"]
    print(f"{c['name']:48s} | {c['p_x_w']:6.2f} | {c['p_w']:6.2f} | {c['score']:7.3f}")

winner = max(candidates, key=lambda c: c["score"])
print("\nMAP Winner:", winner["name"], f"(score={winner['score']:.3f})")"""),
    md_cell(r"""## Part 6 & Practical Lab 02: Evaluating WER, CER, and Metric Limitations
$$\mathrm{WER} = \frac{S + D + I}{N} \times 100\%$$
Let's run `calculate_wer_and_cer()` from `src/evaluation/metrics.py` on real Kashmiri reference/prediction pairs from our repository—including an example where WER exceeds 100% and an example where meaning is preserved (`1908` / `2006` vs. spoken Kashmiri words) despite a 90% WER!"""),
    code_cell(r"""import sys
from pathlib import Path

REPO_ROOT = Path(".").resolve()
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import calculate_wer_and_cer

samples = [
    ("kac_001637 (Exact Match)", "مطلب", "مطلب"),
    ("waaz_759ca717 (Insertions > 100% WER)", "تس اوس راوُن خوش کران", "بنٛد تۄہہ سہ آس لون خۄش کران"),
    ("waaz_b1838a9f (1908/2006 vs Spoken Words)", "دینا ناتھ اوس زامت 1908 مَنٛز تہِ مود 2006 مَنٛز", "دینہ ناتھ اوس زامت کنوہ شیتھ ٲٹھس منٛز تہٕ مود زٕ ساس شےٚ ہس منٛز"),
]

for label, ref, hyp in samples:
    raw = calculate_wer_and_cer(ref, hyp, normalize=False)
    norm = calculate_wer_and_cer(ref, hyp, normalize=True)
    print(f"=== {label} ===")
    print(f"  Raw  WER: {raw['wer']*100:6.2f}% | CER: {raw['cer']*100:6.2f}%")
    print(f"  Norm WER: {norm['wer']*100:6.2f}% | CER: {norm['cer']*100:6.2f}%\n")"""),
]

# ===========================================================================
# MODULE 01, LECTURE 03
# ===========================================================================
L03_CELLS = [
    md_cell(r"""# Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey
**Module 01 — Understanding Speech and Our Research Problem**  
**Central Question**: *Why did existing speech recognition technologies struggle with Kashmiri, and how are we approaching this research problem?*"""),
    md_cell(r"""## Part 4–5 & Practical Lab 03: Inspecting Verified Repository Predictions
Remember our strict evaluation hygiene rule: **never** use the sealed final test set (`stage22b_final_test`) for repeated classroom inspection or optimization. Here we inspect a small classroom subset from `dev_c_clean_e2201_temp108_predictions.jsonl`."""),
    code_cell(r"""import json
import sys
from pathlib import Path

REPO_ROOT = Path(".").resolve()
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import calculate_wer_and_cer

pred_file = REPO_ROOT / "kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl"

rows = []
with pred_file.open("r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("ref_text") and d["ref_text"] != "<unintelligible>":
            rows.append(d)
        if len(rows) >= 6:
            break

for r in rows:
    m = calculate_wer_and_cer(r["ref_text"], r["kenlm_text"], normalize=True)
    print(f"ID: {r['sample_id']} | Source: {r['source']} | Dur: {r['duration']}s")
    print(f"  REF   : {r['ref_text']}")
    print(f"  GREEDY: {r['greedy_text']}")
    print(f"  KENLM : {r['kenlm_text']}")
    print(f"  Norm WER: {m['wer']*100:.1f}% | Norm CER: {m['cer']*100:.1f}%\n")"""),
]

# ===========================================================================
# MODULE 02, LECTURE 04
# ===========================================================================
L04_CELLS = [
    md_cell(r"""# Lecture 04: Physics of Sound and Acoustic Waves
**Module 02 — Science of Human Speech**  
**Central Question**: *What is sound, and how can a physical disturbance in air carry information from one person to another?*"""),
    md_cell(r"""## Part 2–3 & Practical Lab 04: Wave Kinematics, Phase Interference & Harmonic Superposition
Let's synthesize pure tones, test constructive vs. destructive phase interference, and sum harmonics $x(t) = \sum_{k=1}^K A_k \sin(2\pi k f_0 t + \phi_k)$ to build complex periodic waveforms without Fourier math yet."""),
    code_cell(r"""import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Audio, display

sr = 16000
t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)

# 1. Phase interference experiment
w1 = 0.3 * np.sin(2 * np.pi * 300 * t)
for label, phi in [("In-phase (0)", 0.0), ("Quadrature (pi/2)", np.pi / 2), ("Out-of-phase (pi)", np.pi)]:
    combined = w1 + 0.3 * np.sin(2 * np.pi * 300 * t + phi)
    rms = np.sqrt(np.mean(combined ** 2))
    print(f"Phase [{label:18s}] -> RMS = {rms:.4f}")

# 2. Building a complex harmonic sound (f0 = 150 Hz)
f0 = 150.0
pure = 0.4 * np.sin(2 * np.pi * f0 * t)
rich = sum((0.4 / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 9))

plt.figure(figsize=(10, 3))
plt.plot(t[:400] * 1000, pure[:400], label="Pure Tone (150 Hz)")
plt.plot(t[:400] * 1000, rich[:400], label="8 Harmonics (150..1200 Hz)", alpha=0.85)
plt.xlabel("Time (ms)")
plt.ylabel("Amplitude")
plt.title("Superposition: Pure Tone vs. Complex Harmonic Wave")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()"""),
    md_cell(r"""## Part 4–5: Simulated Reflection & Relative Digital Levels (`dBFS`)
Remember: uncalibrated `.wav` files measure **relative digital amplitude / dBFS**, not calibrated physical dB SPL."""),
    code_cell(r"""from pathlib import Path
import soundfile as sf

REPO_ROOT = Path(".").resolve()
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

samples = [
    REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav",
    REPO_ROOT / "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0001.wav",
]

for p in samples:
    if not p.exists():
        continue
    x, file_sr = sf.read(str(p))
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    rms = float(np.sqrt(np.mean(x ** 2)))
    dbfs = 20.0 * np.log10(max(rms, 1e-12))
    print(f"{p.name:38s} | RMS = {rms:.4f} | Level = {dbfs:6.2f} dBFS")"""),
]

# ===========================================================================
# MODULE 02, LECTURE 05
# ===========================================================================
L05_CELLS = [
    md_cell(r"""# Lecture 05: Biology of Speech Production and Source-Filter Theory
**Module 02 — Science of Human Speech**  
**Central Question**: *How does the human body transform airflow into meaningful speech sounds?*"""),
    md_cell(r"""## Part 4–5 & Practical Lab 05: Building a Simplified Human Voice
Under Gunnar Fant's Source-Filter approximation $S(f) = E(f) H(f) R(f)$, passing the **same excitation** through **different resonant vocal tract filters** creates completely different vowel-like sounds.

Below is a supplied teaching resonator utility (digital filter derivations are deferred to Module 03). Vary `f0`, `formants_hz`, and `pulse_source` vs. `noise_source` and listen!"""),
    code_cell(r"""import numpy as np
from scipy.signal import lfilter
from IPython.display import Audio, display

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

src = pulse_source(f0=130.0, duration=0.45)
for name, fmts in [("Vowel /i/-like", [300, 2200, 2900]), ("Vowel /a/-like", [750, 1150, 2500]), ("Central-like", [500, 1500, 2500])]:
    wav = simple_resonator(src, fmts)
    print(f"{name} (formants={fmts})")
    display(Audio(wav, rate=16000))"""),
]

# ===========================================================================
# MODULE 02, LECTURE 06
# ===========================================================================
L06_CELLS = [
    md_cell(r"""# Lecture 06: Acoustic Phonetics, Human Hearing and Speech Perception
**Module 02 — Science of Human Speech**  
**Central Question**: *How is linguistic information encoded in acoustic properties, and how do humans recognise speech despite substantial variability?*"""),
    md_cell(r"""## Part 2–3: Harmonics ($f_k = k F_0$) vs. Formants ($F_1, F_2, F_3$)
Remember: **harmonics** come from the glottal source, while **formants** are resonance-related peaks shaped by the vocal tract filter.

## Practical Lab 06: Measuring Real Kashmiri Speech with Parselmouth (Praat)
We use `praat-parselmouth` as an existing measurement tool (deferring LPC and autocorrelation derivations to Module 03). Always visually inspect automatic estimates and record `quality_flag`—and **never** record `f0_hz = 0` on unvoiced regions (`None` / `N/A` instead)."""),
    code_cell(r"""from pathlib import Path
import numpy as np

REPO_ROOT = Path(".").resolve()
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

try:
    import parselmouth
    HAS_PARSELMOUTH = True
except ImportError:
    HAS_PARSELMOUTH = False
    print("praat-parselmouth not installed (`pip install praat-parselmouth`). Showing protocol helper structure.")

def extract_protocol_row(sample_id, speaker_id, dataset_source, transcript, phoneme_label,
                         file_path, t_start, t_end, max_formant_hz=5500.0, reviewer="student"):
    if not HAS_PARSELMOUTH:
        return {}
    snd = parselmouth.Sound(str(file_path))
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
    }"""),
]


def main():
    targets = [
        (MODULES_DIR / "module_01_introduction/lecture_01_human_speech_and_communication/lecture_01.ipynb", L01_CELLS),
        (MODULES_DIR / "module_01_introduction/lecture_02_asr_challenges_and_formulation/lecture_02.ipynb", L02_CELLS),
        (MODULES_DIR / "module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/lecture_03.ipynb", L03_CELLS),
        (MODULES_DIR / "module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/lecture_04.ipynb", L04_CELLS),
        (MODULES_DIR / "module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/lecture_05.ipynb", L05_CELLS),
        (MODULES_DIR / "module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/lecture_06.ipynb", L06_CELLS),
    ]
    print("Generating runnable .ipynb lecture notebooks for Modules 01 and 02:")
    for path, cells in targets:
        save_notebook(path, cells)
    print("\nDone! All 6 lecture notebooks created.")


if __name__ == "__main__":
    main()
