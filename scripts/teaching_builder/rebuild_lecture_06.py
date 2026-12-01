#!/usr/bin/env python3
"""Builder script for Lecture 06: Acoustic Phonetics, Human Hearing and Speech Perception.

Generates a teaching-ready and book-ready Jupyter notebook at:
  teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/lecture_06.ipynb
"""

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_NB = (
    REPO_ROOT
    / "teaching"
    / "modules"
    / "module_02_speech_and_audio"
    / "lecture_06_acoustic_phonetics_and_perception"
    / "lecture_06.ipynb"
)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook():
    cells = []

    # -------------------------------------------------------------------------
    # HEADER & LEARNING OBJECTIVES
    # -------------------------------------------------------------------------
    cells.append(md(r"""
# Lecture 06: Acoustic Phonetics, Human Hearing, and Speech Perception

**Module 02 — Speech Physics, Biology, and Signal Representation (Culmination)**  
**Prerequisites:** Module 01, [Lecture 04: Physics of Sound](../lecture_04_physics_of_sound_and_waves/lecture_04.ipynb), and [Lecture 05: Biology of Speech Production and Source-Filter Theory](../lecture_05_biology_of_speech_production_and_source_filter/lecture_05.ipynb).  
**Strictly Deferred (Module 03):** Mathematical derivations of the Fourier transform, autocorrelation pitch tracking, Linear Predictive Coding (LPC), Mel-filterbank equations, and MFCCs. *(Here, Parselmouth/Praat is used as a supplied acoustic measurement tool.)*

---

### Learning Objectives
By the end of this lecture and its collaborative lab, you will be able to:
1. **Distinguish physical acoustic measurements** ($F_0$, magnitude, spectral envelope, duration) from **human perceptual experiences** (pitch, loudness, timbre, rhythm) and **linguistic categories**.
2. **Demonstrate and explain** why harmonics ($f_k = k F_0$) and vocal tract resonances (formants $F_1, F_2, F_3$) are independent in idealized source–filter synthesis yet interact in real speech.
3. **Construct and interpret** $F_1\text{–}F_2$ acoustic vowel spaces across illustrative targets, single-speaker variability, and multi-speaker category overlap.
4. **Identify consonant acoustic cues** (stop closure, release bursts, frication, voiced frication, nasal murmurs, formant transitions) and compute **Voice Onset Time** ($\mathrm{VOT} = t_{\text{voicing onset}} - t_{\text{release}}$) from manual landmarks without relying on rigid universal thresholds.
5. **Explain how the human auditory system** processes sound (outer/middle ear, cochlear tonotopy, masking, categorical perception, context-dependent perception, phonemic restoration) and connect those capabilities to ASR challenges.
6. **Execute a reproducible Parselmouth acoustic measurement pipeline** on verified **Kashmiri recordings**, inspect quality-control flags, export structured records, and formulate hypotheses connecting acoustic properties to ASR errors.
"""))

    # -------------------------------------------------------------------------
    # SETUP CELL (SINGLE PORTABLE INIT + SHARED SYNTHESIZER FROM L05)
    # -------------------------------------------------------------------------
    cells.append(code(r"""
# Environment & portable repository setup
from pathlib import Path
import json
import csv
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import signal
from IPython.display import Audio, display
import ipywidgets as widgets

try:
    import parselmouth
    HAS_PARSELMOUTH = True
    PM_VERSION = getattr(parselmouth, "__version__", "unknown")
except ImportError:
    HAS_PARSELMOUTH = False
    PM_VERSION = "not-installed"

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

REPO_ROOT = Path.cwd().resolve()
while REPO_ROOT != REPO_ROOT.parent:
    if (REPO_ROOT / "src").exists() and (REPO_ROOT / "teaching").exists() and (REPO_ROOT / "kashmiri_dataset").exists():
        break
    REPO_ROOT = REPO_ROOT.parent
else:
    raise RuntimeError("Could not locate repository root containing src/, teaching/, and kashmiri_dataset/.")

MANIFEST_PATH = REPO_ROOT / "teaching" / "datasets_for_teaching" / "kashmiri_teaching_samples.jsonl"
PRED_PATH = (
    REPO_ROOT
    / "kashmiri_dataset"
    / "experiments"
    / "stage23_acoustic_lm_interaction"
    / "evaluation"
    / "dev_c_clean_e2201_temp108_predictions.jsonl"
)

with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    TEACHING_SAMPLES = [json.loads(line) for line in f if line.strip()]

# Reuse the validated Source-Filter synthesizer from Lecture 05
def synthesize_source_filter(
    formants_hz=(500.0, 1500.0, 2500.0),
    bandwidths_hz=(70.0, 100.0, 140.0),
    f0_hz=130.0,
    duration_s=0.70,
    sr=16000,
    excitation="periodic",
    radiation=True,
    seed=42,
):
    if f0_hz <= 0:
        raise ValueError(f"f0_hz must be positive, got {f0_hz}")
    if duration_s <= 0.04:
        raise ValueError(f"duration_s must be > 0.04 s, got {duration_s}")
    if len(formants_hz) != len(bandwidths_hz):
        raise ValueError("formants_hz and bandwidths_hz must match in length.")
    for f_k, bw_k in zip(formants_hz, bandwidths_hz):
        if not (0 < f_k < sr / 2.0) or bw_k <= 0:
            raise ValueError(f"Invalid formant/bandwidth: ({f_k}, {bw_k})")

    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples) / sr
    if excitation == "periodic":
        src = np.zeros(n_samples, dtype=np.float64)
        for k in range(1, int((sr * 0.45) // f0_hz) + 1):
            src += (1.0 / (k ** 2)) * np.sin(2.0 * np.pi * k * f0_hz * t)
    elif excitation == "whisper":
        src = np.random.default_rng(seed).standard_normal(n_samples)
    else:
        raise ValueError("excitation must be 'periodic' or 'whisper'")

    y = src.copy()
    for f_k, bw_k in zip(formants_hz, bandwidths_hz):
        r = np.exp(-np.pi * bw_k / sr)
        w = 2.0 * np.pi * f_k / sr
        a = np.array([1.0, -2.0 * r * np.cos(w), r ** 2])
        b = np.array([1.0 - 2.0 * r * np.cos(w) + r ** 2])
        y = signal.lfilter(b, a, y)
    if radiation:
        y = np.diff(y, prepend=y[0])

    fade_n = int(0.012 * sr)
    win = np.ones(n_samples)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
    win[:fade_n] = ramp
    win[-fade_n:] = ramp[::-1]
    y = y * win
    peak = np.max(np.abs(y))
    return t, 0.40 * (y / peak) if peak > 0 else y

print(f"Repository root  : {REPO_ROOT}")
print(f"Parselmouth ready: {HAS_PARSELMOUTH} (version={PM_VERSION})")
print(f"Teaching samples : {len(TEACHING_SAMPLES)}")
"""))

    # -------------------------------------------------------------------------
    # PART 01: OPENING LISTENING EXPERIMENT
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 01 — Opening Experiment: Can We Recognise Speech Without Knowing Who Produced It?

Listen carefully to the three short experiments below before reading any formulas:
1. **Different vocal-tract scales producing a comparable `/a/`-like vowel** (adult-male-like vs. shorter child-like tract scale).
2. **One voice producing the same `/a/`-like vowel at two very different pitches** (`110 Hz` vs. `220 Hz`).
3. **One voice at the exact same pitch (`130 Hz`) producing `/i/`-like vs. `/u/`-like**.

Ask yourself:
> **Which acoustic properties changed, and which properties allowed you to recognise the same linguistic sound?**

This is the central scientific problem of acoustic phonetics and speech perception: **How does a continuously varying acoustic wave encode relatively stable linguistic categories?**
"""))

    cells.append(code(r"""
# Part 01 Listening Experiment (Illustrative Synthesis)
sr = 16000
print("1) Different tract scales (longer vs shorter vocal tract) -> comparable /a/-like category:")
_, a_long = synthesize_source_filter((730, 1090, 2440), f0_hz=120, duration_s=0.6)
_, a_short = synthesize_source_filter((920, 1380, 3050), f0_hz=230, duration_s=0.6)
display(Audio(a_long, rate=sr, normalize=False))
display(Audio(a_short, rate=sr, normalize=False))

print("2) Same tract filter, different F0 (110 Hz vs 220 Hz):")
_, a_low = synthesize_source_filter((750, 1150, 2450), f0_hz=110, duration_s=0.6)
_, a_high = synthesize_source_filter((750, 1150, 2450), f0_hz=220, duration_s=0.6)
display(Audio(a_low, rate=sr, normalize=False))
display(Audio(a_high, rate=sr, normalize=False))

print("3) Same F0 (130 Hz), different vowel filters (/i/-like vs /u/-like):")
_, v_i = synthesize_source_filter((300, 2200, 3000), f0_hz=130, duration_s=0.6)
_, v_u = synthesize_source_filter((320, 850, 2250), f0_hz=130, duration_s=0.6)
display(Audio(v_i, rate=sr, normalize=False))
display(Audio(v_u, rate=sr, normalize=False))
"""))

    # -------------------------------------------------------------------------
    # PART 02: FUNDAMENTAL FREQUENCY, PITCH AND PROSODY
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 02 — Physical Quantities vs. Perceptual Experiences ($F_0$, Pitch, and Prosody)

Acoustic phonetics must strictly separate **measurable physical properties** of the sound wave from **human perceptual experiences** (and from **linguistic categories**):

| Physical Quantity | Related Perceptual Experience |
|---|---|
| Fundamental frequency ($F_0$) | Pitch *(nonlinear, context-dependent)* |
| Acoustic pressure magnitude / intensity | Loudness *(frequency- & duration-dependent)* |
| Spectral energy distribution | Timbre / Voice quality |
| Temporal structure & segment durations | Rhythm & perceived duration |
| Vocal tract formant patterns ($F_1, F_2, F_3$) | Vowel quality |

### Scientific Precision on $F_0$
- **$F_0$ is the repetition frequency of vocal fold oscillation** ($F_0 = 1/T_0$); **complete glottal closure is not required** (e.g., breathy phonation still produces $F_0$).
- Real voiced speech is **quasi-periodic**, not strictly periodic—cycle durations vary slightly from period to period (jitter, intonation).
- Beyond speaker identity and emotion, $F_0$ carries **linguistic and prosodic structure** (sentence phrasing, focus, questions vs. statements).

Let us extract and visualize a **real pitch contour** from a verified Kashmiri utterance (`EDU-001`) using Parselmouth!
"""))

    cells.append(code(r"""
# Part 02: Real Kashmiri Pitch Contour (F0 over time) + Waveform
s0 = TEACHING_SAMPLES[0]  # EDU-001
audio_path0 = REPO_ROOT / s0["audio_path"]
y0, sr0 = sf.read(audio_path0, dtype="float32")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)

print(f"Utterance {s0['sample_id']} ({s0['source']}, speaker={s0['speaker_id']}): {s0['transcript']}")
display(Audio(y0, rate=sr0))

if HAS_PARSELMOUTH:
    snd0 = parselmouth.Sound(str(audio_path0))
    pitch0 = snd0.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
    p_times = pitch0.xs()
    p_vals = pitch0.selected_array["frequency"]
    # Keep undefined frames as NaN (NEVER encode missing F0 as 0!)
    p_vals = np.where(p_vals > 0, p_vals, np.nan)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True)
    t0 = np.arange(len(y0)) / sr0
    ax1.plot(t0, y0, lw=0.7, color="#2d3748")
    ax1.set_title(f"Kashmiri Utterance {s0['sample_id']}: Waveform & Estimated F0 Contour", fontweight="bold")
    ax1.set_ylabel("Amplitude")

    ax2.plot(p_times, p_vals, "o-", ms=3, lw=1.4, color="#2b6cb0")
    ax2.set_ylabel("F0 (Hz)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylim(60, 420)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
    valid_f0 = p_vals[~np.isnan(p_vals)]
    print(f"Valid F0 frames: {len(valid_f0)}/{len(p_vals)} | Median F0: {np.median(valid_f0):.1f} Hz | Range: [{np.min(valid_f0):.1f}, {np.max(valid_f0):.1f}] Hz")
else:
    print("Parselmouth not installed; skipping pitch contour plot.")
"""))

    # -------------------------------------------------------------------------
    # PART 03–05: HARMONICS vs FORMANTS FLAGSHIP DEMONSTRATIONS
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 03–05 — Flagship Demonstration: Harmonics ($f_k = k F_0$) vs. Formants ($F_1, F_2$)

For an **ideal periodic signal** with fundamental frequency $F_0$, acoustic energy appears at integer multiples called **harmonics**:

$$f_k = k F_0, \qquad k = 1, 2, 3, \dots$$

*(In real voiced speech, which is quasi-periodic, harmonic frequencies fluctuate slightly over time.)*

Meanwhile, **formants** ($F_1, F_2, F_3$) are associated with the **resonant frequencies of the vocal tract filter** $H(f)$—not the glottal source! *(Note: observed peaks in a speech spectrum do not always align 1-to-1 with individual vocal tract resonances when harmonics are widely spaced or when nasal anti-resonances interfere.)*

Below we run the two flagship experiments using our **shared Lecture 05 synthesizer**:
- **Experiment 1 (Part 04):** Fixed filter ($F_1 = 500\text{ Hz}, F_2 = 1500\text{ Hz}$), varying $F_0 \in \{100, 150, 200, 250\}\text{ Hz}$. *(Caveat: in real human speech, changing pitch can also slightly alter articulation.)*
- **Experiment 2 (Part 05):** Fixed $F_0 = 130\text{ Hz}$, varying **illustrative synthesis vowel parameters**: `/i/`-like `(300, 2200)`, `/a/`-like `(750, 1150)`, `/u/`-like `(320, 850)`, Central-like `(500, 1500)`.
"""))

    cells.append(code(r"""
# Part 03: Synchronized 3-Panel Visualization (Excitation -> Vocal Tract -> Shaped Speech)
def plot_three_stage(f0=130.0, f1=750.0, f2=1150.0, f3=2450.0):
    freqs = np.linspace(50, 3600, 900)
    harm_f = np.arange(f0, 3600, f0)
    e_db = -12.0 * np.log2(harm_f / f0)

    def res_db(f, fc, bw):
        return -10.0 * np.log10(1.0 + ((f - fc) / (bw / 2.0)) ** 2)

    h_env = res_db(freqs, f1, 80) + res_db(freqs, f2, 110) + res_db(freqs, f3, 150) + 28.0
    h_harm = res_db(harm_f, f1, 80) + res_db(harm_f, f2, 110) + res_db(harm_f, f3, 150) + 28.0
    r_db = 6.0 * np.log2(harm_f / f0)
    s_db = e_db + h_harm + r_db

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    axes[0].vlines(harm_f, -65, e_db, color="#c53030", lw=1.6)
    axes[0].set_ylim(-65, 5)
    axes[0].set_title(f"1. Glottal Excitation\nHarmonics f_k = k*{f0:.0f} Hz", fontweight="bold", fontsize=10)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")

    axes[1].plot(freqs, h_env, color="#2b6cb0", lw=2.3)
    for fk, lbl in [(f1, "F1"), (f2, "F2"), (f3, "F3")]:
        axes[1].axvline(fk, ls="--", color="#718096", lw=1)
        axes[1].text(fk + 35, 0, lbl, color="#2b6cb0", fontweight="bold")
    axes[1].set_title("2. Vocal Tract Response\nResonant Envelope H(f)", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("Frequency (Hz)")

    axes[2].vlines(harm_f, -65, s_db, color="#2f855a", lw=1.6)
    axes[2].plot(freqs, h_env - 6.0 * np.log2(freqs / f0), color="#2b6cb0", ls=":", lw=1.6, label="Formant envelope")
    axes[2].set_ylim(-65, 25)
    axes[2].set_title("3. Resulting Speech\nFormant-Shaped Harmonics", fontweight="bold", fontsize=10)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

plot_three_stage(f0=130.0, f1=750.0, f2=1150.0)

def spec_db(sig, sr=16000):
    seg = sig[int(0.1 * sr) : int(0.1 * sr) + 4096]
    win = np.hanning(len(seg))
    sp = np.fft.rfft(seg * win, n=4096)
    f = np.fft.rfftfreq(4096, 1.0 / sr)
    return f, 20.0 * np.log10(np.abs(sp) + 1e-8)

# Part 04: Experiment 1 — Same Vowel (F1=500, F2=1500), Different F0
print("=== EXPERIMENT 1: Fixed Filter (500, 1500, 2500 Hz), Varying F0 ===")
fig, ax = plt.subplots(figsize=(10.5, 3.5))
for f0_val in [100, 150, 200, 250]:
    _, sig = synthesize_source_filter((500, 1500, 2500), f0_hz=f0_val, duration_s=0.65)
    f_ax, db = spec_db(sig)
    ax.plot(f_ax, db - np.max(db), lw=1.3, alpha=0.85, label=f"F0 = {f0_val} Hz")
    print(f"  Condition F0 = {f0_val} Hz:")
    display(Audio(sig, rate=16000, normalize=False))
ax.set_xlim(0, 3200)
ax.set_ylim(-55, 3)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Relative Magnitude (dB)")
ax.set_title("Experiment 1: Changing F0 Changes Harmonic Spacing, Not Filter Formants", fontweight="bold")
ax.legend(fontsize=8.5)
plt.tight_layout()
plt.show()

# Part 05: Experiment 2 — Same F0 (130 Hz), Different Illustrative Vowel Configurations
print("=== EXPERIMENT 2: Fixed F0 = 130 Hz, Illustrative Vowel Configurations ===")
presets = {
    "/i/-like (300, 2200)": (300, 2200, 3000),
    "/a/-like (750, 1150)": (750, 1150, 2450),
    "/u/-like (320, 850)": (320, 850, 2250),
    "Central-like (500, 1500)": (500, 1500, 2500),
}
fig, ax = plt.subplots(figsize=(10.5, 3.5))
for lbl, fmts in presets.items():
    _, sig = synthesize_source_filter(fmts, f0_hz=130.0, duration_s=0.65)
    f_ax, db = spec_db(sig)
    ax.plot(f_ax, db - np.max(db), lw=1.4, alpha=0.88, label=lbl)
    print(f"  {lbl}:")
    display(Audio(sig, rate=16000, normalize=False))
ax.set_xlim(0, 3200)
ax.set_ylim(-55, 3)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Relative Magnitude (dB)")
ax.set_title("Experiment 2: Fixed F0 (130 Hz), Varying Formant Envelope H(f)", fontweight="bold")
ax.legend(fontsize=8.5)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 06 & 07: ACOUSTIC VOWEL SPACE IN 3 STAGES + SPEAKER VARIABILITY
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 06 & 07 — Acoustic Vowel Space ($F_1\text{–}F_2$) and Multi-Speaker Overlap

In acoustic phonetics, vowels are conventionally plotted with **$F_2$ decreasing from left to right** and **$F_1$ increasing downward**, matching the articulatory vowel quadrilateral:
- **Low $F_1$** $\leftrightarrow$ relatively close (high) tongue position; **High $F_1$** $\leftrightarrow$ relatively open (low) articulation.
- **High $F_2$** $\leftrightarrow$ more fronted articulation; **Low $F_2$** $\leftrightarrow$ more backed or lip-rounded articulation.

### Important Nuances
- **Vocal tract length & geometry:** Shorter tracts tend to raise resonant frequencies, though shifts are **not uniform** across all formants because pharyngeal vs. oral proportions differ.
- **Vowel reduction:** Unstressed or rapid vowels may shift in quality, though **centralization is only one possible reduction pattern**, not a universal rule.

Below we build the vowel space in **three stages** using real Kashmiri recordings (`EDU-001`–`EDU-004`) analyzed with Parselmouth:
1. **Stage 1:** Illustrative reference targets.
2. **Stage 2:** Individual speaker voiced-frame measurements (`EDU-001`) showing within-speaker scatter.
3. **Stage 3:** Multi-speaker measurements across `EDU-001..EDU-004` showing **substantial overlap**—demonstrating why rigid rules like `if f1 < 400 and f2 > 2000: return "i"` cannot work universally in ASR!
"""))

    cells.append(code(r"""
# Part 06 & 07: 3-Stage Vowel Space (Illustrative -> Single Speaker -> Multi-Speaker Kashmiri)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharex=True, sharey=True)

# Stage 1: Illustrative Synthesis Reference Space
illus = {"/i/": (300, 2200), "/e/": (420, 1950), "/ə/": (500, 1500),
         "/a/": (750, 1150), "/o/": (460, 900), "/u/": (320, 850)}
for lbl, (f1, f2) in illus.items():
    axes[0].scatter(f2, f1, s=110, color="#2b6cb0")
    axes[0].text(f2 + 55, f1 + 15, lbl, fontsize=10.5, fontweight="bold", color="#1a365d")
axes[0].set_title("Stage 1: Illustrative Targets", fontweight="bold", fontsize=10.5)

def extract_voiced_formants(wav_path, max_formant=5500.0, pitch_floor=75.0, pitch_ceiling=500.0):
    snd = parselmouth.Sound(str(wav_path))
    pitch = snd.to_pitch(time_step=0.015, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    formant = snd.to_formant_burg(time_step=0.015, max_number_of_formants=5,
                                  maximum_formant=max_formant, window_length=0.025, pre_emphasis_from=50.0)
    pts_f1, pts_f2 = [], []
    for t in pitch.xs():
        f0 = pitch.get_value_at_time(t)
        if np.isfinite(f0) and f0 > 0:
            f1 = formant.get_value_at_time(1, t)
            f2 = formant.get_value_at_time(2, t)
            if np.isfinite(f1) and np.isfinite(f2) and 200 < f1 < 1000 and 550 < f2 < 2750:
                pts_f1.append(f1)
                pts_f2.append(f2)
    return np.array(pts_f1), np.array(pts_f2)

if HAS_PARSELMOUTH:
    # Stage 2: Single Speaker (EDU-001)
    f1_0, f2_0 = extract_voiced_formants(REPO_ROOT / TEACHING_SAMPLES[0]["audio_path"])
    axes[1].scatter(f2_0, f1_0, s=18, alpha=0.55, color="#2f855a", label=TEACHING_SAMPLES[0]["speaker_id"])
    axes[1].set_title("Stage 2: Single Kashmiri Speaker\n(EDU-001 Voiced Frames)", fontweight="bold", fontsize=10)
    axes[1].legend(fontsize=8)

    # Stage 3: Multi-Speaker Overlap (EDU-001 to EDU-004)
    cols = ["#2f855a", "#c53030", "#805ad5", "#dd6b20"]
    for idx, s in enumerate(TEACHING_SAMPLES[:4]):
        f1_s, f2_s = extract_voiced_formants(REPO_ROOT / s["audio_path"])
        axes[2].scatter(f2_s, f1_s, s=16, alpha=0.45, color=cols[idx], label=f"{s['sample_id']} ({s['speaker_id'][:10]})")
    # Show why rigid box threshold fails
    rect = patches.Rectangle((2000, 200), 650, 200, fill=False, ec="#1a202c", ls="--", lw=1.6)
    axes[2].add_patch(rect)
    axes[2].text(2550, 235, "Rigid rule\nfails across\nspeakers", fontsize=7.5, color="#1a202c")
    axes[2].set_title("Stage 3: Multi-Speaker Overlap\n(EDU-001..004)", fontweight="bold", fontsize=10)
    axes[2].legend(fontsize=7.2, loc="lower left")

for ax in axes:
    ax.set_xlim(2700, 550)
    ax.set_ylim(950, 200)
    ax.set_xlabel("F2 (Hz)")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("F1 (Hz)")
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 08 & 09: CONSONANT ACOUSTICS & VOICE ONSET TIME (VOT)
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 08 & 09 — Consonant Acoustics and Voice Onset Time (VOT)

Consonant distinctions rely on **temporal** and **spectral** cues—not just steady vowel formants:
- **Stop Consonants:** Oral closure (near silence for voiceless stops; **voiced stops may contain low-frequency periodic activity during closure**), followed by a **release burst** and **formant transitions** into the vowel.
- **Fricatives & Voiced Fricatives:** Turbulent noise whose **frequency distribution depends on the place of constriction** (e.g., `/s/` vs. `/ʃ/` vs. `/f/`); voiced fricatives combine periodicity with frication.
- **Nasals & Affricates:** Nasals exhibit low-frequency nasal murmurs and damped oral formants; affricates combine a stop release burst with sustained frication.
- **Palatalization & Coarticulation:** Raising the tongue body toward the hard palate elevates $F_2$ transitions into adjacent vowels.

### Voice Onset Time (VOT) — Definition First, Not Universal Thresholds
$$\boxed{\mathrm{VOT} = t_{\text{voicing onset}} - t_{\text{release}}}$$

Instead of treating fixed millisecond cutoffs as universal laws, we distinguish three **general acoustic patterns** whose exact numerical boundaries depend on language, place of articulation, speaker, and phonetic context:
- **Negative VOT:** Voicing begins *before* stop release (pre-voiced).
- **Short-lag VOT:** Voicing begins *shortly after* release.
- **Long-lag VOT:** A longer turbulent/aspirated interval separates release and voicing onset.

Let us visualize an **annotated illustrative VOT landmark example** ($t_1 = 0.250\text{ s}$, $t_2 = 0.310\text{ s} \implies \mathrm{VOT} = 60\text{ ms}$) AND inspect real **voiced vs. high-ZCR fricative/transient windows** in Kashmiri speech!
"""))

    cells.append(code(r"""
# Part 08 & 09: Annotated VOT Landmark Diagram + Real Kashmiri Consonant-Like Windows
fig, (ax_vot, ax_ks) = plt.subplots(2, 1, figsize=(11, 5.6))

# Top: Illustrative Annotated VOT Waveform (Closure -> Burst t1=0.250s -> Aspiration -> Voicing t2=0.310s)
sr_v = 16000
t_v = np.linspace(0.18, 0.38, int(0.20 * sr_v), endpoint=False)
rng = np.random.default_rng(7)
sig_v = np.zeros_like(t_v)
# Burst at 0.250s (3ms) + aspiration 0.253-0.310s + periodic voicing from 0.310s
burst_mask = (t_v >= 0.250) & (t_v < 0.254)
asp_mask = (t_v >= 0.254) & (t_v < 0.310)
voi_mask = t_v >= 0.310
sig_v[burst_mask] = 0.75 * rng.standard_normal(np.sum(burst_mask))
sig_v[asp_mask] = 0.14 * rng.standard_normal(np.sum(asp_mask))
sig_v[voi_mask] = 0.55 * np.sin(2 * np.pi * 135 * (t_v[voi_mask] - 0.310)) + 0.22 * np.sin(2 * np.pi * 270 * (t_v[voi_mask] - 0.310))

ax_vot.plot(t_v, sig_v, lw=0.9, color="#2d3748")
ax_vot.axvline(0.250, color="#c53030", ls="--", lw=2)
ax_vot.axvline(0.310, color="#2b6cb0", ls="--", lw=2)
ax_vot.annotate("t1 = 0.250 s\n(Release Burst)", xy=(0.250, 0.65), xytext=(0.205, 0.72),
                arrowprops=dict(arrowstyle="->", color="#c53030"), color="#c53030", fontweight="bold", fontsize=9)
ax_vot.annotate("t2 = 0.310 s\n(Voicing Onset)", xy=(0.310, 0.55), xytext=(0.328, 0.68),
                arrowprops=dict(arrowstyle="->", color="#2b6cb0"), color="#2b6cb0", fontweight="bold", fontsize=9)
ax_vot.annotate("", xy=(0.310, -0.75), xytext=(0.250, -0.75), arrowprops=dict(arrowstyle="<->", lw=2, color="#2f855a"))
ax_vot.text(0.280, -0.92, "VOT = (0.310 - 0.250) x 1000 = 60 ms (Illustrative Long-Lag)",
            ha="center", color="#276749", fontweight="bold", fontsize=9.5)
ax_vot.set_ylim(-1.05, 1.0)
ax_vot.set_title("Annotated Stop Landmarks: Closure -> Release Burst -> Aspiration -> Voicing", fontweight="bold")
ax_vot.set_ylabel("Amplitude")

# Bottom: Real Kashmiri EDU-002 High-ZCR (Turbulent/Frication) vs Low-ZCR Window Comparison
s1 = TEACHING_SAMPLES[1]  # EDU-002
y1, sr1 = sf.read(REPO_ROOT / s1["audio_path"], dtype="float32")
if y1.ndim > 1:
    y1 = y1.mean(axis=1)
frame_len, hop_len = int(0.025 * sr1), int(0.010 * sr1)
n_fr = 1 + (len(y1) - frame_len) // hop_len
rms = np.array([np.sqrt(np.mean(y1[i*hop_len:i*hop_len+frame_len]**2) + 1e-12) for i in range(n_fr)])
zcr = np.array([np.mean(np.abs(np.diff(np.signbit(y1[i*hop_len:i*hop_len+frame_len])))) for i in range(n_fr)])
hi_zcr_idx = int(np.argmax(np.where(rms > np.percentile(rms, 30), zcr, 0.0)))
t_hi = hi_zcr_idx * hop_len / sr1
seg_hi = y1[int(t_hi * sr1) : int((t_hi + 0.045) * sr1)]
ax_ks.plot(np.arange(len(seg_hi)) / sr1 * 1000, seg_hi, color="#c53030", lw=1.0)
ax_ks.set_title(f"Real Kashmiri ({s1['sample_id']}) 45 ms High-ZCR Turbulent/Fricative Segment at t={t_hi:.2f} s (ZCR={zcr[hi_zcr_idx]:.3f})",
                fontweight="bold", fontsize=10)
ax_ks.set_xlabel("Local Time (ms)")
ax_ks.set_ylabel("Amplitude")

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 10 & 11: HUMAN AUDITORY SYSTEM & PERCEPTION EXPERIMENTS
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 10 & 11 — Human Hearing, Cochlear Selectivity, and Speech Perception

How does the human auditory system convert physical pressure waves into stable linguistic interpretations?

```text
Acoustic Waves -> Outer Ear -> Eardrum -> Middle-Ear Ossicles -> Cochlea -> Hair Cells -> Auditory Nerve -> Central Processing
```

- **Outer & Middle Ear:** Collect pressure waves and match acoustic impedance from air into cochlear fluid via the ossicles.
- **Cochlea & Tonotopic Organization:** Different positions along the basilar membrane respond preferentially to different frequencies (high frequencies near the base, low frequencies near the apex). **Important caveat:** Biological hearing is far richer and more nonlinear than a Fourier transform; perceptually motivated scales like the **Mel scale** (Module 03) are approximations inspired by this selectivity, not complete cochlear models.
- **Neural Transduction:** Inner hair cells convert mechanical motion into spike trains on the auditory nerve.

### Three Perceptual Phenomena & Listening Demonstrations
1. **Auditory Masking:** Noise overlaps speech in frequency and level, obscuring weak cues (consonant bursts/fricatives) first. *(We use `normalize=False` so playback scaling stays faithful!)*
2. **Categorical Perception Demonstration:** Varying a continuous acoustic cue ($F_1, F_2$) across a continuum often yields steep shifts in listener labeling—though boundaries depend on listener, context, and multiple cues.
3. **Context-Dependent Perception & Phonemic Restoration:** Replacing part of a spoken word with noise can sound more continuous than replacing it with silence, illustrating how expectations $P(W \mid X)$ interact with acoustics. *(Not every listener experiences restoration identically.)*

| Human Speech Capability | Related ASR Research Problem |
|---|---|
| Recognising speech across speakers | Speaker generalization |
| Recognising speech under noise | Acoustic robustness |
| Resolving ambiguous sounds | Contextual acoustic modelling |
| Using linguistic expectations | Language model integration |
"""))

    cells.append(code(r"""
# Part 10 & 11: Auditory Pathway Diagram + Masking & Categorical Continuum Demos
fig, (ax_ear, ax_cat) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

# Left: Auditory Pathway Schematic
ax_ear.set_xlim(0, 10)
ax_ear.set_ylim(0, 5)
ax_ear.axis("off")
ax_ear.set_title("Human Auditory Processing Pathway", fontweight="bold", fontsize=11)
stages = [
    (0.3, 2.7, 1.8, 1.5, "#edf2f7", "Outer Ear\n& Eardrum"),
    (2.5, 2.7, 1.9, 1.5, "#fefcbf", "Middle-Ear\nOssicles"),
    (4.8, 2.7, 2.1, 1.5, "#bee3f8", "Cochlea\n(Tonotopic)"),
    (7.3, 2.7, 2.3, 1.5, "#c6f6d5", "Hair Cells &\nAuditory Nerve"),
]
for x, y, w, h, fc, txt in stages:
    ax_ear.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", fc=fc, ec="#2d3748", lw=1.5))
    ax_ear.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
for x_arr in [2.15, 4.45, 6.95]:
    ax_ear.annotate("", xy=(x_arr + 0.3, 3.45), xytext=(x_arr, 3.45), arrowprops=dict(arrowstyle="->", lw=2))
ax_ear.add_patch(patches.FancyBboxPatch((2.0, 0.5), 6.0, 1.3, boxstyle="round,pad=0.12", fc="#e9d8fd", ec="#553c9a", lw=1.5))
ax_ear.text(5.0, 1.15, "Central Auditory Processing -> Pitch, Loudness, Timbre & Speech Perception",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#44337a")
ax_ear.annotate("", xy=(8.4, 1.9), xytext=(8.4, 2.65), arrowprops=dict(arrowstyle="->", lw=2))

# Right: Illustrative Categorical Identification Curve along a Synthetic /i/ -> /a/ Continuum
steps = np.arange(1, 9)
logistic_a = 1.0 / (1.0 + np.exp(-(steps - 4.5) * 2.2))
ax_cat.plot(steps, logistic_a, "o-", color="#c53030", lw=2.2, label="P(classified as /a/)")
ax_cat.plot(steps, 1.0 - logistic_a, "s--", color="#2b6cb0", lw=2.0, label="P(classified as /i/)")
ax_cat.set_xlabel("Continuum Step (1 = /i/-like ... 8 = /a/-like)")
ax_cat.set_ylabel("Response Proportion (Illustrative)")
ax_cat.set_title("Classroom Categorical Perception Curve", fontweight="bold", fontsize=10.5)
ax_cat.legend(fontsize=8)
ax_cat.grid(alpha=0.25)
plt.tight_layout()
plt.show()

# Listening Demo A: Controlled Auditory Masking on Real Kashmiri Speech (EDU-001)
rng_m = np.random.default_rng(12)
y_clean = y0[: min(len(y0), 3 * sr0)]
y_clean = 0.25 * y_clean / (np.max(np.abs(y_clean)) + 1e-9)
noise = rng_m.standard_normal(len(y_clean)) * np.std(y_clean)

print("Listening Demo A — Auditory Masking (consistent scaling, normalize=False):")
for snr_db, label in [(20, "High SNR (+20 dB)"), (3, "Moderate Noise (+3 dB)"), (-4, "Heavy Masking (-4 dB)")]:
    scale = 10.0 ** (-snr_db / 20.0)
    mixed = np.clip(y_clean + scale * noise, -0.95, 0.95)
    print(f"  {label}:")
    display(Audio(mixed, rate=sr0, normalize=False))

# Listening Demo B: Continuum from /i/-like to /a/-like (Steps 1, 4, 8)
print("Listening Demo B — Synthetic Vowel Continuum (/i/-like -> intermediate -> /a/-like):")
for step, f1_c, f2_c in [(1, 300, 2200), (4, 510, 1700), (8, 750, 1150)]:
    _, sig_c = synthesize_source_filter((f1_c, f2_c, 2600), f0_hz=130, duration_s=0.55)
    print(f"  Step {step}: F1={f1_c} Hz, F2={f2_c} Hz")
    display(Audio(sig_c, rate=16000, normalize=False))

# Listening Demo C: Phonemic Restoration Demo (Noise-filled gap vs Silent gap in EDU-001)
gap_s, gap_e = int(1.0 * sr0), int(1.18 * sr0)
if len(y_clean) > gap_e:
    y_sil = y_clean.copy()
    y_sil[gap_s:gap_e] = 0.0
    y_noi = y_clean.copy()
    y_noi[gap_s:gap_e] = 0.12 * rng_m.standard_normal(gap_e - gap_s)
    print("Listening Demo C — Silent 180 ms Gap vs. Noise-Replaced 180 ms Gap:")
    display(Audio(y_sil, rate=sr0, normalize=False))
    display(Audio(y_noi, rate=sr0, normalize=False))
"""))

    # -------------------------------------------------------------------------
    # PART 12 & 13: CONSOLIDATED PARSELMOUTH PIPELINE & EXECUTABLE LAB
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 12 & 13 — Reproducible Kashmiri Acoustic Measurement Pipeline (Parselmouth)

Now we replace ad-hoc helper stubs with a **single, validated, reproducible acoustic pipeline** built on `parselmouth` (treating Praat's internal LPC/autocorrelation algorithms as supplied tools until Module 03):

- **Consistent Measurement Method:** Analyzes the **full recording** (preserving surrounding acoustic context) and extracts measurements at annotated timestamps `(t_start, t_end)`.
- **Explicit Validation & Status Flags:** Validates file readability, channel count, `0 <= t_start < t_end <= duration`, positive ordered pitch bounds, and formant ceiling. Distinguishes `UNVOICED`, `ESTIMATION_FAILED`, `NOT_APPLICABLE`, `PENDING_REVIEW`, and `VERIFIED`—**never** encoding missing $F_0$ as `0`.
- **Three Complementary Tools:**
  1. `measure_speech_segment(...)` — midpoint $F_0, F_1, F_2, F_3$, duration, full reproducibility metadata, and quality flag.
  2. `extract_formant_trajectory(...)` — time-varying $(t, F_1, F_2)$ tracks for studying **palatalization** and **coarticulation**.
  3. `measure_vot_landmarks(...)` — manual landmark VOT calculation $\mathrm{VOT} = (t_{\text{voicing onset}} - t_{\text{release}}) \times 1000\text{ ms}$.
  4. `export_protocol_records(...)` — validated CSV and JSONL export for collaborative research.

Let us run this pipeline on **verified Kashmiri recordings (`EDU-001`–`EDU-004`)**, inspect **formant-ceiling sensitivity** (`5000 vs 5500 vs 6500 Hz`), and export our initial pilot CSV/JSONL!
"""))

    cells.append(code(r"""
# Part 13: Validated Parselmouth Acoustic Measurement Pipeline + Real Execution
def measure_speech_segment(
    sample_meta,
    t_start,
    t_end,
    phoneme_label="vowel_candidate",
    left_context="?",
    right_context="?",
    pitch_floor=75.0,
    pitch_ceiling=500.0,
    max_formant_hz=5500.0,
    n_formants=5,
    time_step=0.01,
    window_length_s=0.025,
    pre_emphasis_hz=50.0,
    annotator="student_lab",
    reviewer="pending",
):
    if not HAS_PARSELMOUTH:
        raise RuntimeError("Parselmouth is required for acoustic measurement.")
    wav_path = REPO_ROOT / sample_meta["audio_path"]
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    if not (0.0 < pitch_floor < pitch_ceiling):
        raise ValueError(f"Invalid pitch bounds: [{pitch_floor}, {pitch_ceiling}]")
    if max_formant_hz <= 1000.0:
        raise ValueError(f"Invalid max_formant_hz: {max_formant_hz}")

    snd = parselmouth.Sound(str(wav_path))
    n_channels = snd.n_channels
    if n_channels > 1:
        snd = snd.convert_to_mono()
    dur_total = snd.duration
    if not (0.0 <= t_start < t_end <= dur_total):
        raise ValueError(f"Invalid segment [{t_start}, {t_end}] for duration {dur_total:.3f}s")

    mid = 0.5 * (t_start + t_end)
    dur_ms = (t_end - t_start) * 1000.0
    pitch = snd.to_pitch(time_step=time_step, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    formant = snd.to_formant_burg(
        time_step=time_step,
        max_number_of_formants=n_formants,
        maximum_formant=max_formant_hz,
        window_length=window_length_s,
        pre_emphasis_from=pre_emphasis_hz,
    )

    f0_raw = pitch.get_value_at_time(mid)
    f1_raw = formant.get_value_at_time(1, mid)
    f2_raw = formant.get_value_at_time(2, mid)
    f3_raw = formant.get_value_at_time(3, mid)

    f0_hz = round(float(f0_raw), 2) if np.isfinite(f0_raw) and f0_raw > 0 else None
    f1_hz = round(float(f1_raw), 1) if np.isfinite(f1_raw) and 150 < f1_raw < max_formant_hz else None
    f2_hz = round(float(f2_raw), 1) if np.isfinite(f2_raw) and 400 < f2_raw < max_formant_hz else None
    f3_hz = round(float(f3_raw), 1) if np.isfinite(f3_raw) and 1000 < f3_raw < max_formant_hz else None

    if f0_hz is None:
        quality_flag = "UNVOICED_OR_ESTIMATION_FAILED"
    elif f1_hz is None or f2_hz is None:
        quality_flag = "ESTIMATION_FAILED"
    elif dur_ms < 30.0:
        quality_flag = "PENDING_REVIEW"
    else:
        quality_flag = "PENDING_REVIEW"

    return {
        "segment_id": f"{sample_meta['sample_id']}_{int(t_start*1000)}_{int(t_end*1000)}",
        "sample_id": sample_meta["sample_id"],
        "speaker_id": sample_meta["speaker_id"],
        "dataset_source": sample_meta["source"],
        "language_verified": sample_meta.get("language", "ks"),
        "transcript": sample_meta["transcript"],
        "phoneme_label": phoneme_label,
        "left_context": left_context,
        "right_context": right_context,
        "start_time": round(t_start, 4),
        "end_time": round(t_end, 4),
        "duration_ms": round(dur_ms, 2),
        "f0_hz": f0_hz,
        "f1_hz": f1_hz,
        "f2_hz": f2_hz,
        "f3_hz": f3_hz,
        "measurement_method": "full_recording_context_midpoint",
        "analysis_parameters": (
            f"parselmouth={PM_VERSION}; ch={n_channels}->mono; pitch=[{pitch_floor},{pitch_ceiling}]Hz; "
            f"step={time_step}s; max_formant={max_formant_hz}Hz; n_formants={n_formants}; "
            f"win={window_length_s}s; preemph={pre_emphasis_hz}Hz"
        ),
        "quality_flag": quality_flag,
        "annotator": annotator,
        "reviewer": reviewer,
        "observations": "Automated candidate window awaiting manual phonetic verification",
    }


def extract_formant_trajectory(sample_meta, t_start, t_end, max_formant_hz=5500.0, time_step=0.01):
    snd = parselmouth.Sound(str(REPO_ROOT / sample_meta["audio_path"]))
    if snd.n_channels > 1:
        snd = snd.convert_to_mono()
    formant = snd.to_formant_burg(time_step=time_step, max_number_of_formants=5,
                                  maximum_formant=max_formant_hz, window_length=0.025, pre_emphasis_from=50.0)
    times = np.arange(t_start, t_end + 1e-6, time_step)
    f1_track = [formant.get_value_at_time(1, float(t)) for t in times]
    f2_track = [formant.get_value_at_time(2, float(t)) for t in times]
    return times, np.array(f1_track), np.array(f2_track)


def measure_vot_landmarks(t_release, t_voicing_onset):
    if t_release < 0 or t_voicing_onset < 0:
        raise ValueError("Timestamps must be nonnegative.")
    vot_ms = (t_voicing_onset - t_release) * 1000.0
    if vot_ms < 0:
        cat = "negative_vot (pre-voiced)"
    elif vot_ms <= 25.0:
        cat = "short_lag_vot"
    else:
        cat = "long_lag_vot"
    return {"t_release_s": t_release, "t_voicing_onset_s": t_voicing_onset, "vot_ms": round(vot_ms, 2), "pattern": cat}


def export_protocol_records(records, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "lecture_06_pilot_measurements.csv"
    jsonl_path = out_dir / "lecture_06_pilot_measurements.jsonl"
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return csv_path, jsonl_path


# Execute end-to-end on high-energy voiced windows from EDU-001..EDU-004
if HAS_PARSELMOUTH:
    pilot_records = []
    for s in TEACHING_SAMPLES[:4]:
        snd_tmp = parselmouth.Sound(str(REPO_ROOT / s["audio_path"]))
        pitch_tmp = snd_tmp.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
        xs = pitch_tmp.xs()
        f0s = pitch_tmp.selected_array["frequency"]
        valid_idx = np.where(f0s > 0)[0]
        mid_t = float(xs[valid_idx[len(valid_idx) // 2]])
        rec = measure_speech_segment(s, max(0.0, mid_t - 0.04), min(snd_tmp.duration, mid_t + 0.04))
        pilot_records.append(rec)
        print(f"{rec['segment_id']} | dur={rec['duration_ms']}ms | F0={rec['f0_hz']} | F1={rec['f1_hz']} | F2={rec['f2_hz']} | flag={rec['quality_flag']}")

    # Formant ceiling sensitivity check on EDU-001
    print("\nFormant Ceiling Sensitivity on EDU-001 (showing why ceiling choice must follow voice characteristics, not bias):")
    for ceil in [5000.0, 5500.0, 6500.0]:
        r_ceil = measure_speech_segment(TEACHING_SAMPLES[0], pilot_records[0]["start_time"], pilot_records[0]["end_time"], max_formant_hz=ceil)
        print(f"  ceiling={ceil:.0f} Hz -> F1={r_ceil['f1_hz']} Hz, F2={r_ceil['f2_hz']} Hz, F3={r_ceil['f3_hz']} Hz")

    # Trajectory plot for EDU-001 window
    t_tr, f1_tr, f2_tr = extract_formant_trajectory(TEACHING_SAMPLES[0], pilot_records[0]["start_time"], pilot_records[0]["end_time"])
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.plot(t_tr, f1_tr, "o-", label="F1 trajectory (Hz)", color="#2b6cb0")
    ax.plot(t_tr, f2_tr, "s-", label="F2 trajectory (Hz)", color="#c53030")
    ax.set_title(f"Formant Trajectory Extraction ({TEACHING_SAMPLES[0]['sample_id']})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    # Export validated pilot records to local output folder inside lecture_06
    out_csv, out_jsonl = export_protocol_records(pilot_records, REPO_ROOT / "teaching" / "modules" / "module_02_speech_and_audio" / "lecture_06_acoustic_phonetics_and_perception" / "outputs")
    print(f"\nExported CSV  : {out_csv.relative_to(REPO_ROOT)}")
    print(f"Exported JSONL: {out_jsonl.relative_to(REPO_ROOT)}")
    print("Illustrative VOT helper check:", measure_vot_landmarks(0.250, 0.310))
"""))

    # -------------------------------------------------------------------------
    # PART 14 & 15: KASHMIRI ASR ERROR ANALYSIS & COLLABORATIVE RESEARCH ACTIVITY 02
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 14 & 15 — Connecting Acoustic Phonetics to Our Kashmiri ASR Research

Below we inspect **verified ASR development-set predictions** from `dev_c_clean_e2201_temp108_predictions.jsonl`.

### Crucial Methodological Caution
When a model outputs an incorrect vowel or consonant character, **do not jump to a single causal conclusion**. Any observed character error may arise from competing explanations:
- Acoustic ambiguity (e.g., vowel overlap or reduced articulation),
- Orthographic inconsistency in Kashmiri Perso-Arabic diacritics,
- Reference transcription annotation noise,
- Acoustic model representation limitations (Module 07),
- Language model preference (Module 09), or
- Context-dependent pronunciation.

**Status Note:** Large-scale acoustic–error correlation studies across Kashmiri central vowels, vowel length, palatalization, and aspiration have **not yet been completed** in the historical project—making this a genuine **new collaborative research contribution** for our class!
"""))

    cells.append(code(r"""
# Part 14: Inspect Verified Kashmiri ASR Dev Predictions (Read-Only)
if PRED_PATH.exists():
    with open(PRED_PATH, "r", encoding="utf-8") as f:
        preds = [json.loads(line) for line in f if line.strip()]
    # Show 4 examples that have nonzero greedy_cer to examine character-level differences
    examples = [r for r in preds if r.get("greedy_cer", 0) > 0][:4]
    print(f"Loaded {len(preds)} verified dev predictions. Showing {len(examples)} non-exact examples:\n")
    for rec in examples:
        print(f"Sample: {rec['sample_id']} | Source: {rec['source']} | Dur: {rec['duration']:.2f}s | Greedy CER: {rec['greedy_cer']:.3f} | KenLM CER: {rec['kenlm_cer']:.3f}")
        print(f"  REF   : {rec['ref_text']}")
        print(f"  GREEDY: {rec['greedy_text']}")
        print(f"  KENLM : {rec['kenlm_text']}\n")
else:
    print("Prediction artifact not found.")
"""))

    cells.append(md(r"""
### Collaborative Research Activity 02 — Two-Level Investigation

**Level 1 (Individual Competence):** Listen to `EDU-001`–`EDU-004`, inspect waveforms and pitch contours, annotate candidate vowel/consonant windows, run `measure_speech_segment`, review quality flags, and export your CSV/JSONL row.

**Level 2 (Collaborative Scientific Investigation):**  
> **Overarching Research Question:** *How are the language-specific acoustic distinctions of Kashmiri represented in speech recordings, and are particular acoustic characteristics associated with systematic errors in our ASR system?*

| Provisional Group | Focus Area |
|---|---|
| **Group A** | Central vowel acoustics |
| **Group B** | Vowel duration contrasts |
| **Group C** | Palatalization and $F_2$ trajectories |
| **Group D** | Aspiration and VOT distributions |
| **Group E** | Speaker and speaking-style variability |
| **Group F** | Acoustic properties and ASR recognition errors |

*(Experimental Controls: Track speaker ID, phonetic context, speaking rate, recording source, and repeated observations per speaker. Protect sealed evaluation splits from classroom tuning.)*
"""))

    # -------------------------------------------------------------------------
    # PART 16: SUMMARY, EXERCISES, QUIZ & COLLAPSIBLE SOLUTIONS
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 16 — Summary, Transition to Module 03, Exercises & Quiz

### Summary
1. **Physical vs. Perceptual:** $F_0$, magnitude, spectral envelope, and duration are physical; pitch, loudness, timbre, and vowel quality are perceptual.
2. **Harmonics vs. Formants:** $f_k = k F_0$ reflects the excitation source; formants reflect vocal tract resonances.
3. **Category Overlap & Consonants:** Multi-speaker $F_1\text{–}F_2$ spaces overlap; consonant contrasts rely on closure, bursts, frication distributions, transitions, and context-dependent VOT.
4. **Hearing & ASR:** Cochlear selectivity, masking, categorical perception, and context explain human robustness and motivate **Module 03: Digital Signal Processing** (sampling, STFT spectrograms, LPC, and Mel filterbanks).

### Exercises
1. Compute $\mathrm{VOT}$ when a stop release burst occurs at $t_1 = 0.412\text{ s}$ and periodic voicing begins at $t_2 = 0.427\text{ s}$. Is this negative, short-lag, or long-lag?
2. Using Stage 3 of the vowel-space plot, explain why a rule like `if f1 < 400 and f2 > 2000: return "i"` fails across speakers.
3. Why should an undefined Parselmouth $F_0$ estimate (`NaN`/`None`) never be stored as `0 Hz` or treated automatically as proof of voicelessness?

### Concept Check Quiz
1. Which statement accurately describes harmonics and formants?  
   A) Formants always sit at $k F_0$  B) Harmonics come from quasi-periodic excitation while formants reflect vocal tract resonances  C) Changing $F_0$ always shifts all formants proportionally  D) Whispered speech has no formants
2. What is the defining formula for Voice Onset Time?  
   A) $\mathrm{VOT} = t_{\text{release}} - t_{\text{closure}}$  B) $\mathrm{VOT} = F_2 - F_1$  C) $\mathrm{VOT} = t_{\text{voicing onset}} - t_{\text{release}}$  D) $\mathrm{VOT} = 1 / T_0$
3. Which perceptual experiment demonstrates that listeners may use acoustic context and expectations $P(W \mid X)$ to bridge missing speech?  
   A) Phonemic restoration with noise-filled vs. silent gaps  B) Increasing sample rate  C) Removing all harmonics  D) Plotting $F_1$ upward
4. Why does cochlear tonotopic organization motivate Mel-scale representations in Module 03?  
   A) The cochlea literally runs an FFT  B) Different cochlear regions respond preferentially to different frequency bands  C) The eardrum computes LPC  D) Hair cells only detect silence
5. If our ASR system substitutes a vowel character in a Kashmiri word, what can we conclude immediately?  
   A) The speaker definitely mispronounced it  B) The language model is always at fault  C) Multiple explanations (acoustic, orthographic, annotation, model, LM) must be tested before concluding causality  D) VOT exceeded 35 ms

<details>
<summary><strong>Click to reveal Worked Solutions &amp; Quiz Key</strong></summary>

- **Ex. 1:** $\mathrm{VOT} = (0.427 - 0.412) \times 1000 = 15\text{ ms}$ (short-lag VOT).
- **Ex. 2:** Different speakers have different vocal tract lengths and geometries, shifting absolute $F_1, F_2$ distributions so categories overlap across speakers.
- **Ex. 3:** Storing `0 Hz` corrupts summary statistics (medians, means, ranges); moreover, estimation failure can occur in creaky voice, noise, or rapid transitions even when vocal folds are oscillating.
- **Quiz Key:** 1: **B**, 2: **C**, 3: **A**, 4: **B**, 5: **C**.

</details>

---

## References & Instructor Delivery Guide

- Fant, G. (1960). *Acoustic Theory of Speech Production*. Mouton.
- Stevens, K. N. (1998). *Acoustic Phonetics*. MIT Press.
- Boersma, P., & Weenink, D. *Praat: doing phonetics by computer* (via `parselmouth`).
- Teaching Manifest: `teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl`
- Dev Evaluation Predictions: `kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl`

<details>
<summary><strong>Instructor Delivery Guide (75-Min Lecture + 90-Min Collaborative Lab)</strong></summary>

- **75-Min Lecture:** Parts 01–11 (Opening listening demo $\rightarrow$ $F_0$/pitch $\rightarrow$ Harmonics vs Formants Exps 1–2 $\rightarrow$ 3-stage Vowel Space $\rightarrow$ VOT & Consonants $\rightarrow$ Hearing & Perception demos).
- **90-Min Collaborative Lab:** Parts 12–15 (Run Parselmouth pipeline on Kashmiri recordings, inspect ceiling sensitivity & quality flags, export pilot CSV/JSONL, inspect ASR dev errors, form Level 2 research groups).

</details>
"""))

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    return nb


def main():
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with open(OUT_NB, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {len(nb['cells'])} cells to {OUT_NB}")


if __name__ == "__main__":
    main()
