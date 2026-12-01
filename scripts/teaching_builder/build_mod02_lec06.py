#!/usr/bin/env python3
"""
Builder Script for Module 02, Lecture 06:
"Acoustic Phonetics, Human Hearing and Speech Perception"
AND Module 02 README update.

Generates all 11 standard documents in:
teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/
and updates:
teaching/modules/module_02_speech_and_audio/README.md
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MOD_DIR = BASE_DIR / "teaching/modules/module_02_speech_and_audio"
LECTURE_DIR = MOD_DIR / "lecture_06_acoustic_phonetics_and_perception"

# ---------------------------------------------------------------------------
# Module 02 README.md
# ---------------------------------------------------------------------------
MODULE_README_CONTENT = r"""# Module 02: Science of Human Speech

**Central Question**: *How do humans produce, transmit and perceive speech, and how is linguistic information encoded within acoustic signals?*  
**Module Philosophy**: Understand speech as a natural scientific phenomenon before studying its digital and computational representations.  
**Prerequisites**: Module 01, elementary algebra, trigonometry, and logarithms.  
**Manuscript Contribution**: **Section 3.1 — Kashmiri Acoustic Phonetics Background** (subject to scientific validity of resulting investigations) in [`teaching/manuscript/PAPER_OUTLINE.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/PAPER_OUTLINE.md).

---

## Learning Progression

```
  PHYSICS (L04): How does sound exist and propagate?
         │
         ▼
  BIOLOGY (L05): How does the human body generate speech?
         │
         ▼
  ACOUSTIC PHONETICS (L06): How are different speech sounds encoded?
         │
         ▼
  HUMAN PERCEPTION (L06): How do humans distinguish and recognise speech?
         │
         ▼
  KASHMIRI ASR RESEARCH: Which acoustic distinctions must our system learn?
```

---

## Recommended Teaching Schedule (5h 15m Total)

| Session | Focus | Kashmiri ASR Connection | Duration |
| :--- | :--- | :--- | :---: |
| **L04** | [Physics of Sound and Acoustic Waves](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/README.md) | Acoustic and environmental variability | 75 min |
| **L05** | [Biology of Speech Production and Source-Filter Theory](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/README.md) | Language-specific speech sound production | 75 min |
| **L06** | [Acoustic Phonetics, Human Hearing and Speech Perception](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/README.md) | Acoustic discrimination and potential recognition errors | 75 min |
| **Lab** | Collaborative Acoustic Research Lab (Research Activity 02) | Standardized acoustic measurement & protocol | 90 min |
"""

# ---------------------------------------------------------------------------
# 1. Lecture 06 README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 06: Acoustic Phonetics, Human Hearing and Speech Perception

**Module**: 02 — Science of Human Speech  
**Central Question**: *How is linguistic information encoded in acoustic properties, and how do humans recognise speech despite substantial variability?*  
**Prerequisites**: Lectures 04 and 05. Digital spectrogram math, LPC/autocorrelation derivations, and Mel filterbank equations are deferred to Module 03.

---

## Lecture Overview

This lecture brings together **speech production**, **acoustic physics**, **human auditory perception**, and the **Kashmiri ASR research problem**. Students learn how to distinguish physical $F_0$ from perceptual pitch, separate source harmonics ($f_k = k F_0$) from vocal tract formants ($F_1, F_2, F_3$), read vowel and consonant acoustic cues, understand how the human ear and brain normalize speaker variation and recover noisy speech, and launch a standardized **Kashmiri Acoustic Phonetics Investigation**.

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/lecture_notes.md) | Complete chapter covering Parts 1–6 (Prosody, Harmonics vs. Formants, Vowels, Consonants, Hearing & Perception, Kashmiri Investigation). |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/instructor_script.md) | 75-minute lecture + 90-minute collaborative measurement lab delivery plan. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/mathematical_foundations.md) | Harmonic series ($f_k = k F_0$), $(F_1, F_2)$ acoustic tendencies, VOT/duration quantities, and unvoiced $F_0$ `N/A` discipline. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/code_walkthrough.md) | Using Praat / `parselmouth` as an existing measurement tool with visual verification (deferring LPC/FFT math to Module 03). |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/practical_lab.md) | **Practical Lab 06**: Extracting pitch contours, $F_0$, vowel duration, $F_1, F_2$, trajectories, and VOT on real Kashmiri speech. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/exercises.md) | Analytical exercises on harmonics vs. formants, speaker normalization, consonant cues, and perception. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/solutions.md) | Complete worked solutions. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/quiz.md) | 5 concept-check MCQs with answer key and explanations. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/research_connections.md) | **Research Activity 02** (Level 1 & Level 2), Standard 16-Field Acoustic Measurement Protocol, and Manuscript Section 3.1 outline. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/references.md) | Authoritative scientific and linguistic references (Fant, Stevens, Ladefoged & Johnson, Johnson, Munshi, Praat). |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 06: Acoustic Phonetics, Human Hearing and Speech Perception

**Central Question**: *How is linguistic information encoded in acoustic properties, and how do humans recognise speech despite substantial variability?*

---

## Part 1 — Fundamental Frequency, Pitch and Prosody `[THEORY]`

In Lecture 05, we defined fundamental frequency $F_0 = 1/T_0$ as the physical rate at which the vocal folds open and close. We must carefully separate **physical measurement** from **perceptual experience**:
- **Fundamental frequency ($F_0$)**: A measurable physical rate in Hertz ($\text{Hz}$).
- **Pitch**: The human auditory *perception* of how high or low a sound is on a musical scale. Pitch generally rises with $F_0$, but is also shaped by harmonic structure and loudness.

### Beyond Speaker Identity: Linguistic & Prosodic Roles of $F_0$
Over time, $F_0$ traces a **pitch contour** across an utterance, combining with timing and intensity to create **prosody**:
- **Intonation**: Sentence-level pitch patterns distinguishing statements from questions or signaling turn-taking.
- **Stress & Emphasis**: Highlighting prominent syllables or focused words.
- **Rhythm & Speaking Rate**: Temporal pacing, syllable timing, and pauses.
- **Speaker-Dependent & Emotional Variability**: Vocal fold size differences across speakers plus emotional arousal (excitement, anger, sadness).

> **Important Linguistic Note**: Do **not** assume $F_0$ carries only speaker or emotional information! Even in languages without lexical tone (such as Kashmiri), pitch contours contribute directly to emphasis, phrasing, and sentence interpretation—and Kashmiri metrical/linguistic research explicitly discusses pitch and duration in relation to stress (Munshi, 2012).

---

## Part 2 — Harmonics, Resonances and Formants `[THEORY]`

One of the most important distinctions in all of speech science separates **source harmonics** from **vocal tract formants**:

| Concept | Physical / Perceptual Meaning |
| :--- | :--- |
| **Fundamental frequency ($F_0$)** | Repetition rate of periodic vocal fold excitation |
| **Harmonics ($f_k = k F_0$)** | Discrete frequency components produced by the source at integer multiples of $F_0$ |
| **Resonances** | Natural frequencies at which the vocal tract air column vibrates most strongly |
| **Formants ($F_1, F_2, F_3$)** | Resonance-related concentrations of acoustic energy shaped by the vocal tract filter |
| **Timbre** | Perceptual sound quality influenced by overall spectral and harmonic structure |

For a periodic glottal source with fundamental $F_0$, harmonics sit strictly at:

$$f_k = k F_0 \qquad (k = 1, 2, 3, \dots)$$

When this harmonic ladder passes through the vocal tract filter $H(f)$, harmonics near a vocal tract resonance are amplified, while harmonics between resonances are attenuated. **Formants are the peaks of that spectral envelope—not individual harmonics!**

### Essential Experiments (Partly Independent Control)
1. **Same vowel, different $F_0$**: A speaker sings `/aː/` on a low note ($F_0 = 110\text{ Hz}$) and a high note ($F_0 = 220\text{ Hz}$). Harmonic spacing doubles, yet the formant envelope peaks ($F_1, F_2$) remain in roughly the same region—so listeners hear the **same vowel** at two pitches.
2. **Different vowels, same $F_0$**: A speaker holds a steady pitch ($F_0 = 130\text{ Hz}$) while moving the tongue from `/iː/` to `/aː/` to `/uː/`. Harmonic positions $k F_0$ stay fixed, while formant peaks shift dramatically—so listeners hear **different vowels** at the same pitch.
3. **Speaker-dependent variation**: Two speakers with different vocal tract lengths (e.g., an adult male vs. a child) produce the *same vowel category* using **different absolute formant frequencies**—meaning ASR cannot rely on rigid universal $(F_1, F_2)$ cutoffs!

---

## Part 3 — Acoustic Characteristics of Vowels `[THEORY]`

Vowels are commonly visualized in the two-dimensional **$(F_1, F_2)$ vowel space**, which shows useful *general* articulatory tendencies (not exact one-to-one rules):

| Acoustic Characteristic | General Articulatory Relationship |
| :--- | :--- |
| **Lower $F_1$** | Higher tongue position (e.g., `/i, u, ɨ/`) |
| **Higher $F_1$** | Lower / more open tongue position (e.g., `/a/`) |
| **Higher $F_2$** | Generally more fronted articulation (e.g., `/i, e/`) |
| **Lower $F_2$** | Generally more backed or lip-rounded articulation (e.g., `/u, o/`) |

### Why Real Vowel Acoustics Are Complex
- **Vowel Duration**: Short vs. long vowel pairs differ substantially in duration.
- **Formant Trajectories**: Real vowels inside words rarely sit still—$F_1$ and $F_2$ curve smoothly as articulators enter from and exit toward neighboring consonants (**coarticulation**).
- **Vowel Reduction**: Unstressed or rapid conversational vowels drift toward the center of $(F_1, F_2)$ space.
- **Speaker Variation & Acoustic Overlap**: Because vocal tract length shifts all formants, one speaker's `/e/` can overlap physically in $(F_1, F_2)$ Hz with another speaker's `/i/` or central vowel!

---

## Part 4 — Acoustic Characteristics of Consonants `[THEORY]`

Speech recognition must distinguish far more than vowels. Consonants are encoded through rich temporal and spectral cues (inspected visually via waveforms and precomputed frequency plots here; spectrogram computation math is deferred to Module 03):

| Acoustic Cue | Speech Phenomenon |
| :--- | :--- |
| **Voice Onset Time (VOT)** | Time interval between stop consonant burst release and onset of periodic voicing (distinguishes voiced, voiceless unaspirated, and voiceless aspirated stops) |
| **Burst energy** | Brief, sharp transient spike marking stop consonant release (`/p, t, k/`) |
| **Turbulent noise** | Sustained high-frequency aperiodic energy during frication (`/s, ʃ, f/`) |
| **Formant transitions** | Rapid bending of neighboring vowel $F_1, F_2$ into/out of consonant place of articulation |
| **Periodic excitation** | Low-frequency voicing bar present during voiced consonants (`/b, d, z/`) |
| **Resonances & antiresonances** | Nasal murmur and spectral zeros created when the nasal cavity couples (`/m, n/`) |
| **Closure duration** | Silent or low-energy gap preceding a stop or affricate release |
| **Duration & energy patterns** | Distinguishes affricates (burst + frication) and aspirated stops from plain stops |

---

## Part 5 — Human Hearing and Speech Perception `[THEORY]`

We have traced how speech is produced and how it travels—now: **how do humans perceive and recognize it?**

```
  [Acoustic Pressure Waves] ──► [Outer Ear] ──► [Middle Ear] ──► [Cochlea]
                                                                      │
  [Linguistic Understanding] ◄── [Speech Perception] ◄── [Auditory Processing] ◄── [Auditory Nerve]
```

### Key Auditory & Perceptual Mechanisms
1. **Auditory System & Cochlear Frequency Selectivity**: The outer ear funnels waves to the eardrum; middle-ear bones match acoustic impedance into the fluid-filled **cochlea**, where the basilar membrane acts as a biological frequency analyzer—with finer resolution at lower frequencies than high frequencies (motivating the **Mel scale** in Module 03!).
2. **Hearing Sensitivity & Auditory Masking**: Human hearing is most sensitive around $1\text{–}4\text{ kHz}$; loud sounds at one frequency can **mask** quieter neighboring sounds.
3. **Pitch & Loudness Perception**: Non-linear mappings from physical $F_0$ and pressure to perceived pitch and loudness.
4. **Categorical Perception**: When listeners hear synthetic sounds morphed gradually along a continuum (e.g., changing VOT or $(F_1, F_2)$ between two vowel categories), perception jumps sharply across category boundaries rather than varying smoothly.
5. **Speaker Normalization & Context-Dependent Perception**: Listeners rapidly adapt to a talker's vocal tract size and use surrounding words/expectations to recover **partially obscured or noisy speech** (phonemic restoration).

### Five Human Speech Recognition Demonstrations

| Classroom Demonstration | Scientific Question It Raises |
| :--- | :--- |
| Same vowel spoken by adult male, female, and child | How do humans recognize invariant linguistic categories despite shifted formants? |
| Sentence presented with background noise | How does perception remain robust under masking? |
| Ambiguous word presented alone vs. inside a sentence | How does linguistic context reshape what we hear? |
| Synthetic sounds morphed between two vowel categories | How do listeners carve continuous acoustic space into discrete categories? |
| Partially obscured speech (brief cough/noise gap) | How does the brain reconstruct missing acoustic information? |

---

## Part 6 — Kashmiri Acoustic Phonetics Investigation `[OBSERVED]` / `[HYPOTHESIS]`

Applying Module 02 directly to real Kashmiri recordings (`indicvoices_kashmiri/`, `bolbosh/`, WAAZ, and verified Kashmiri segments—**never** mixing unverified Arabic recitation from `quran_kashmiri/arabic_recitation_only/` with Kashmiri speech!):

| Research Investigation | Target Acoustic Measurements |
| :--- | :--- |
| **Central vowel distinctions** | $(F_1, F_2)$ distributions across central vs. front/back vowels |
| **Short vs. long vowels** | Segment duration distributions ($\text{ms}$) |
| **Palatalized consonants** | Dynamic $F_2$ formant trajectories into/out of consonants |
| **Aspirated consonants** | Voice Onset Time (VOT) and post-burst aspiration noise |
| **Speaker variability** | Cross-speaker $F_0$ and $(F_1, F_2)$ spread |
| **Read vs. spontaneous speech** | Duration, pause structure, vowel reduction, and articulation variability |
| **Potential phonetic confusions** | Examining whether acoustically overlapping sounds correspond to ASR error patterns |

> **Epistemic Discipline**: Explicitly separate **published linguistic facts**, **classroom acoustic measurements (`[OBSERVED]`)**, **observed ASR errors**, and **hypotheses (`[HYPOTHESIS]`)** about their relationship. Five to ten classroom segments teach measurement technique, while broader scientific claims require sufficient speakers, repeated observations, reliable labels, and statistical tests.

---

## Closing Question (Bridge to Module 03)

We now understand how human speech is physically produced, how linguistic cues live inside acoustic waves, and how human ears perceive them. **How can a computer capture these continuous properties digitally, represent them mathematically, and extract useful acoustic features—without corrupting them?**

This leads directly into **Module 03: Digital Speech and Signal Processing**.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 06 & Collaborative Research Lab

## Schedule
- **Lecture 06**: 75 minutes (30 min Theory/Intuition, 25 min Demonstration, 20 min Research Discussion)
- **Collaborative Acoustic Research Lab (Research Activity 02)**: 90 minutes (15 min Protocol Briefing, 45 min Praat/Parselmouth Measurements, 30 min Consolidation & Hypothesis Review)

---

## Lecture 06 Delivery Guide (75 Minutes)

- **00:00 - 00:12 | Part 1: $F_0$, Pitch & Prosody**
  - Contrast physical $F_0$ ($\text{Hz}$) with perceptual pitch. Give a non-tonal example of pitch changing sentence meaning/emphasis, noting Kashmiri stress/pitch research (Munshi, 2012).
- **00:12 - 00:27 | Part 2: Harmonics vs. Formants**
  - Write $f_k = k F_0$. Run the two essential audio demos: same vowel at two $F_0$'s, and two vowels at the same $F_0$. Emphasize: *harmonics = source; formants = filter*.
- **00:27 - 00:40 | Part 3 & 4: Vowel Space $(F_1, F_2)$ & Consonant Cues**
  - Sketch $(F_1, F_2)$ tendencies (height $\leftrightarrow$ $F_1$, frontness $\leftrightarrow$ $F_2$) and emphasize speaker overlap. Walk through the 8 consonant cues (VOT, burst, frication, transitions, voicing, nasal antiresonances, closure, affrication/aspiration) visually without deriving spectrogram math.
- **00:40 - 00:55 | Part 5: Human Hearing & Speech Perception**
  - Trace `Waves -> Outer -> Middle -> Cochlea -> Nerve -> Perception -> Understanding`. Run the 5 human perception demonstrations (noise, context, categorical boundaries, missing speech) and preview why cochlear selectivity motivates the Mel scale in Module 03.
- **00:55 - 01:15 | Part 6: Kashmiri Acoustic Investigation & Protocol Briefing**
  - Warn against mixing Arabic recitation with Kashmiri speech. Introduce **Research Activity 02** (Level 1 + Level 2) and the 16-field **Standard Acoustic Measurement Protocol** (`N/A` for unvoiced $F_0$, never `0`!). Close with the bridge to **Module 03**.
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Mathematical Foundations: Lecture 06

**Scope Note**: Covers harmonic frequency relationships, elementary duration/VOT quantities, and measurement conventions. Fourier/DFT, LPC, and autocorrelation algorithms used internally by Praat are deferred to Module 03.

---

## 1. Harmonic Ladder of Periodic Excitation `[THEORY]`

For a periodic glottal source with fundamental frequency $F_0 = 1 / T_0$, harmonic frequencies occur at integer multiples:

$$f_k = k F_0 \qquad (k = 1, 2, 3, \dots)$$

- $k = 1$: Fundamental frequency ($f_1 = F_0$).
- Adjacent harmonic spacing is strictly constant: $\Delta f_{\text{harmonic}} = f_{k+1} - f_k = F_0$.
- Higher $F_0$ yields **wider spacing** between harmonics, which samples the vocal tract formant envelope more sparsely (making $F_1, F_2$ harder to track visually in high-pitched voices).

---

## 2. Segment Duration & Voice Onset Time (VOT) `[THEORY]`

Given segment start time $t_{\text{start}}$ and end time $t_{\text{end}}$ (in seconds):

$$\text{duration}_{\text{ms}} = (t_{\text{end}} - t_{\text{start}}) \times 1000$$

For a stop consonant with burst release at $t_{\text{burst}}$ and first glottal voicing cycle at $t_{\text{voicing}}$:

$$\mathrm{VOT} = t_{\text{voicing}} - t_{\text{burst}}$$

- $\mathrm{VOT} < 0$: Pre-voiced stop (voicing begins before burst release).
- $\mathrm{VOT} \approx 0\text{–}25\text{ ms}$: Voiceless unaspirated stop.
- $\mathrm{VOT} > 35\text{ ms}$: Aspirated stop.

---

## 3. Measurement Validity Rule for Unvoiced Regions `[DECISION]`

In acoustic databases, unvoiced speech (such as `/s, ʃ, p, t, k/`) has **no periodic vocal fold oscillation**. Setting `f0_hz = 0.0` corrupts mean/variance statistics; unvoiced segments must always record `f0_hz = null / N/A`.
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Measuring Speech With Parselmouth (Praat in Python)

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
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab 06: Measuring Real Kashmiri Speech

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
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 06

## Problem 1: Harmonics vs. Formants
A speaker sustains a vowel with fundamental frequency $F_0 = 140\text{ Hz}$ and vocal tract formants at $F_1 = 500\text{ Hz}$ and $F_2 = 1500\text{ Hz}$.
1. List the first six harmonic frequencies $f_1, \dots, f_6$ produced by the glottal source.
2. Which harmonics receive the strongest amplification near $F_1 = 500\text{ Hz}$?
3. If the speaker raises $F_0$ to $280\text{ Hz}$ while holding the exact same mouth shape, what happens to the harmonic frequencies, and what happens to the formant peaks?

## Problem 2: $(F_1, F_2)$ Vowel Space & Speaker Variation
1. On an $(F_1, F_2)$ plane, describe where a high-front vowel (like `/i/`), a low vowel (like `/a/`), and a central vowel (like `/əː/`) generally sit relative to one another.
2. Explain why comparing raw $F_1, F_2$ values across an adult male and a young child without speaker normalization leads to category overlap.

## Problem 3: Consonant Acoustic Cues
Which acoustic cues would you inspect to distinguish:
1. A voiceless aspirated stop `/tʰ/` from a voiceless unaspirated stop `/t/`?
2. A voiceless fricative `/s/` from a voiced fricative `/z/`?
3. A nasal `/n/` from an oral stop `/d/`?

## Problem 4: Measurement Hygiene
Why is it wrong to record `f0_hz = 0` when measuring an unvoiced fricative like `/ʃ/`?
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions: Lecture 06

## Solution to Problem 1
1. $f_k = k \cdot 140\text{ Hz}$: **$140, 280, 420, 560, 700, 840\text{ Hz}$**.
2. Harmonics $f_3 = 420\text{ Hz}$ and $f_4 = 560\text{ Hz}$ straddle $F_1 = 500\text{ Hz}$ and receive the strongest amplification.
3. Harmonics double to $280, 560, 840, \dots\text{ Hz}$, while the vocal tract resonances ($F_1 \approx 500, F_2 \approx 1500\text{ Hz}$) remain largely unchanged because mouth shape did not change.

## Solution to Problem 2
1. `/i/`: low $F_1$, high $F_2$; `/a/`: high $F_1$, intermediate-low $F_2$; central `/əː/`: intermediate $F_1$ and intermediate $F_2$ between front and back extremes.
2. A child's shorter vocal tract shifts all formants upward in Hz, so the child's absolute $(F_1, F_2)$ for one vowel can overlap an adult's absolute $(F_1, F_2)$ for a different vowel category.

## Solution to Problem 3
1. **VOT** (much longer positive delay before voicing onset for aspirated `/tʰ/`) and post-burst aspiration noise.
2. Presence of low-frequency **periodic voicing bar** alongside turbulent noise in `/z/` vs. turbulent noise alone in `/s/`.
3. Sustained low-frequency **nasal murmur** and **antiresonances** during closure in `/n/` vs. silent closure + sharp burst release in `/d/`.

## Solution to Problem 4
Unvoiced sounds lack periodic vocal fold oscillation—$F_0$ does not exist (`N/A`), it is not physically oscillating at `0 Hz`. Storing `0` biases summary averages and distorts statistical analyses.
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Concept Check Quiz: Lecture 06

## Question 1: Harmonics vs. Formants
Which statement accurately distinguishes harmonics from formants?
- [ ] A) Harmonics are produced by the vocal tract filter, while formants are produced by the lungs.
- [ ] B) Harmonics are integer multiples of $F_0$ from the periodic source, while formants are resonance-related energy peaks shaped by the vocal tract filter.
- [ ] C) Harmonics and formants are identical concepts.
- [ ] D) Formants exist only in unvoiced fricatives.

## Question 2: Linguistic Role of $F_0$
In non-tonal languages like Kashmiri, what information can $F_0$ contours convey?
- [ ] A) Strictly speaker gender and nothing else.
- [ ] B) Speaker cues, emotion, *and* linguistic/prosodic cues such as stress, emphasis, phrasing, and intonation.
- [ ] C) Only consonant place of articulation.
- [ ] D) Only recording sample rate.

## Question 3: Human Speech Perception
Why do human listeners recognize the same vowel spoken by a child and an adult despite large absolute differences in $(F_1, F_2)$ frequencies?
- [ ] A) Because children and adults have identical vocal tract lengths.
- [ ] B) Through perceptual **speaker normalization** and **categorical perception** using relative formant relationships and context.
- [ ] C) Because human ears ignore frequencies above $500\text{ Hz}$.
- [ ] D) Because listeners only use $F_0$ to identify vowels.

## Question 4: Consonant Acoustic Cues
Which acoustic cue primarily distinguishes aspirated from unaspirated voiceless stops?
- [ ] A) Nasal antiresonance
- [ ] B) Voice Onset Time (VOT) and aspiration noise following burst release
- [ ] C) Fundamental frequency during silence
- [ ] D) Stereo channel balance

## Question 5: Acoustic Measurement Protocol
When a student's Praat script outputs an unexpected formant jump on a high-pitched speaker, what is the scientifically proper action?
- [ ] A) Accept the raw automated number without checking.
- [ ] B) Visually inspect the sound and analysis ceiling (`maximum_formant`), adjust parameters appropriately, and document `quality_flag`.
- [ ] C) Replace the value with `0.0`.
- [ ] D) Claim the speaker mispronounced their native language.

## Answer Key
1. **B** | 2. **B** | 3. **B** | 4. **B** | 5. **B**
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Activity 02 — Investigating the Acoustic Characteristics of Kashmiri Speech

## 1. Two-Level Investigation Design

### Level 1 — Compulsory Educational Investigation (Individual Competence)
Every student selects a small verified subset of Kashmiri recordings (excluding non-Kashmiri Arabic recitations) and produces:
- Annotated waveform identifying **voiced vs. unvoiced** regions
- **Pitch contour** and $F_0$ estimates (`N/A` on unvoiced segments)
- Timestamped **vowel annotations** and **duration table**
- **$F_1, F_2$ estimates** and a preliminary **$(F_1, F_2)$ vowel-space figure**
- Short **speaker variability** observation report

### Level 2 — Collaborative Scientific Investigation (Team Research)
Consolidate verified student measurements into a shared, systematically designed study addressing:
> **Provisional Research Question**: *Which acoustic characteristics of Kashmiri speech are associated with systematic recognition errors in multilingual and Kashmiri-specific ASR models?*

Target investigations: central vowel $(F_1, F_2)$ distributions, short vs. long duration contrasts, palatalization trajectories, speaker-dependent variation, read vs. spontaneous speech differences, and acoustic properties vs. ASR error patterns. *(Note: Sample size and statistical design depend on the research question—5–10 segments are an educational pilot, not sufficient for broad language-level claims!)*

---

## 2. Standard 16-Field Acoustic Measurement Protocol

Every consolidated observation row must record:
`sample_id`, `speaker_id`, `dataset_source`, `transcript`, `phoneme_label`, `start_time`, `end_time`, `duration_ms`, `f0_hz`, `f1_hz`, `f2_hz`, `measurement_method`, `analysis_parameters`, `quality_flag`, `reviewer`, `observations`.
- Use consistent measurement points (e.g., **vowel midpoint**) for steady vowels, and **trajectories** for dynamic phenomena like palatalization.
- Never record `f0_hz = 0` for unvoiced regions—mark `null / N/A`.

---

## 3. Module 02 Manuscript Contribution (Provisional Section 3.1)

```
3. Kashmiri Linguistic and Acoustic Background
   3.1 Acoustic Characteristics of Kashmiri Speech
       3.1.1 Vowel System and Central Vowels
       3.1.2 Vowel Duration and Temporal Contrasts
       3.1.3 Palatalization and Consonantal Characteristics
       3.1.4 Acoustic and Speaker Variability
       3.1.5 Implications for Speech Recognition
```

**Proposed Figures** *(include in final manuscript ONLY if verified evidence supports them)*:
- `Figure 1`: Kashmiri vowel-space distribution
- `Figure 2`: Short vs. long vowel duration distributions
- `Figure 3`: Representative palatalization-related formant trajectories
- `Figure 4`: Speaker-dependent acoustic variation
- `Figure 5`: Acoustic characteristics of representative ASR confusions
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# References & Further Reading: Lecture 06

1. **Fant, G.** (1960). *Acoustic Theory of Speech Production*. Mouton & Co.
2. **Stevens, K. N.** (1998). *Acoustic Phonetics*. MIT Press.
3. **Ladefoged, P., & Johnson, K.** (2014). *A Course in Phonetics* (7th ed.). Cengage Learning.
4. **Johnson, K.** (2011). *Acoustic and Auditory Phonetics* (3rd ed.). Wiley-Blackwell.
5. **Rabiner, L. R., & Schafer, R. W.** (2010). *Theory and Applications of Digital Speech Processing*. Pearson.
6. **Munshi, S.** (2012). *The Metrical Structure of Kashmiri Vanɨvun* ([PDF](https://f-book.com/arsmetrica/wp-content/uploads/2012/12/Munshi_2012_The-Metrical-Structure-of-Kashmiri-Van%C9%A8vun.pdf#page=6)). *(Pitch and duration in Kashmiri prosody/stress.)*
7. **Koul, O. N.** *Modern Kashmiri Grammar* ([PDF](https://www.kashmirculturaltrust.in/publications/ModernKashmiriGrammar.pdf#page=23)).
8. **UNSW Voice Acoustics** ([phys.unsw.edu.au](https://phys.unsw.edu.au/jw/voice.html)) & **Praat Formant Analysis FAQ** ([praat.org](https://praat.org/manual/FAQ__Formant_analysis.html)).
"""

FILES = {
    "README.md": README_CONTENT,
    "lecture_notes.md": LECTURE_NOTES_CONTENT,
    "instructor_script.md": INSTRUCTOR_SCRIPT_CONTENT,
    "mathematical_foundations.md": MATH_FOUNDATIONS_CONTENT,
    "code_walkthrough.md": CODE_WALKTHROUGH_CONTENT,
    "practical_lab.md": PRACTICAL_LAB_CONTENT,
    "exercises.md": EXERCISES_CONTENT,
    "solutions.md": SOLUTIONS_CONTENT,
    "quiz.md": QUIZ_CONTENT,
    "research_connections.md": RESEARCH_CONNECTIONS_CONTENT,
    "references.md": REFERENCES_CONTENT,
}


def main():
    print(f"Updating Module 02 README: {MOD_DIR / 'README.md'}")
    (MOD_DIR / "README.md").write_text(MODULE_README_CONTENT.strip() + "\n", encoding="utf-8")

    print(f"Building Module 02, Lecture 06 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        text = content.strip() + "\n"
        file_path.write_text(text, encoding="utf-8")
        lines = len(text.splitlines())
        total_lines += lines
        print(f"  [+] Wrote {filename:28s} ({lines:4d} lines)")
    print(f"\nCompleted Lecture 06! Total lines: {total_lines}")


if __name__ == "__main__":
    main()
