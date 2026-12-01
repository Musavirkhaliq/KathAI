#!/usr/bin/env python3
"""
Builder Script for Module 02, Lecture 05:
"Biology of Speech Production and Source-Filter Theory"

Generates all 11 standard documents in:
teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/

Strictly adheres to Module 02 Prerequisite Boundary:
- Teaches respiration -> phonation -> articulation, myoelastic-aerodynamic theory,
  4 excitation mechanisms, conceptual Source-Filter theory S(f)=E(f)H(f)R(f),
  closed-open tube resonance approximations, and articulatory phonetics bridge.
- Defers Fourier/convolution math and digital filter design to Module 03.
- Supplies a ready-to-use resonator teaching utility in Practical Lab 05.
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MOD_DIR = BASE_DIR / "teaching/modules/module_02_speech_and_audio"
LECTURE_DIR = MOD_DIR / "lecture_05_biology_of_speech_production_and_source_filter"

# ---------------------------------------------------------------------------
# 1. README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 05: Biology of Speech Production and Source-Filter Theory

**Module**: 02 — Science of Human Speech  
**Central Question**: *How does the human body transform airflow into meaningful speech sounds?*  
**Prerequisites**: Lecture 04 (sound waves, frequency, superposition, resonance). Fourier transforms, convolution math, and digital filter design are deferred to Module 03.

---

## Lecture Overview

In Lecture 04, we studied how sound waves travel through air. Now we ask how the human body **creates and sculpts** those waves.

This lecture traces speech production from **respiration** through **phonation** (the myoelastic-aerodynamic mechanism of vocal fold oscillation) and **four acoustic excitation mechanisms** (periodic, turbulent, transient, and combined), into **Gunnar Fant's Source-Filter Theory** ($S(f) = E(f)H(f)R(f)$), idealized **vocal tract tube resonances**, and **articulatory phonetics**—connecting every biological mechanism to Kashmiri speech features.

---

## Learning Objectives

By the end of this lecture, students will be able to:
1. Trace the complete 7-step physiological chain of speech production and describe the role of all major anatomical structures from lungs to lips.
2. Explain the **myoelastic-aerodynamic theory of phonation**, understanding why Bernoulli forces are only one contributing part of coupled tissue-airflow oscillation, and relate vocal fold tension/mass to $F_0 = 1/T_0$.
3. Distinguish **periodic**, **turbulent**, **transient**, and **combined** excitation mechanisms in real speech.
4. Explain **Source-Filter Theory** conceptually ($S(f) = E(f)H(f)R(f)$), including why vocal tract geometry—not just vocal fold vibration—determines vowel identity, while recognizing real source-tract interactions.
5. Apply the closed-open uniform tube approximation $F_n = \frac{(2n-1)c}{4L}$ and explain why real human vocal tracts deviate from those idealized numbers.
6. Connect articulatory gestures (tongue height/advancement, lip rounding, place/manner, voicing, aspiration, nasalization, palatalization, coarticulation) to Kashmiri speech distinctions.

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/lecture_notes.md) | Complete chapter covering Parts 1–6, Kashmiri articulatory connections, and closing bridge to Lecture 06. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/instructor_script.md) | 75-minute delivery plan with throat-vibration demos, bottle/tube resonance analogies, and source-filter audio demos. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/mathematical_foundations.md) | Quantitative treatment of $F_0 = 1/T_0$, conceptual $S(f)=E(f)H(f)R(f)$, and standing-wave quarter-wavelength resonances $F_n = \frac{(2n-1)c}{4L}$. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/code_walkthrough.md) | Walkthrough of the supplied Python teaching resonator utility (abstracting digital filter math until Module 03). |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/practical_lab.md) | **Practical Lab 05**: Building a simplified human voice—varying $F_0$, resonant frequencies, excitation type, and duration independently. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/exercises.md) | Analytical exercises on phonation, excitation modes, tube resonances, and articulatory gestures. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/solutions.md) | Complete worked solutions. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/quiz.md) | 5 concept-check MCQs with answer key and explanations. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/research_connections.md) | Linking Kashmiri articulatory features (central vowels, vowel length, palatalization, affricates, aspiration) to ASR acoustic requirements. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/references.md) | Scientific references on phonation, Source-Filter Theory, and Kashmiri grammar. |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 05: Biology of Speech Production and Source-Filter Theory

**Central Question**: *How does the human body transform airflow into meaningful speech sounds?*

---

## Part 1 — The Human Speech Production System `[THEORY]`

Human speech does not begin at the vocal folds—it is a coordinated physiological process powered by breathing, modulated in the larynx, sculpted by the upper vocal tract, and radiated into air:

```
  [Respiration] ──► [Airflow Generation] ──► [Phonation] ──► [Vocal Tract Modification]
                                                                          │
  [Speech] ◄── [Acoustic Radiation] ◄── [Articulation] ◄──────────────────┘
```

Ten major anatomical structures collaborate across this chain:

| Structure | Physiological & Acoustic Function |
| :--- | :--- |
| **Lungs and diaphragm** | Generate and regulate steady subglottal airflow and pressure |
| **Trachea** | Conducts pressurized airflow upward from the lungs toward the larynx |
| **Larynx** | Cartilaginous housing that protects and positions the vocal folds |
| **Vocal folds** | Pair of muscular-mucosal folds that generate periodic excitation during voicing |
| **Pharynx** | Muscular throat cavity forming the lower part of the resonating vocal tract |
| **Tongue** | Highly flexible primary articulator that reshapes vocal tract geometry |
| **Velum (soft palate)** | Muscular valve controlling acoustic coupling between the oral and nasal cavities |
| **Oral cavity** | Main resonating chamber whose shape selects vowel and consonant resonances |
| **Nasal cavity** | Fixed upper resonating chamber contributing nasal resonances when the velum lowers |
| **Teeth and lips** | Active/passive articulators creating constrictions, closures, and radiation shaping |

---

## Part 2 — How the Voice Is Generated `[THEORY]`

When we speak a vowel or a voiced consonant, the vocal folds open and close rapidly—hundreds of times per second—chopping steady lung airflow into a rapid train of air puffs. How does that oscillation sustain itself?

### The Myoelastic-Aerodynamic Theory of Phonation

Voice production is governed by **myoelastic-aerodynamic theory**: self-sustained oscillation arising from the coupled interaction between **aerodynamic forces** and **muscular/tissue elasticity**:
1. **Subglottal Air Pressure**: The lungs push air upward beneath closed or nearly closed vocal folds, building subglottal pressure.
2. **Opening Phase**: When subglottal pressure exceeds the tissue resistance holding the folds together, the folds are blown apart from bottom to top, releasing a puff of air.
3. **Restoring Forces (Elasticity + Aerodynamics)**: As air rushes through the narrow glottal gap, local aerodynamic pressure drops (**Bernoulli effect** contributes suction), while **vocal fold tissue elasticity** pulls the stretched tissue back toward the midline.
4. **Muscle-Controlled Tension & Self-Sustained Cycle**: Because the lower and upper margins of the vocal folds move slightly out of phase, net energy transfers from airflow into tissue motion, sustaining oscillation as long as lung pressure continues.

> **Scientific Precision**: The Bernoulli effect is *one contributing aerodynamic mechanism*, **not** the complete explanation of phonation. True phonation requires coupled aerodynamic pressure gradients and viscoelastic tissue dynamics.

### Fundamental Frequency ($F_0$)

Each complete open-close cycle takes period $T_0$, giving the **fundamental frequency** of vocal fold vibration:

$$F_0 = \frac{1}{T_0}$$

- Adjusting **laryngeal muscle tension** stretches and thins the folds, raising $F_0$ (higher pitch).
- Larger **effective vibrating mass** (typical of adult male vocal folds vs. female or child vocal folds) vibrates more slowly, lowering $F_0$.

---

## Part 3 — Different Mechanisms of Speech Sound Production `[THEORY]`

Not all speech sounds use vocal fold vibration. Speech uses four primary acoustic excitation mechanisms:

| Mechanism | Physical Process | Speech Examples |
| :--- | :--- | :--- |
| **1. Periodic excitation** | Self-sustained vocal fold vibration | Vowels (`/a, i, u, əː/`), glides (`/j, w/`) |
| **2. Turbulent excitation** | Steady air forced through a narrow constriction, creating chaotic eddies | Voiceless fricatives (`/s, ʃ, f, h/`) |
| **3. Transient excitation** | Complete closure blocks airflow, pressure builds, then releases suddenly | Voiceless stops/plosives (`/p, t, k/`) |
| **4. Combined excitation** | Multiple interacting sources active together or in tight sequence | Voiced fricatives (`/z, ʒ/`), affricates (`/t͡ʃ, t͡s/`) |

### Classroom Touch-and-Feel Check
Place two fingers lightly on the front of your throat (larynx):
- Say **"zzzzzz"** continuously: you feel strong vibration (*periodic + turbulent*).
- Switch to **"ssssss"** without moving your tongue: the throat vibration stops immediately (*purely turbulent*).
- Real connected speech constantly blends and alternates across all four mechanisms!

---

## Part 4 — Source-Filter Theory `[THEORY]`

The central organizing framework of acoustic speech science is **Gunnar Fant's Source-Filter Theory** (1960), which models speech production as three conceptually separable stages:

```
  [SOURCE: Vocal fold excitation or turbulence]
                        │
                        ▼
  [FILTER: Vocal tract resonances]
                        │
                        ▼
  [RADIATION: Sound emitted from mouth or nose]
                        │
                        ▼
  [OBSERVED SPEECH SIGNAL]
```

In the frequency domain, this simplified linear model is written conceptually as:

$$S(f) = E(f) \, H(f) \, R(f)$$

where:
- $E(f)$: **Excitation characteristics** (e.g., periodic glottal harmonics or turbulent noise spectrum).
- $H(f)$: **Vocal tract response** (which frequencies the oral/pharyngeal/nasal cavities amplify or damp).
- $R(f)$: **Radiation characteristics** (how pressure waves radiate from the lips/nostrils into open air, adding a slight high-frequency boost).
- $S(f)$: **Resulting observed speech signal**.

*(We will study the exact mathematics of frequency-domain multiplication and time-domain convolution in Module 03.)*

### Crucial Physical Insight & Model Limitation
- **Why Source-Filter Matters**: Passing the **exact same excitation** $E(f)$ through different vocal tract filters $H_1(f), H_2(f)$ produces completely different vowels! Vocal fold vibration alone does *not* determine vowel identity—vocal tract geometry does.
- **Approximation Caveat**: The clean separation $E(f) H(f) R(f)$ is a **useful linear approximation**. In real human speech, acoustic pressures inside the pharynx can interact back with the vibrating vocal folds (source–filter coupling).

---

## Part 5 — Vocal Tract Resonance `[THEORY]`

How does a hollow air-filled tube—our vocal tract—create resonances? Think of everyday acoustic analogies:
- **Blowing across the top of a glass bottle**: A tall, narrow air column produces a low natural resonance; adding water shortens the air column and raises the pitch.
- **Organ pipes and wind instruments**: Longer tubes support longer wavelengths and lower resonant frequencies.

### Ideal Closed-Open Tube Approximation
We can approximate a neutral adult vocal tract (closed at the vibrating glottis, open at the lips) as a uniform cylindrical tube of length $L \approx 17\text{ cm} = 0.17\text{ m}$. Standing waves form whenever an odd number of quarter-wavelengths fits inside $L$:

$$F_n = \frac{(2n - 1) c}{4 L} \qquad (n = 1, 2, 3, \dots)$$

Using $c = 343\text{ m/s}$ and $L = 0.17\text{ m}$ ($\frac{c}{4L} = \frac{343}{0.68} \approx 504.4\text{ Hz}$):

| Resonance | Odd Harmonic Factor | Approximate Frequency |
| :---: | :---: | :---: |
| **$F_1$** | $1 \times 504.4\text{ Hz}$ | **504 Hz** |
| **$F_2$** | $3 \times 504.4\text{ Hz}$ | **1,513 Hz** |
| **$F_3$** | $5 \times 504.4\text{ Hz}$ | **2,522 Hz** |
| **$F_4$** | $7 \times 504.4\text{ Hz}$ | **3,531 Hz** |

> **Why These Numbers Are Only Idealized Approximations**: Real human vocal tracts are **not** uniform cylinders! They have curved, nonuniform cross-sectional areas, vary in length across men, women, and children, shift shape continuously as the tongue/jaw/lips move, and open a side branch into the nasal cavity whenever the velum lowers.

---

## Part 6 — Articulation and Speech Sound Formation `[THEORY]`

Moving specific articulators reshapes $H(f)$ and switches excitation modes to produce the sounds of human language:

- **Vowel Articulation**: Shaped by **tongue height** (high vs. low), **tongue advancement** (front vs. central vs. back), and **lip rounding** (protruding vs. spreading the lips, which lengthens/shortens the tract).
- **Consonant Place & Manner of Articulation**: *Where* the constriction occurs (lips, teeth, alveolar ridge, palate, velum, glottis) and *how* airflow is modified (stop, fricative, affricate, nasal, approximant).
- **Voicing & Aspiration**: Whether vocal folds vibrate during closure/constriction, and the timing of voicing onset after a stop burst (**aspiration** adds a brief puff of turbulent breath before vowel voicing starts).
- **Nasalization**: Lowering the velum couples the nasal cavity into $H(f)$.
- **Secondary Articulation & Palatalization**: Adding a simultaneous secondary constriction—such as raising the tongue blade toward the hard palate (**palatalization**) while pronouncing a primary consonant.
- **Coarticulation**: Neighboring articulatory gestures overlap in time so each sound reflects the preceding and following sounds.

*(A complete phonological inventory of Kashmiri is deferred to Module 04.)*

---

## Our Kashmiri ASR Research Connection

Published linguistic descriptions of Kashmiri document rich phonological distinctions—including central vowels, contrastive vowel length, palatalization, affricates, and aspiration—that translate directly into biological and acoustic differences `[THEORY]`:

| Kashmiri Speech Feature | Underlying Biological & Acoustic Mechanism |
| :--- | :--- |
| **Central vowels** | Intermediate vocal tract geometry & tongue body positioning |
| **Long and short vowels** | Temporal control of sustained vocal tract configuration |
| **Palatalized consonants** | Secondary tongue-blade raising superimposed on primary consonant |
| **Affricates** | Tightly coupled transient release followed immediately by turbulent frication |
| **Aspirated consonants** | Coordinated delay between burst release and onset of vocal fold phonation |
| **Coarticulation** | Overlapping articulatory gestures in fluent connected speech |

An ASR system must learn the **acoustic consequences** of all these articulatory distinctions. *(Epistemic caution: while these features motivate careful acoustic modeling, we avoid assuming without phoneme-level error evidence that these features alone caused historical failures such as the early Urdu baseline.)*

---

## Closing Question (Bridge to Lecture 06)

Different vocal tract configurations and excitation modes clearly produce physically distinct acoustic waves. **How can we measure and map those acoustic differences systematically—and how do human ears and brains actually perceive and recognize them?**

That question launches **Lecture 06: Acoustic Phonetics — Pitch, Harmonics, Formants and Resonances**.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 05 (Biology & Source-Filter Theory)

## Pedagogical Approach
Keep anatomy functional rather than purely memorized: tie every organ to *what it does to airflow or resonance*. Avoid presenting Bernoulli suction as the whole story of phonation—emphasize coupled tissue elasticity and aerodynamics. Make **Part 4 (Source-Filter Theory)** unforgettable with a live audio demo where the *same* buzzer source turns into different vowels as resonances shift.

**Duration**: 75 Minutes (+ Practical Lab 05)

---

## Delivery Timetable

- **00:00 - 00:12 | Part 1: Complete Physiological Process**
  - Trace `Respiration -> Airflow -> Phonation -> Vocal Tract -> Articulation -> Radiation -> Speech` and walk through the 10 anatomical structures.
- **00:12 - 00:25 | Part 2: Myoelastic-Aerodynamic Phonation**
  - Explain coupled subglottal pressure, tissue elasticity, muscle tension, and aerodynamic forces (noting Bernoulli is only part of the mechanism). Define $F_0 = 1/T_0$.
- **00:25 - 00:35 | Part 3: Four Excitation Mechanisms**
  - Have the whole class touch their throats for `zzzzz` vs `sssss`, then try `/p/` vs `/t͡ʃ/`.
- **00:35 - 00:50 | Part 4: Source-Filter Theory ($S(f) = E(f) H(f) R(f)$)**
  - Explain conceptually (no Fourier/convolution math yet!). Play the live Python demo: fixed $F_0$ source + changing resonance filters $\to$ different vowel sounds!
- **00:50 - 01:02 | Part 5: Tube Resonances**
  - Use bottle/organ pipe analogies before deriving $F_n = \frac{(2n-1)c}{4L}$ ($504, 1513, 2522, 3531\text{ Hz}$ for $17\text{ cm}$), and explain why real tracts deviate.
- **01:02 - 01:15 | Part 6 & Kashmiri Connection**
  - Bridge to articulation (height, frontness, rounding, aspiration, palatalization, coarticulation) and Kashmiri speech features; pose **Closing Question** to Lecture 06.
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Mathematical Foundations: Lecture 05

**Scope Note**: Develops fundamental frequency $F_0$, conceptual Source-Filter factorization $S(f)=E(f)H(f)R(f)$, and ideal closed-open tube standing-wave formulas. Spectral multiplication/convolution and digital filter design are deferred to Module 03.

---

## 1. Fundamental Frequency and Glottal Period `[THEORY]`

If vocal fold oscillation repeats every $T_0$ seconds, the fundamental frequency is:

$$F_0 = \frac{1}{T_0} \quad [\text{Hz}]$$

For example, $T_0 = 8\text{ ms} = 0.008\text{ s}$ yields $F_0 = 1 / 0.008 = 125\text{ Hz}$.

---

## 2. Conceptual Source-Filter Factorization `[THEORY]`

Under the simplified linear approximation:

$$S(f) = E(f) \, H(f) \, R(f)$$

- $E(f)$: Excitation spectrum (harmonic train or turbulent noise).
- $H(f)$: Vocal tract transfer response (determined by cavity geometry).
- $R(f)$: Lip/nostril radiation characteristic.

---

## 3. Closed-Open Uniform Tube Standing Waves `[THEORY]`

Consider a lossless uniform cylindrical tube of length $L$ closed at $x = 0$ (glottis) and open at $x = L$ (lips):
- At $x = 0$ (rigid boundary): particle velocity is zero (velocity node / pressure antinode).
- At $x = L$ (open to free air): acoustic pressure is zero (pressure node / velocity antinode).

The longest standing wave fitting these boundary conditions has one-quarter of its wavelength inside length $L$: $\lambda_1 / 4 = L \implies \lambda_1 = 4L$. Higher modes add half-wavelengths, so only odd quarter-wavelengths fit:

$$\lambda_n = \frac{4L}{2n - 1} \qquad (n = 1, 2, 3, \dots)$$

Using $F_n = c / \lambda_n$:

$$F_n = \frac{(2n - 1) c}{4 L}$$

For $L = 0.17\text{ m}$ and $c = 343\text{ m/s}$:
- $F_1 = \frac{1 \times 343}{4 \times 0.17} = \frac{343}{0.68} \approx 504\text{ Hz}$
- $F_2 = 3 \times 504.4 \approx 1,513\text{ Hz}$
- $F_3 = 5 \times 504.4 \approx 2,522\text{ Hz}$
- $F_4 = 7 \times 504.4 \approx 3,531\text{ Hz}$
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Supplied Teaching Resonator Utility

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
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab 05: Building a Simplified Human Voice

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
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 05

## Problem 1: Phonation Mechanics
Why is explaining vocal fold vibration solely via the Bernoulli effect scientifically incomplete? Summarize the **myoelastic-aerodynamic theory** in 3–4 sentences.

## Problem 2: Excitation Mechanisms
Classify each sound below by its primary excitation mechanism (*periodic*, *turbulent*, *transient*, or *combined*):
1. Sustained vowel `/aː/`
2. Voiceless fricative `/ʃ/`
3. Voiceless stop `/k/` release
4. Voiced affricate `/d͡ʒ/`

## Problem 3: Ideal Closed-Open Tube Resonances
Assume $c = 343\text{ m/s}$.
1. Compute the first three idealized resonant frequencies ($F_1, F_2, F_3$) for a child's shorter vocal tract of length $L = 12.0\text{ cm} = 0.12\text{ m}$.
2. Compare these with the adult $17\text{ cm}$ values ($504, 1513, 2522\text{ Hz}$). Explain why shorter vocal tracts produce higher resonant frequencies.
3. Give two anatomical reasons why real human vowels do not always match these exact numbers.

## Problem 4: Source-Filter Independence & Coupling
Explain why a soprano singer and a bass singer can sing the same vowel `/aː/` at completely different pitches while listeners still recognize the same vowel. Then state one limitation of the simplified $S(f) = E(f)H(f)R(f)$ model.
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions: Lecture 05

## Solution to Problem 1
While Bernoulli suction helps draw the vocal folds inward as air speeds through the glottis, oscillation cannot sustain itself without **viscoelastic tissue restoring forces**, **muscle-controlled fold tension**, and **subglottal air pressure** driving asymmetric lower-to-upper margin motion. Together, these coupled fluid and tissue forces form the **myoelastic-aerodynamic** mechanism.

## Solution to Problem 2
1. `/aː/`: **Periodic** excitation (vocal fold vibration).
2. `/ʃ/`: **Turbulent** excitation (air forced through narrow palatal constriction).
3. `/k/`: **Transient** excitation (sudden pressure release after velar closure).
4. `/d͡ʒ/`: **Combined** excitation (voicing + transient stop release + turbulent frication).

## Solution to Problem 3
1. For $L = 0.12\text{ m}$:
   $$\frac{c}{4L} = \frac{343}{0.48} \approx 714.6\text{ Hz}$$
   - $F_1 \approx \mathbf{715\text{ Hz}}$, $F_2 = 3 \times 714.6 \approx \mathbf{2,144\text{ Hz}}$, $F_3 = 5 \times 714.6 \approx \mathbf{3,573\text{ Hz}}$.
2. Shorter tubes fit shorter wavelengths ($\lambda_n \propto L$), which correspond to higher resonant frequencies ($F_n \propto 1/L$).
3. Real vocal tracts have **nonuniform cross-sectional area** shaped by tongue/lips and can couple to the **nasal cavity** via the velum.

## Solution to Problem 4
The two singers have different glottal excitation rates $F_0$ (different $E(f)$), yet shape their oral/pharyngeal cavities into similar resonant configurations $H(f)$, producing recognizable vowel formants. One limitation of $S(f) = E(f)H(f)R(f)$ is that real phonation can exhibit **source-filter interaction**, where vocal tract pressures feed back onto vocal fold oscillation.
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Concept Check Quiz: Lecture 05

## Question 1: Phonation Theory
Which statement accurately describes human vocal fold vibration?
- [ ] A) The Bernoulli effect alone completely explains vocal fold oscillation.
- [ ] B) Phonation relies on coupled myoelastic-aerodynamic interactions between subglottal pressure, tissue elasticity, muscle tension, and airflow.
- [ ] C) The tongue vibrates at $120\text{ Hz}$ to create voicing.
- [ ] D) The velum generates glottal pulses.

## Question 2: Excitation Mechanisms
Which speech sound combines **transient release** immediately followed by **turbulent frication**?
- [ ] A) Pure vowel `/i/`
- [ ] B) Affricate (e.g., `/t͡ʃ/` or `/t͡s/`)
- [ ] C) Nasal `/m/`
- [ ] D) Whispered pause

## Question 3: Source-Filter Theory
If you keep the vocal fold excitation $E(f)$ completely fixed and change only the vocal tract filter $H(f)$, what changes perceptually?
- [ ] A) Primarily vowel/phonetic quality, even at the same pitch.
- [ ] B) Only the file format.
- [ ] C) Only the speaking duration.
- [ ] D) Nothing—vocal folds alone determine vowel identity.

## Question 4: Tube Resonance
Under $F_n = \frac{(2n-1)c}{4L}$, if a speaker has a shorter vocal tract ($L$ decreases), what happens to the idealized resonant frequencies?
- [ ] A) They decrease.
- [ ] B) They increase.
- [ ] C) They remain identical.
- [ ] D) Only $F_1$ changes while $F_2$ stays zero.

## Question 5: Scientific Caution
When connecting Kashmiri linguistic features (central vowels, palatalization, affricates) to ASR research, what is the scientifically sound stance in Module 02?
- [ ] A) Assume without testing that central vowels caused every error in the historical Urdu baseline.
- [ ] B) Understand how articulatory distinctions shape the acoustic signal so an ASR model must learn them, while verifying specific failure causes with evidence later.
- [ ] C) Ignore vowel length because computers ignore duration.
- [ ] D) Claim the vocal tract is a rigid uniform cylinder.

## Answer Key
1. **B** | 2. **B** | 3. **A** | 4. **B** | 5. **B**
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Connections: Lecture 05

## Biological & Acoustic Mechanisms in Kashmiri Speech `[THEORY]`

Published grammatical and phonological descriptions of Kashmiri (e.g., Koul, 2005; Wali & Koul, 1997) document articulatory distinctions that directly govern the acoustic patterns our ASR models must learn:

1. **Central Vowels**: Intermediate tongue-body positioning shifts vocal tract cross-sectional geometry $H(f)$ between front and back extremes.
2. **Contrastive Vowel Length**: Requires precise temporal maintenance of vocal tract resonances.
3. **Palatalized Consonants**: Secondary tongue-blade elevation overlaps primary consonant articulation, altering neighboring vocal tract transitions.
4. **Affricates & Aspirated Stops**: Tight coordination between transient release, turbulent frication, and delayed voicing onset.
5. **Coarticulation**: Rapidly overlapping articulatory gestures in fluent speech (especially spontaneous WAAZ discourse).

*(Reminder: Establish causal ASR error claims only through controlled evidence in later modules—never assume articulatory features alone explain historical baseline failures.)*
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# References & Further Reading: Lecture 05

1. **Fant, G.** (1960). *Acoustic Theory of Speech Production*. Mouton & Co., The Hague.
2. **Titze, I. R.** (2000). *Principles of Voice Production* (2nd ed.). National Center for Voice and Speech. *(Myoelastic-aerodynamic phonation and tissue-airflow coupling.)*
3. **Coleman, J.** *The Source-Filter Model of Speech Production*. Oxford University Phonetics Lab ([phon.ox.ac.uk](https://www.phon.ox.ac.uk/jcoleman/source_filter.htm)).
4. **Stevens, K. N.** (1998). *Acoustic Phonetics*. MIT Press.
5. **Koul, O. N., & Wali, K.** *Modern Kashmiri Grammar* / *Kashmiri: A Cognitive-Descriptive Grammar*. *(Published documentation of Kashmiri vowel and consonant distinctions.)*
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
    print(f"Building Module 02, Lecture 05 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        text = content.strip() + "\n"
        file_path.write_text(text, encoding="utf-8")
        lines = len(text.splitlines())
        total_lines += lines
        print(f"  [+] Wrote {filename:28s} ({lines:4d} lines)")
    print(f"\nCompleted Lecture 05! Total lines: {total_lines}")


if __name__ == "__main__":
    main()
