#!/usr/bin/env python3
"""
Builder Script for Module 02, Lecture 04:
"Physics of Sound and Acoustic Waves"

Generates all 11 standard documents in:
teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/

Strictly adheres to Module 02 Prerequisite Boundary:
- Elementary algebra, trigonometry, logarithms, and Module 01.
- No Fourier transforms, sampling theorems, quantization, neural nets, or ASR decoding.
- Distinguishes physical vs. perceptual properties and digital dBFS vs. calibrated dB SPL.
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MOD_DIR = BASE_DIR / "teaching/modules/module_02_speech_and_audio"
LECTURE_DIR = MOD_DIR / "lecture_04_physics_of_sound_and_waves"

# ---------------------------------------------------------------------------
# 1. README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 04: Physics of Sound and Acoustic Waves

**Module**: 02 — Science of Human Speech  
**Central Question**: *What is sound, and how can a physical disturbance in air carry information from one person to another?*  
**Prerequisites**: Module 01, elementary algebra, trigonometry, and logarithms. No Fourier analysis, sampling theory, or neural networks appear in this lecture.

---

## Lecture Overview

Before we study how the human vocal tract produces speech (Lecture 05) or how computers digitize it (Module 03), we must understand the physical medium itself: **sound waves in air**.

This lecture builds from physical intuition—vibrating objects, molecular compression and rarefaction, and traveling pressure waves—to sinusoidal wave representations, superposition and interference, real-world room propagation (reflection, absorption, diffraction, resonance, attenuation, noise), and acoustic intensity / decibels, while carefully distinguishing **physical measurements** from **human perception** and **calibrated SPL** from **digital dBFS**.

---

## Learning Objectives

By the end of this lecture, students will be able to:
1. Explain physically why sound requires an elastic medium and how **energy propagates** without bulk transport of air molecules.
2. Relate wave parameters ($A, T, f, \lambda, \phi, c$) and interpret a traveling sinusoidal pressure wave $p(x,t) = A\sin(2\pi f t - k x + \phi)$.
3. Explain via **superposition** how pure sinusoids combine into complex periodic waves, harmonics, aperiodic noise, and transient bursts—laying the physical intuition for spectral analysis in Module 03.
4. Trace how physical environments transform **original speech** into **received speech** through reflection, absorption, interference, diffraction, resonance, attenuation, and background noise.
5. Calculate RMS acoustic pressure, plane-wave intensity, and Sound Pressure Level ($L_p$ in dB SPL), and explain why digital audio files measure **relative dBFS** rather than calibrated SPL.
6. Distinguish physical acoustic properties (frequency, intensity, spectrum, timing) from perceptual experiences (pitch, loudness, timbre, rhythm).

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/lecture_notes.md) | Complete reading chapter covering Parts 1–5, Kashmiri acoustic domain connections, and closing bridge to Lecture 05. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/instructor_script.md) | 75-minute delivery script with physical demonstrations and board layouts. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/mathematical_foundations.md) | Wave kinematics, harmonic superposition, RMS/intensity/dB SPL, dBFS, and optional 3D wave equation extension. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/code_walkthrough.md) | Clean Python examples for generating sinusoids, simulating echoes/noise, and computing relative dBFS. |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/practical_lab.md) | **Practical Lab 04**: 7 hands-on acoustic experiments (pure tones, amplitude, phase, harmonics, noise, reverb, relative RMS/dBFS on Kashmiri audio). |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/exercises.md) | Analytical problems on wave kinematics, phase interference, room propagation, and decibel calculations. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/solutions.md) | Complete step-by-step worked solutions. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/quiz.md) | 5 concept-check MCQs with answer key and explanations. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/research_connections.md) | Connecting environmental acoustics to Kashmiri corpus domains without overclaiming historical physical audits. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/references.md) | Foundational readings in physical acoustics and psychoacoustics. |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 04: Physics of Sound and Acoustic Waves

**Central Question**: *What is sound, and how can a physical disturbance in air carry information from one person to another?*

---

## Part 1 — Understanding Sound Physically `[THEORY]`

Before writing a single equation, picture what happens when you strike a tuning fork or clap your hands:

1. **A Vibrating Object Disturbs Nearby Air**: As the surface moves outward, it pushes neighboring air molecules closer together (**compression**). As it springs inward, it leaves behind a region of lower molecular density (**rarefaction**).
2. **Sound Requires an Elastic Medium**: In a vacuum, there are no molecules to collide and pass along the push. Sound cannot travel through empty space; it requires air, water, or a solid medium.
3. **Energy Propagates—Matter Does Not**: Individual air molecules do **not** fly across the room from a speaker's mouth to a listener's ear! Each molecule oscillates back and forth around its local equilibrium position, passing mechanical momentum and energy to its neighbors—much like a ripple passing down a line of standing dominoes or a stadium wave.
4. **Longitudinal vs. Transverse Waves**: In a **transverse** wave (such as a plucked guitar string or ripples on water), the medium oscillates perpendicular to the wave's travel direction. Sound in air is a **longitudinal** wave: air molecules oscillate *parallel* to the direction the sound travels.

```
     Rarefaction       Compression       Rarefaction       Compression
  ..  |   |   |   |  |||||||||||||||  |   |   |   |  |||||||||||||||  ..
  ──────────────────────────────────────────────────────────────────────►
                        Direction of Energy Propagation (x)
```

### Acoustic Pressure Fluctuations

At rest, air around us exerts a steady **ambient atmospheric pressure** $P_{\text{ambient}} \approx 101,325\text{ Pa}$ ($101.325\text{ kPa}$ at sea level). When sound passes by, the total instantaneous pressure $P(t)$ fluctuates slightly above and below that baseline:

$$P(t) = P_{\text{ambient}} + p(t)$$

where $p(t)$ is the **acoustic sound pressure** (the deviation from ambient pressure). In human speech, $p(t)$ is extraordinarily small—typically around $0.02\text{ to }0.2\text{ Pa}$, less than one-millionth of atmospheric pressure! Yet our ears and microphones detect these microscopic oscillations with remarkable precision.

---

## Part 2 — Mathematical Representation of Sound `[THEORY]`

The simplest possible acoustic oscillation is a pure tone (a single smooth sinusoidal vibration). Six fundamental properties describe such a wave:

| Property | Symbol | Physical Meaning |
| :--- | :---: | :--- |
| **Amplitude** | $A$ | Maximum magnitude of pressure oscillation around equilibrium |
| **Period** | $T$ | Time required for one complete oscillation cycle (seconds, $\text{s}$) |
| **Frequency** | $f$ | Number of complete cycles per second ($\text{Hz} = \text{s}^{-1}$) |
| **Wavelength** | $\lambda$ | Spatial distance between two consecutive compressions (meters, $\text{m}$) |
| **Phase** | $\phi$ | Relative starting position within an oscillation cycle (radians) |
| **Wave speed** | $c$ | Speed at which the disturbance propagates through the medium ($c \approx 343\text{ m/s}$ in dry air at $20^\circ\text{C}$) |

Frequency and period are exact reciprocals, and wave speed links frequency and wavelength:

$$f = \frac{1}{T}, \qquad c = f \lambda$$

### Traveling Sinusoidal Acoustic Wave

Because an acoustic wave varies across **both space ($x$) and time ($t$)**, a pure plane wave propagating in the $+x$ direction is written as:

$$p(x, t) = A \sin(2\pi f t - k x + \phi)$$

where the **angular wavenumber** $k$ measures spatial oscillation per meter:

$$k = \frac{2\pi}{\lambda}$$

- At a **fixed microphone position** ($x = x_0$), $p(x_0, t)$ oscillates purely in time at frequency $f$.
- At a **frozen instant in time** ($t = t_0$), $p(x, t_0)$ forms a spatial pressure wave with peak-to-peak spacing $\lambda$.

> **Optional Mathematical Extension — The Acoustic Wave Equation**:  
> In three-dimensional lossless air, small pressure perturbations $p(\mathbf{x}, t)$ satisfy the linear **acoustic wave equation**:
> $$\nabla^2 p - \frac{1}{c^2} \frac{\partial^2 p}{\partial t^2} = 0$$
> Every traveling wave of the form $p(x, t) = A \sin(2\pi f t - k x + \phi)$ with $c = f\lambda$ is an exact solution to this partial differential equation. *(A full fluid-dynamics derivation is omitted here.)*

---

## Part 3 — Superposition and Complex Sound `[THEORY]`

Real human speech is never a single pure sine wave. Why? Because air pressure obeys the **Principle of Linear Superposition**: when multiple waves arrive at the same point simultaneously, the net pressure is simply their sum:

$$p_{\text{total}}(t) = p_1(t) + p_2(t) + \dots + p_K(t)$$

```
  Single Sinusoidal Oscillation
               │
               ▼
  Multiple Simultaneous Oscillations
               │
               ▼
         Superposition
               │
               ▼
  Constructive & Destructive Interference
               │
               ▼
    Complex Acoustic Waveform
               │
               ▼
         Human Speech
```

### Building Intuition for Complex Sounds (Without Fourier Transforms Yet!)
- **Pure Tone**: A single sinusoid $A\sin(2\pi f t + \phi)$.
- **Constructive vs. Destructive Interference**: Two identical-frequency waves in phase ($\Delta\phi = 0$) add to double amplitude ($2A$); exactly out of phase ($\Delta\phi = \pi$) they cancel completely ($0$).
- **Harmonic Series & Periodic / Quasi-Periodic Sounds**: When multiple sinusoids oscillate at integer multiples ($k f_0$) of a common fundamental frequency $f_0$, they form a rich **harmonic** complex wave:
  $$x(t) = \sum_{k=1}^{K} A_k \sin(2\pi k f_0 t + \phi_k)$$
  Voiced vowels are **quasi-periodic**—nearly repeating every $1/F_0$ seconds, with slight natural variations from cycle to cycle.
- **Aperiodic Signals & Noise**: Random, non-repeating pressure fluctuations containing energy spread across many non-harmonic frequencies (like air hissing in `/s/` or `/ʃ/`, or street traffic noise).
- **Transient Acoustic Events**: Brief, sudden bursts of pressure (like clapping hands or releasing a `/p/`, `/t/`, or `/k/` stop consonant).
- **Amplitude Envelopes**: The slower overall rise and fall in loudness shaping syllables and words over tens or hundreds of milliseconds.

---

## Part 4 — Sound Propagation and Recording Environments `[THEORY]`

In real life, a microphone almost never captures the exact sound wave that left the speaker's lips. Between the mouth and the microphone, the physical environment reshapes the wave:

```
  [Original Speech] ──► [Physical Environment] ──► (Reflection + Noise + Attenuation) ──► [Received Speech]
```

| Physical Phenomenon | What Happens to the Wave | Relevance to Speech Recognition |
| :--- | :--- | :--- |
| **Reflection** | Waves bounce off walls, floors, and ceilings | Creates **echoes** and **reverberation** that smear rapid consonants |
| **Absorption** | Soft surfaces (carpets, curtains, air) convert acoustic energy to heat | **Frequency-dependent energy loss** (high frequencies attenuate faster) |
| **Interference** | Direct speech combines with delayed reflections | Boosts some frequencies and cancels others (comb filtering) |
| **Diffraction** | Waves bend around obstacles (tables, speaker's head) | Explains why you hear someone speaking around a corner |
| **Resonance** | Enclosed spaces (or tubes!) amplify specific natural frequencies | Small rooms/boxes color the voice with artificial booming |
| **Attenuation** | Sound spreads outward; energy per unit area drops with distance | Distant microphones capture much weaker speech relative to room noise |
| **Background Noise** | Independent sources (fans, traffic, crowd) add via superposition | Masks quiet consonants and alters observed waveforms |

This physical chain explains **why recording conditions, room acoustics, and microphone distance create domain mismatch** in ASR systems.

---

## Part 5 — Acoustic Energy, Intensity, Decibels, and Perception `[THEORY]`

### 5.1 RMS Pressure, Impedance, and Intensity
Because $p(t)$ swings equally positive and negative, we summarize wave strength over duration $T$ using **Root-Mean-Square (RMS) acoustic pressure**:

$$p_{\mathrm{rms}} = \sqrt{\frac{1}{T} \int_0^T p^2(t)\,dt}$$

Air resists compression according to its **characteristic acoustic impedance** $Z_0 = \rho_0 c$ (where $\rho_0 \approx 1.204\text{ kg/m}^3$ is air density, giving $Z_0 \approx 413\text{ Pa}\cdot\text{s/m}$). For an ideal progressive plane wave, the average **acoustic intensity** (power per square meter, $\text{W/m}^2$) is:

$$I = \frac{p_{\mathrm{rms}}^2}{Z_0}$$

### 5.2 The Decibel (dB SPL) Scale
Human hearing spans roughly a $10^{12}$-fold range in acoustic intensity—from the faintest audible whisper to painful jet engines. Rather than working with unwieldy numbers spanning twelve orders of magnitude, acoustics uses the logarithmic **Sound Pressure Level (dB SPL)**:

$$L_p = 20 \log_{10}\left( \frac{p_{\mathrm{rms}}}{p_{\mathrm{ref}}} \right), \qquad p_{\mathrm{ref}} = 20\,\mu\text{Pa} = 2 \times 10^{-5}\text{ Pa}$$

where $p_{\mathrm{ref}} = 20\,\mu\text{Pa}$ is the standard human hearing threshold around $1\text{ kHz}$. Every doubling of $p_{\mathrm{rms}}$ adds $\approx 6.02\text{ dB}$; every $10\times$ increase adds $20\text{ dB}$.

> **Crucial Lab & Digital Audio Distinction**: Once sound is saved inside an uncalibrated `.wav` file, we do **not** know the microphone's gain or physical Pascal calibration—so we measure **relative digital amplitude** or **dBFS** (decibels relative to full scale, $20\log_{10}(\mathrm{RMS}_{\text{digital}})$), *not* calibrated dB SPL!

### 5.3 Physical Properties vs. Perceptual Experiences
Physical wave measurements and human auditory perception are closely related—but **they are not one-to-one**:

| Physical Property | Related Perceptual Property | Why It Is Not One-to-One |
| :--- | :--- | :--- |
| **Frequency** ($f$) | **Pitch** | Perceived pitch scales non-linearly with frequency and can even exist when $F_0$ is absent ("missing fundamental"). |
| **Acoustic pressure & intensity** ($p_{\text{rms}}, I$) | **Loudness** | Human ears are far more sensitive to $1\text{–}4\text{ kHz}$ than to very low ($50\text{ Hz}$) or very high frequencies. |
| **Harmonic & spectral structure** | **Timbre** | Why a flute and a human voice playing the exact same pitch at the same loudness sound completely different. |
| **Temporal structure** | **Rhythm & duration** | Perceived speed depends on pauses, syllable stress, and articulation rate, not just raw seconds. |

---

## Our Kashmiri ASR Research Connection `[OBSERVED]`

Across our Kashmiri speech corpus (`kashmiri_dataset/processed/audio/`), the physical propagation effects from Part 4 show up directly across recording domains:

| Dataset / Recording Condition | Physical / Acoustic Phenomenon to Observe |
| :--- | :--- |
| **Clean read speech** (`indicvoices_kashmiri/`, `quran_kashmiri/`) | Close-microphone capture, low background noise, clear amplitude envelopes |
| **Bolbosh recordings** (`bolbosh/`) | Archival broadcast recording-channel variability |
| **WAAZ spontaneous speech** | Environmental reverberation, audience/room acoustics, wide speaking-style & loudness variation |
| **Community recordings** | Heterogeneous consumer devices, room noise, and speaker-to-speaker level shifts |
| **Distant microphone recordings** | Inverse-distance attenuation and stronger reflected room energy relative to direct speech |

*(Epistemic note: These are direct acoustic observations of our dataset domains—we do not claim a separate historical physical-acoustics laboratory study was conducted prior to this course.)*

---

## Closing Question (Bridge to Lecture 05)

We now understand how acoustic pressure waves exist, combine, and travel through air to a listener or microphone. **But how does the human body generate such complex, rapidly changing waves—and control them to produce distinct vowels and consonants?**

That question launches **Lecture 05: Biology of Speech Production and Source-Filter Theory**.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 04 (Physics of Sound and Acoustic Waves)

## Pedagogical Approach
Start from tangible physics—vibrations, dominoes, tuning forks, clapping in a room—before writing sinusoidal equations. Keep the 3D wave equation strictly optional. Emphasize **Part 3 (Superposition)** as the intuitive bridge to Fourier analysis in Module 03, and **Part 4 (Environment)** as the physical origin of noise and reverberation in real-world ASR.

**Duration**: 75 Minutes (+ Practical Lab 04)

---

## Delivery Timetable

- **00:00 - 00:15 | Part 1: Physical Sound & Pressure Fluctuations**
  - Clap hands / demonstrate vibration. Stress: *energy travels, air molecules oscillate locally*.
  - Write $P(t) = P_{\text{ambient}} + p(t)$ and emphasize how tiny $p(t)$ is in speech ($\sim 0.05\text{ Pa}$ vs $101,325\text{ Pa}$).
- **00:15 - 00:30 | Part 2: Wave Kinematics ($A, T, f, \lambda, \phi, c$)**
  - Derive $f = 1/T$ and $c = f\lambda$ with a quick calculation (e.g., $\lambda$ for $100\text{ Hz}$ vs $3,430\text{ Hz}$).
  - Introduce $p(x,t) = A\sin(2\pi f t - kx + \phi)$, clearly separating spatial variation ($x$) from temporal variation ($t$).
- **00:30 - 00:45 | Part 3: Superposition & Complex Waves (No Fourier Yet!)**
  - Play/plot: 1 pure sine $\to$ 2 sines (constructive vs. destructive phase) $\to$ 5 harmonics $\to$ noise $\to$ transient click.
  - Show visually how summing harmonics builds complex speech-like waveforms.
- **00:45 - 01:00 | Part 4: Propagation & Recording Environments**
  - Walk through reflection, absorption, interference, diffraction, resonance, attenuation, noise.
  - Draw `Original Speech -> Environment -> Received Speech`. Connect directly to clean vs. WAAZ vs. Bolbosh recordings.
- **01:00 - 01:15 | Part 5: Intensity, Decibels & Physical vs. Perceptual**
  - Derive $L_p = 20\log_{10}(p_{\text{rms}} / p_{\text{ref}})$ and contrast calibrated dB SPL vs. digital dBFS in `.wav` files.
  - Present the 4-row Physical vs. Perceptual table and pose the **Closing Question** for Lecture 05.
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Mathematical Foundations: Lecture 04

---

## 1. Wave Kinematics and Traveling Sinusoids `[THEORY]`

For a periodic acoustic wave with frequency $f$ ($\text{Hz}$), period $T$ ($\text{s}$), propagation speed $c$ ($\text{m/s}$), and wavelength $\lambda$ ($\text{m}$):

$$f = \frac{1}{T}, \qquad \lambda = c T = \frac{c}{f}$$

Defining angular frequency $\omega = 2\pi f$ ($\text{rad/s}$) and angular wavenumber $k = \frac{2\pi}{\lambda}$ ($\text{rad/m}$), a 1D progressive sinusoidal pressure wave traveling in $+x$ is:

$$p(x, t) = A \sin(\omega t - k x + \phi) = A \sin(2\pi f t - k x + \phi)$$

---

## 2. Linear Superposition and Harmonic Summation `[THEORY]`

Because acoustic pressure perturbations are small ($|p| \ll P_{\text{ambient}}$), air behaves linearly. If two waves $p_1(t) = A\sin(2\pi f t)$ and $p_2(t) = A\sin(2\pi f t + \Delta\phi)$ overlap:
- If $\Delta\phi = 0$: $p_1(t) + p_2(t) = 2A\sin(2\pi f t)$ (**constructive interference**).
- If $\Delta\phi = \pi$: $p_1(t) + p_2(t) = A\sin(2\pi f t) - A\sin(2\pi f t) = 0$ (**destructive interference**).

A periodic complex sound with fundamental frequency $f_0$ is constructed from $K$ harmonics:

$$x(t) = \sum_{k=1}^{K} A_k \sin(2\pi k f_0 t + \phi_k)$$

---

## 3. RMS Pressure, Intensity, dB SPL, and Digital dBFS `[THEORY]`

Root-mean-square acoustic pressure over time interval $[0, T]$:

$$p_{\mathrm{rms}} = \sqrt{\frac{1}{T} \int_0^T p^2(t)\,dt}$$

For a pure sinusoid $p(t) = A\sin(2\pi f t)$, $p_{\mathrm{rms}} = \frac{A}{\sqrt{2}}$.

With characteristic acoustic impedance $Z_0 = \rho_0 c$, plane-wave acoustic intensity is $I = \frac{p_{\mathrm{rms}}^2}{Z_0}$, and Sound Pressure Level (SPL) relative to $p_{\mathrm{ref}} = 20\,\mu\text{Pa}$ is:

$$L_p = 20 \log_{10}\left( \frac{p_{\mathrm{rms}}}{p_{\mathrm{ref}}} \right) \quad [\text{dB SPL}]$$

### Relative Digital Level (dBFS) for Uncalibrated Audio `[DEDUCTION]`
For a discrete normalized signal $x[n] \in [-1.0, +1.0]$ without physical Pascal calibration:

$$L_{\mathrm{dBFS}} = 20 \log_{10}\left( \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x[n]^2} \right) \quad [\text{dBFS}]$$

---

## 4. Optional Mathematical Extension: The 3D Acoustic Wave Equation `[THEORY]`

$$\nabla^2 p - \frac{1}{c^2} \frac{\partial^2 p}{\partial t^2} = 0$$

*(Provided as a reference extension; full fluid-dynamics derivation is not required for this course.)*
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Generating Waves and Measuring Relative Digital Levels

This walkthrough demonstrates how to synthesize acoustic waves, simulate simple reflections and noise via superposition, and measure relative digital levels (`dBFS`) on real Kashmiri recordings.

---

## 1. Superposition, Phase Interference, and Harmonics

```python
import numpy as np

sr = 16000  # Playback/array rate in Hz (digital sampling theory comes in Module 03)
t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)

# 1. Pure tone at 200 Hz
tone_200 = 0.4 * np.sin(2 * np.pi * 200 * t)

# 2. Destructive interference (180 degrees = pi radians out of phase)
tone_200_inverted = 0.4 * np.sin(2 * np.pi * 200 * t + np.pi)
canceled = tone_200 + tone_200_inverted  # Max abs ~ 0.0

# 3. Harmonic complex sound (f0 = 150 Hz + 2nd, 3rd, 4th harmonics)
f0 = 150.0
complex_wave = sum(
    (0.5 / k) * np.sin(2 * np.pi * k * f0 * t)
    for k in range(1, 5)
)
```

---

## 2. Simulating Reflection (Echo) and Measuring Relative dBFS

```python
import soundfile as sf

audio, sr = sf.read("kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav")
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Simple single-reflection room simulation (delay = 40 ms, attenuation = 0.45)
delay_samples = int(0.040 * sr)
reflected = np.zeros_like(audio)
reflected[delay_samples:] = 0.45 * audio[:-delay_samples]
received_speech = audio + reflected

# Relative digital RMS and dBFS (never claim calibrated dB SPL without mic calibration!)
rms_orig = np.sqrt(np.mean(audio ** 2))
dbfs_orig = 20.0 * np.log10(max(rms_orig, 1e-12))
print(f"Original digital RMS: {rms_orig:.4f} ({dbfs_orig:.2f} dBFS)")
```
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab 04: Exploring the Physics of Sound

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
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 04

## Problem 1: Wave Kinematics
Assume the speed of sound in air is $c = 343\text{ m/s}$.
1. Compute the period $T$ and wavelength $\lambda$ of a $171.5\text{ Hz}$ vocal fold vibration.
2. Compute the wavelength $\lambda$ of a $3,430\text{ Hz}$ high-frequency speech resonance.
3. Explain physically why sound waves of $171.5\text{ Hz}$ diffract (bend) around a $0.5\text{ m}$ pillar much more easily than $3,430\text{ Hz}$ waves.

## Problem 2: Superposition and Phase
Two sinusoidal pressure waves of equal amplitude $A = 0.04\text{ Pa}$ and frequency $f = 250\text{ Hz}$ arrive at a microphone.
1. What is the resulting peak pressure amplitude if they arrive completely in phase ($\Delta\phi = 0$)?
2. What happens if they arrive with $\Delta\phi = \pi$ radians?

## Problem 3: Acoustic Pressure, Intensity, and dB SPL
A calibrated acoustic sensor measures a speech RMS pressure of $p_{\mathrm{rms}} = 0.02\text{ Pa}$ at a distance of $1\text{ m}$.
1. Using $p_{\mathrm{ref}} = 20\,\mu\text{Pa} = 2 \times 10^{-5}\text{ Pa}$, calculate the Sound Pressure Level $L_p$ in dB SPL.
2. If the speaker moves twice as far away in free space and $p_{\mathrm{rms}}$ drops by half to $0.01\text{ Pa}$, by how many decibels does $L_p$ drop?
3. Why must we report **dBFS** (not dB SPL) when analyzing an ordinary `.wav` file from a speech corpus?

## Problem 4: Physical vs. Perceptual
Give one concrete example illustrating why **frequency** and **pitch**, or **acoustic pressure** and **loudness**, are not strictly one-to-one.
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions: Lecture 04

## Solution to Problem 1
1. $T = \frac{1}{171.5} \approx \mathbf{0.00583\text{ s}\ (5.83\text{ ms})}$; $\lambda = \frac{343}{171.5} = \mathbf{2.00\text{ m}}$.
2. $\lambda = \frac{343}{3430} = \mathbf{0.10\text{ m}\ (10\text{ cm})}$.
3. Diffraction is strongest when the wavelength $\lambda$ is comparable to or larger than the obstacle ($2.0\text{ m} > 0.5\text{ m}$), whereas short $10\text{ cm}$ waves are mostly blocked or reflected by a $0.5\text{ m}$ pillar.

## Solution to Problem 2
1. Constructive interference: $A_{\text{net}} = 0.04 + 0.04 = \mathbf{0.08\text{ Pa}}$.
2. Destructive interference: $p_1(t) + p_2(t) = \mathbf{0\text{ Pa}}$ (complete cancellation).

## Solution to Problem 3
1. $L_p = 20\log_{10}\left(\frac{0.02}{2 \times 10^{-5}}\right) = 20\log_{10}(1000) = 20 \times 3 = \mathbf{60.0\text{ dB SPL}}$.
2. Halving pressure changes level by $20\log_{10}(0.5) \approx \mathbf{-6.02\text{ dB}}$ (dropping from $60.0$ to $\approx 53.98\text{ dB SPL}$).
3. Digital `.wav` values depend on unknown microphone sensitivity, amplifier gain, and normalization—without physical calibration to Pascals, only relative digital levels (`dBFS`) are known.

## Solution to Problem 4
Example: A complex tone containing harmonics at $200, 300, 400\text{ Hz}$ (with $100\text{ Hz}$ physically removed) is still perceived by human listeners as having a $100\text{ Hz}$ pitch ("missing fundamental"). Similarly, a $100\text{ Hz}$ tone and a $2000\text{ Hz}$ tone at the exact same physical dB SPL sound very different in loudness because the ear is far more sensitive near $2\text{ kHz}$.
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Concept Check Quiz: Lecture 04

## Question 1: Sound Propagation
When a speaker speaks across a quiet room to a listener, what physically travels across the room?
- [ ] A) Air molecules travel directly from the speaker's lungs to the listener's ear.
- [ ] B) A longitudinal pressure disturbance (energy and momentum) propagates through local molecular oscillations.
- [ ] C) Transverse electromagnetic waves travel through vacuum.
- [ ] D) Digital integers travel at $16,000\text{ Hz}$.

## Question 2: Traveling Wave Kinematics
A sound wave in air ($c = 343\text{ m/s}$) has frequency $f = 686\text{ Hz}$. What is its wavelength $\lambda$?
- [ ] A) $0.25\text{ m}$
- [ ] B) $0.50\text{ m}$
- [ ] C) $2.00\text{ m}$
- [ ] D) $343\text{ m}$

## Question 3: Room Acoustics
Which physical phenomenon occurs when direct speech combines with a slightly delayed wall reflection, canceling some frequencies and boosting others?
- [ ] A) Interference (comb filtering)
- [ ] B) Thermal conduction
- [ ] C) Quantization
- [ ] D) Palatalization

## Question 4: Decibels and Calibration
Why should you report **dBFS** rather than **dB SPL** when measuring the RMS energy of an uncalibrated `.wav` file from a dataset?
- [ ] A) Because dBFS is only defined for stereo files.
- [ ] B) Because dB SPL requires physical calibration to Pascals ($20\,\mu\text{Pa}$), whereas uncalibrated digital files reflect unknown mic/gain scaling.
- [ ] C) Because dB SPL cannot be negative.
- [ ] D) Because logarithms do not apply to digital arrays.

## Question 5: Physical vs. Perceptual
Which pairing correctly matches a **physical** property with its primary related **perceptual** experience?
- [ ] A) Frequency $\leftrightarrow$ Loudness
- [ ] B) Harmonic/spectral structure $\leftrightarrow$ Timbre
- [ ] C) Acoustic pressure $\leftrightarrow$ Pitch
- [ ] D) Phase $\leftrightarrow$ Word Error Rate

## Answer Key
1. **B** | 2. **B** ($343 / 686 = 0.50\text{ m}$) | 3. **A** | 4. **B** | 5. **B**
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Connections: Lecture 04

## Connecting Physical Acoustics to Kashmiri Corpus Domains `[OBSERVED]`

Our Kashmiri speech datasets span heterogeneous physical recording environments:
- **Clean Read Speech** (`indicvoices_kashmiri/`, `quran_kashmiri/`): Controlled near-field capture with minimal room reflection.
- **Bolbosh Broadcast Archive** (`bolbosh/`): Channel filtering and archival recording characteristics.
- **WAAZ Spontaneous Speech**: Larger rooms, reverberation, distance attenuation, and variable speaker loudness.
- **Community Contributions**: Diverse phone/laptop microphones and ambient household/street noise.

**Epistemic Discipline**: Here we establish the **physical motivation** for why real-world recordings differ acoustically before reaching any ASR model. Quantitative augmentation experiments (`R-01`, `R-02`) and room-impulse simulations are studied later in Module 05 and Module 08 once students have signal-processing and modeling tools.
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# References & Further Reading: Lecture 04

1. **Kinsler, L. E., Frey, A. R., Coppens, A. B., & Sanders, J. V.** (2000). *Fundamentals of Acoustics* (4th ed.). Wiley.
   - Standard physical treatment of longitudinal waves, acoustic impedance, intensity, and decibels.
2. **Rossing, T. D., Moore, F. R., & Wheeler, P. A.** (2002). *The Science of Sound* (3rd ed.). Addison-Wesley.
   - Accessible bridge between physical acoustics, superposition, room acoustics, and auditory perception.
3. **Denes, P. B., & Pinson, E. N.** (1993). *The Speech Chain* (2nd ed.). W. H. Freeman.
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
    print(f"Building Module 02, Lecture 04 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        text = content.strip() + "\n"
        file_path.write_text(text, encoding="utf-8")
        lines = len(text.splitlines())
        total_lines += lines
        print(f"  [+] Wrote {filename:28s} ({lines:4d} lines)")
    print(f"\nCompleted Lecture 04! Total lines: {total_lines}")


if __name__ == "__main__":
    main()
