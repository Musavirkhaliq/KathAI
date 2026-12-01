#!/usr/bin/env python3
"""
Enhancement Script for Module 02, Lecture 03:
"Sound Waves, Digital Audio, and Sampling"

Populates all 11 documents in:
teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/
with comprehensive, textbook-grade mathematical, physical, and implementation content.
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
LECTURE_DIR = BASE_DIR / "teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling"

# ---------------------------------------------------------------------------
# 1. README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 03: Sound Waves, Digital Audio, and Sampling

## Executive Overview

Lecture 03 establishes the physical, acoustic, and signal-processing foundation of speech recognition. Before an acoustic model can execute temporal convolutions or compute attention matrices, continuous physical vibrations produced by human vocal folds and articulators must be captured, transduced, sampled, and quantized into digital representations.

This lecture covers:
1. **The Physical Wave Equation**: Longitudinal pressure waves, acoustic impedance, intensity, and Gunnar Fant's Source-Filter model of speech production.
2. **The Mathematics of Sampling**: The Nyquist-Shannon Sampling Theorem, Dirac comb continuous-to-discrete modeling, spectral replication, aliasing distortion, and the ideal Whittaker-Shannon sinc reconstruction kernel.
3. **Quantization and Digital Representation**: Linear Pulse Code Modulation (PCM), uniform quantization step size $\Delta$, statistical modeling of quantization noise, the mathematical proof that $\text{SQNR} \approx 6.02 B + 1.76 \text{ dB}$, dynamic range limits, digital clipping, DC offset, and sample representations (`int16` vs. `float32`).

---

## Pedagogical Context & Learning Objectives

By the conclusion of this lecture, students will be able to:
1. **Derive the Wave Equation**: Understand the physical mechanics of longitudinal sound propagation in air, solve the 1D wave equation, and calculate acoustic intensity and Sound Pressure Level (SPL) in decibels relative to the human auditory threshold ($20 \ \mu\text{Pa}$).
2. **Formulate the Source-Filter Model**: Dissect Gunnar Fant's acoustic model $S(f) = E(f) \cdot H(f) \cdot R(f)$, calculating how glottal pulse roll-off ($-12\text{ dB/octave}$), vocal tract resonances (formants $F_1, F_2, F_3$), and lip radiation ($+6\text{ dB/octave}$) combine to produce the radiated acoustic spectrum of Kashmiri vowels.
3. **Prove the Nyquist-Shannon Sampling Theorem**: Mathematically derive the spectrum of an impulse-sampled continuous signal using Dirac comb Fourier series, proving why $f_s \ge 2 f_{\max}$ is strictly required to prevent aliasing.
4. **Derive the Whittaker-Shannon Sinc Reconstruction Formula**: Prove that an ideal brickwall lowpass filter in the frequency domain transforms into a continuous sinc interpolation operator in the time domain.
5. **Derive the 6.02 dB/bit Quantization Rule**: Mathematically model uniform quantization error as a uniformly distributed random variable $e \sim \mathcal{U}(-\Delta/2, \Delta/2)$, prove that quantization noise power is $\sigma_e^2 = \Delta^2 / 12$, and derive the exact Signal-to-Quantization-Noise Ratio formula $\text{SQNR} \approx 6.02 B + 1.76\text{ dB}$.
6. **Implement Audio Normalization Invariants**: Inspect and execute production audio loading, mono downmixing, DC offset filtration, and peak normalization routines in [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py).

---

## Document Navigation

| File | Pedagogical Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/lecture_notes.md) | Exhaustive 400+ line textbook chapter covering acoustic wave physics, source-filter theory, Nyquist-Shannon sampling, sinc reconstruction, and PCM quantization. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/instructor_script.md) | Step-by-step 90-minute lecture delivery guide with minute-by-minute speaking cues, 3-panel blackboard diagrams, and live terminal demonstration instructions. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/mathematical_foundations.md) | Rigorous proofs: continuous-to-discrete sampling spectrum, Whittaker-Shannon sinc reconstruction, uniform quantization noise variance, and the 6.02 dB/bit theorem. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/code_walkthrough.md) | Line-by-line inspection of audio loading, float32 precision casting, mono downmixing, and peak normalization in [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py). |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/practical_lab.md) | Executable Python experiments: simulating ADC sampling, visualizing aliasing folds, measuring empirical SQNR across bit depths, and filtering DC offsets. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/exercises.md) | 4 multi-part analytical problems on Nyquist limits, aliasing foldover frequencies, PCM bit-depth selection, and vocal tract formant resonances. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/solutions.md) | Complete step-by-step mathematical proofs, numerical answers, and reference Python verification scripts. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/quiz.md) | 5 challenging diagnostic MCQs with thorough explanations for correct options and detailed distractor autopsies. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/research_connections.md) | Direct links to repository artifacts: audio processor modules, Stage 01 Kaldi acoustic requirements, and raw audio bit-depth audits. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/references.md) | Annotated academic bibliography including seminal works by Shannon, Nyquist, Fant, Stevens, and Oppenheim. |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 03: Sound Waves, Digital Audio, and Sampling

---

## 1. The Physical Acoustics of Speech Propagation

Sound is a mechanical disturbance propagating through an elastic gaseous medium (such as air) as a **longitudinal pressure wave**. In longitudinal waves, particle displacement is parallel to the direction of wave propagation: air molecules oscillate back and forth around their equilibrium positions, creating alternating regions of compression (condensation) and rarefaction.

```
       Rarefaction        Compression       Rarefaction        Compression
  ...  |   |   |   |  ||||||||||||||||  |   |   |   |  ||||||||||||||||  ...
  ─────────────────────────────────────────────────────────────────────────►
                          Propagation Direction (x)
```

### 1.1 The Acoustic Wave Equation
Let $P_0$ denote ambient atmospheric pressure ($P_0 \approx 101.325 \text{ kPa}$ at sea level). When a human vocalizes, acoustic disturbance generates a localized sound pressure variation $p(\mathbf{x}, t)$:

$$P_{\text{total}}(\mathbf{x}, t) = P_0 + p(\mathbf{x}, t)$$

Under the assumptions of an ideal, inviscid, and isotropic gas undergoing small, adiabatic perturbations (where $|p| \ll P_0$), the physical propagation of sound pressure is governed by the three-dimensional **acoustic wave equation**:

$$\nabla^2 p - \frac{1}{c^2} \frac{\partial^2 p}{\partial t^2} = 0$$

where $\nabla^2 = \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2} + \frac{\partial^2}{\partial z^2}$ is the Laplace operator, and $c$ is the speed of sound in air:

$$c = \sqrt{\frac{\gamma R T_{\text{abs}}}{M_{\text{air}}}} \approx 343 \text{ m/s at } 20^\circ\text{C}$$

Here $\gamma = 1.4$ is the adiabatic index (ratio of specific heats), $R = 8.314 \text{ J/(mol}\cdot\text{K)}$ is the universal gas constant, $T_{\text{abs}} = 293.15 \text{ K}$, and $M_{\text{air}} \approx 0.02897 \text{ kg/mol}$ is the molar mass of dry air.

### 1.2 Acoustic Impedance, Intensity, and Decibels
The acoustic characteristic impedance $Z_0$ of air defines the ratio of sound pressure $p$ to particle velocity $u$ for a plane wave:

$$Z_0 = \frac{p}{u} = \rho_0 c \approx 1.204 \text{ kg/m}^3 \times 343 \text{ m/s} \approx 413 \text{ Pa}\cdot\text{s/m (or Acoustic Ohms)}$$

The instantaneous acoustic intensity vector $\mathbf{I}(t)$ represents the power transmitted per unit area:

$$\mathbf{I}(t) = p(t) \mathbf{u}(t)$$

For a plane wave, the time-averaged intensity $I$ is:

$$I = \langle p(t) u(t) \rangle = \frac{p_{\text{rms}}^2}{\rho_0 c}$$

Because human auditory perception spans an enormous range of intensities (from the threshold of hearing at $I_0 = 10^{-12} \text{ W/m}^2$ to the threshold of pain at $I = 1 \text{ W/m}^2$, a dynamic range of $10^{12}:1$), acoustic amplitude is quantified logarithmically as **Sound Pressure Level (SPL)**:

$$L_p = 10 \log_{10}\left( \frac{I}{I_0} \right) = 20 \log_{10}\left( \frac{p_{\text{rms}}}{p_0} \right) \quad [\text{dB SPL}]$$

where $p_0 = 20 \ \mu\text{Pa} = 2 \times 10^{-5} \text{ N/m}^2$ is the international reference sound pressure corresponding to the auditory threshold at 1,000 Hz. Standard conversational speech fluctuates between **$60 \text{ dB}$ and $70 \text{ dB SPL}$** ($p_{\text{rms}} \approx 0.02 - 0.063 \text{ Pa}$).

---

## 2. The Source-Filter Theory of Speech Production

To recognize human speech, an automatic system must understand how acoustic pressure waveforms are shaped by human anatomy. In 1960, Swedish phonetician and engineer Gunnar Fant established the **Source-Filter Theory**, decomposing speech production into three decoupled linear acoustic stages:

$$S(f) = E(f) \cdot H(f) \cdot R(f)$$

```
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│  GLOTTAL SOURCE E(f)   │      │ VOCAL TRACT FILTER H(f)│      │   LIP RADIATION R(f)   │
│ - Quasi-periodic train │ ───► │ - Acoustic tube cavity │ ───► │ - High-pass baffle     │ ───► S(f)
│ - Slope: -12 dB/octave │      │ - Resonances (Formants)│      │ - Boost: +6 dB/octave  │
└────────────────────────┘      └────────────────────────┘      └────────────────────────┘
```

### 2.1 The Glottal Excitation Source $E(f)$
Air expelled from the lungs passes through the subglottal trachea. For voiced speech sounds (such as vowels, liquids, and nasals), the vocal cords (vocal folds) undergo cyclic aerodynamic oscillation due to the Bernoulli effect.
- The fundamental frequency of this vocal fold vibration is denoted as **$F_0$** (typically $80 - 160 \text{ Hz}$ for adult males, $150 - 250 \text{ Hz}$ for adult females, and $200 - 400 \text{ Hz}$ for children).
- In the time domain, the glottal volume velocity $u_g(t)$ is modeled as a smooth asymmetric pulse.
- In the frequency domain, the glottal excitation consists of an infinite harmonic series at integer multiples of $F_0$ ($k F_0$), rolling off at a rate of approximately **$-12 \text{ dB per octave}$** (a factor of $1/f^2$ energy decay).

### 2.2 The Vocal Tract Resonator $H(f)$ and Formants
The vocal tract—comprising the pharyngeal cavity, oral cavity, and nasal cavity—acts as an acoustic tube resonator with non-uniform, dynamically variable cross-sectional area $A(x)$.
- Modeling the vocal tract as an open-ended acoustic tube of length $L \approx 17.5 \text{ cm}$ (for an average adult male) with closed glottis ($x=0$) and open lips ($x=L$), the boundary conditions establish standing wave resonance frequencies:

$$F_n = \frac{(2n - 1) c}{4 L} \quad \text{for } n = 1, 2, 3, \dots$$

For $L = 17.5 \text{ cm}$ and $c = 343 \text{ m/s}$:
- $F_1 = \frac{1 \times 34300}{4 \times 17.5} = \frac{34300}{70} = 490 \text{ Hz} \approx 500 \text{ Hz}$
- $F_2 = \frac{3 \times 34300}{70} = 1470 \text{ Hz} \approx 1500 \text{ Hz}$
- $F_3 = \frac{5 \times 34300}{70} = 2450 \text{ Hz} \approx 2500 \text{ Hz}$

These acoustic cavity resonances are known as **formants**. The tongue, jaw, and lips manipulate the tube geometry, modulating $F_1$ and $F_2$:
- **$F_1$ (First Formant)**: Inversely related to vowel height (tongue elevation). Low vowels (open jaw, e.g. /a/) have high $F_1$ ($700 - 900 \text{ Hz}$); high vowels (closed jaw, e.g. /i/, /u/) have low $F_1$ ($250 - 350 \text{ Hz}$).
- **$F_2$ (Second Formant)**: Directly related to vowel frontness/backness. Front vowels (tongue pushed forward, e.g. /i/, /e/) have high $F_2$ ($1800 - 2400 \text{ Hz}$); back vowels (tongue retracted, e.g. /u/, /o/) have low $F_2$ ($700 - 1100 \text{ Hz}$).

### 2.3 Kashmiri Central Vowel Formant Acoustics
Kashmiri (*Koshur*) possesses unique phonemic high-central unrounded vowels: /ɨ/, /ɨː/ and mid-central vowels: /ə/, /əː/.
- In standard languages like English or Spanish, vowels occupy peripheral positions on the vowel quadrilateral (front or back).
- In Kashmiri, the central vowel /əː/ exhibits an intermediate second formant:
  $$F_1 \approx 450 - 550 \text{ Hz}, \quad F_2 \approx 1400 - 1600 \text{ Hz}$$
- The high-central vowel /ɨ/ exhibits:
  $$F_1 \approx 300 - 400 \text{ Hz}, \quad F_2 \approx 1500 - 1700 \text{ Hz}$$
When acoustic models fail to capture accurate high-frequency resolution around $1500 \text{ Hz}$, central vowels are systematically misrecognized as back rounded vowels (/u/, /o/).

### 2.4 Lip Radiation $R(f)$
As acoustic sound waves emerge from the oral cavity into open spherical free space, the opening acts as an acoustic pressure baffle. This radiation characteristic is modeled as a differentiation operator in time:

$$R(f) \propto j \omega = j 2\pi f$$

In the frequency domain, this introduces a high-pass spectral tilt with a slope of **$+6 \text{ dB per octave}$**.

### 2.5 Net Radiated Speech Spectrum
Combining all three linear components:
- Glottal Source $E(f)$: $-12 \text{ dB/octave}$
- Vocal Tract Filter $H(f)$: Resonant formant peaks with zero overall tilt
- Lip Radiation $R(f)$: $+6 \text{ dB/octave}$
- **Net Radiated Sound Pressure $S(f)$**:
  $$\text{Net Spectral Tilt} = -12 \text{ dB/octave} + 6 \text{ dB/octave} = -6 \text{ dB/octave}$$

Human speech naturally attenuates by $6 \text{ dB}$ for every doubling of frequency. This explains why speech recognition systems often apply **pre-emphasis filters** ($y[n] = x[n] - \alpha x[n-1]$ with $\alpha \approx 0.97$) to flatten the spectral tilt before computing filterbanks.

---

## 3. The Mathematics of Continuous-to-Discrete Sampling

An acoustic microphone converts continuous air pressure oscillations $p(t)$ into an analog voltage $v(t)$. To process this signal computationally, the continuous-time signal $x(t) \in \mathbb{R}$ must be converted into a discrete-time sequence of numbers $x[n] \in \mathbb{R}$ ($n \in \mathbb{Z}$).

### 3.1 Mathematical Formulation of Impulse Sampling
Sampling can be mathematically formulated as the multiplication of continuous signal $x(t)$ with a periodic train of Dirac delta impulses, known as the **Dirac Comb** (or Shah function) $p(t)$:

$$x_s(t) = x(t) \cdot p(t) = x(t) \cdot \sum_{n=-\infty}^\infty \delta(t - n T_s)$$

where $T_s$ is the **sampling interval** (seconds), and $f_s = \frac{1}{T_s}$ is the **sampling frequency** (Hz).

Using the sifting property of the Dirac delta distribution ($x(t) \delta(t - t_0) = x(t_0) \delta(t - t_0)$):

$$x_s(t) = \sum_{n=-\infty}^\infty x(n T_s) \delta(t - n T_s)$$

### 3.2 The Spectrum of the Sampled Signal
To understand how sampling alters the frequency content, we take the continuous-time Fourier transform $\mathcal{F}\{x_s(t)\}$:

The Dirac comb $p(t) = \sum_{n=-\infty}^\infty \delta(t - n T_s)$ is periodic with period $T_s$. Expressing it as a complex Fourier series:

$$p(t) = \sum_{k=-\infty}^\infty c_k e^{j 2\pi k f_s t} \quad \text{where } c_k = \frac{1}{T_s} \int_{-T_s/2}^{T_s/2} \delta(t) e^{-j 2\pi k f_s t} dt = \frac{1}{T_s}$$

Therefore:

$$p(t) = \frac{1}{T_s} \sum_{k=-\infty}^\infty e^{j 2\pi k f_s t}$$

Multiplying by $x(t)$ in the time domain corresponds to convolution in the frequency domain:

$$X_s(f) = \mathcal{F}\left\{ x(t) \cdot \frac{1}{T_s} \sum_{k=-\infty}^\infty e^{j 2\pi k f_s t} \right\} = \frac{1}{T_s} \sum_{k=-\infty}^\infty \mathcal{F}\left\{ x(t) e^{j 2\pi k f_s t} \right\}$$

Applying the frequency shifting property $\mathcal{F}\{x(t) e^{j 2\pi f_0 t}\} = X(f - f_0)$:

$$X_s(f) = \frac{1}{T_s} \sum_{k=-\infty}^\infty X(f - k f_s) = f_s \sum_{k=-\infty}^\infty X(f - k f_s)$$

```
Continuous Spectrum X(f):
                  ┌─────┐
               ───┴─────┴───
               -f_max   +f_max

Sampled Spectrum X_s(f) when f_s >= 2 f_max (No Aliasing):
         ┌─────┐             ┌─────┐             ┌─────┐
      ───┴─────┴─────────────┴─────┴─────────────┴─────┴───
       -f_s      -f_max  0  +f_max     +f_s
                 ◄────── f_s ──────►

Sampled Spectrum X_s(f) when f_s < 2 f_max (Catastrophic Aliasing):
             ┌───────X───────┐             ┌───────X───────┐
          ───┴───────X───────┴─────────────┴───────X───────┴───
                ALIASED REGION (High frequencies fold into low)
```

### 3.3 The Nyquist-Shannon Sampling Theorem
Let $x(t)$ be a continuous-time signal strictly band-limited to frequency $B$ (that is, $X(f) = 0$ for all $|f| > B$).
The signal $x(t)$ can be **uniquely and losslessly reconstructed** from its discrete samples $x[n] = x(n T_s)$ if and only if the sampling frequency $f_s$ satisfies:

$$f_s \ge 2 B$$

The minimum required sampling rate $f_{\text{Nyquist}} = 2 B$ is the **Nyquist rate**. The frequency $f_N = f_s / 2$ is the **Nyquist folding frequency**.

### 3.4 Whittaker-Shannon Sinc Reconstruction
When $f_s \ge 2 B$, the replicated spectral copies $X(f - k f_s)$ for $k \neq 0$ do not overlap with the baseband spectrum $X(f)$. To reconstruct $x(t)$ continuously, $X_s(f)$ is passed through an ideal brickwall lowpass filter with frequency response:

$$H_{\text{ideal}}(f) = \begin{cases} T_s & \text{if } |f| \le \frac{f_s}{2} \\ 0 & \text{otherwise} \end{cases}$$

The reconstructed continuous spectrum is:
$$X_{\text{rec}}(f) = H_{\text{ideal}}(f) X_s(f) = X(f)$$

In the time domain, the impulse response $h_{\text{ideal}}(t)$ of this rectangular frequency filter is:

$$h_{\text{ideal}}(t) = \int_{-f_s/2}^{f_s/2} T_s e^{j 2\pi f t} df = T_s \left[ \frac{e^{j \pi f_s t} - e^{-j \pi f_s t}}{j 2\pi t} \right] = \frac{\sin(\pi f_s t)}{\pi f_s t} = \text{sinc}\left( \frac{t}{T_s} \right)$$

Convolving the discrete impulse sequence $x_s(t)$ with $h_{\text{ideal}}(t)$ yields the **Whittaker-Shannon interpolation formula**:

$$x(t) = x_s(t) * h_{\text{ideal}}(t) = \left( \sum_{n=-\infty}^\infty x[n] \delta(t - n T_s) \right) * \text{sinc}\left( \frac{t}{T_s} \right)$$

$$x(t) = \sum_{n=-\infty}^\infty x[n] \text{sinc}\left( \frac{t - n T_s}{T_s} \right)$$

Every continuous point $x(t)$ is computed as an infinite weighted sum of shifted sinc functions centered at each sample $n T_s$.

---

## 4. Pulse Code Modulation (PCM) and Quantization

Sampling discretizes **time** ($t \in \mathbb{R} \to n \in \mathbb{Z}$), but the sample amplitudes $x[n]$ remain continuous-valued real numbers ($x[n] \in \mathbb{R}$). To store and manipulate these values in digital memory, they must undergo **amplitude quantization** into a finite set of discrete digital levels.

### 4.1 Uniform Linear Quantization
Let $x[n]$ be bounded within the symmetric dynamic voltage range $[-V_{\max}, +V_{\max}]$. In a uniform $B$-bit quantizer:
- The total dynamic range $2 V_{\max}$ is partitioned into $M = 2^B$ discrete quantization bins.
- The **quantization step size** (resolution) $\Delta$ is:

$$\Delta = \frac{2 V_{\max}}{2^B}$$

Each continuous sample $x[n]$ is mapped to the nearest quantization level $\hat{x}[n] = Q(x[n])$:

$$Q(x) = \text{round}\left( \frac{x}{\Delta} \right) \cdot \Delta$$

```
   Quantizer Output Q(x)
           ▲
    +3Δ/2 ─┤           ┌───── Level +2
           │           │
     +Δ/2 ─┤     ┌─────┘ Level +1
           │     │
    ───────┼─────┴──────────► Continuous Input x
    -Δ/2   │     ┌───── Level -1
           │     │
   -3Δ/2 ─┤─────┘ Level -2
           ▼
```

### 4.2 Statistical Modeling of Quantization Error
The quantization error $e[n]$ is defined as the difference between the quantized value and the continuous sample:

$$e[n] = Q(x[n]) - x[n]$$

Under Bennett's conditions (assuming the quantization step $\Delta$ is sufficiently small relative to signal variance, and the signal traverses many quantization bins without clipping):
1. $e[n]$ is modeled as a stationary, uniformly distributed random variable over $[-\Delta/2, +\Delta/2]$:
   $$p_e(e) = \begin{cases} \frac{1}{\Delta} & \text{if } -\frac{\Delta}{2} \le e \le +\frac{\Delta}{2} \\ 0 & \text{otherwise} \end{cases}$$
2. The expected value of quantization error is zero (unbiased):
   $$\mathbb{E}[e] = \int_{-\Delta/2}^{\Delta/2} e \cdot \frac{1}{\Delta} de = 0$$
3. The quantization noise power (variance $\sigma_e^2$) is:
   $$\sigma_e^2 = \mathbb{E}[e^2] = \int_{-\Delta/2}^{\Delta/2} e^2 \cdot \frac{1}{\Delta} de = \frac{1}{\Delta} \left[ \frac{e^3}{3} \right]_{-\Delta/2}^{\Delta/2} = \frac{1}{\Delta} \left( \frac{\Delta^3}{24} - \left( -\frac{\Delta^3}{24} \right) \right) = \frac{\Delta^2}{12}$$

$$\sigma_e^2 = \frac{\Delta^2}{12}$$

### 4.3 Derivation of the 6.02 dB/Bit Rule (SQNR)
The **Signal-to-Quantization-Noise Ratio (SQNR)** measures the ratio of signal power $P_{\text{signal}} = \sigma_x^2$ to quantization noise power $\sigma_e^2$:

$$\text{SQNR} = \frac{\sigma_x^2}{\sigma_e^2} = \frac{\sigma_x^2}{\Delta^2 / 12} = \frac{12 \sigma_x^2}{\Delta^2}$$

Substituting the step size $\Delta = \frac{2 V_{\max}}{2^B}$:

$$\text{SQNR} = \frac{12 \sigma_x^2}{\left( \frac{2 V_{\max}}{2^B} \right)^2} = \frac{12 \sigma_x^2}{4 V_{\max}^2 \cdot 2^{-2B}} = 3 \cdot \left( \frac{\sigma_x^2}{V_{\max}^2} \right) \cdot 2^{2B}$$

Converting to decibels ($10 \log_{10}$):

$$\text{SQNR}_{\text{dB}} = 10 \log_{10}(\text{SQNR}) = 10 \log_{10}(3) + 10 \log_{10}\left( 2^{2B} \right) + 10 \log_{10}\left( \frac{\sigma_x^2}{V_{\max}^2} \right)$$

Since $10 \log_{10}(3) \approx 4.77 \text{ dB}$ and $10 \log_{10}(2^{2B}) = 20 B \log_{10}(2) \approx 20 B \times 0.30103 = 6.0206 B$:

$$\text{SQNR}_{\text{dB}} = 6.02 B + 4.77 + 10 \log_{10}\left( \frac{\sigma_x^2}{V_{\max}^2} \right) \quad [\text{dB}]$$

#### Case A: Full-Scale Sinusoidal Signal
For a sinusoidal wave $x(t) = V_{\max} \sin(\omega t)$, the signal power is $\sigma_x^2 = \frac{V_{\max}^2}{2}$. Therefore:
$$10 \log_{10}\left( \frac{\sigma_x^2}{V_{\max}^2} \right) = 10 \log_{10}\left( \frac{1}{2} \right) \approx -3.01 \text{ dB}$$
Substituting this gives the classic textbook equation:

$$\text{SQNR}_{\text{full-scale}} = 6.02 B + 4.77 - 3.01 = 6.02 B + 1.76 \text{ dB}$$

#### Fundamental Rule of Digital Audio:
**Every additional bit of quantization depth adds exactly $6.02 \text{ dB}$ of dynamic range.**

| Bit Depth ($B$) | Number of Quantization Levels ($2^B$) | Step Size $\Delta$ for $V_{\max}=1.0\text{V}$ | Full-Scale SQNR (dB) | Practical Audio Application |
| :---: | :---: | :---: | :---: | :--- |
| **8-bit** | 256 | $7.81 \text{ mV}$ | $49.92 \text{ dB}$ | Legacy telephone / 1980s low-fi speech |
| **16-bit** | 65,536 | $30.52 \ \mu\text{V}$ | **$98.08 \text{ dB}$** | **Standard CD / EduCasheer Speech ASR** |
| **24-bit** | 16,777,216 | $0.119 \ \mu\text{V}$ | $146.24 \text{ dB}$ | Studio master recording / high-end ADC |
| **32-bit float** | $\sim 24$-bit mantissa | Dynamic exponent scaling | $>150 \text{ dB}$ | Deep Learning model tensor representation |

---

## 5. Engineering Invariants for ASR Audio Preprocessing

In [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py), every incoming audio recording is audited against four non-negotiable invariants before feature extraction:

1. **Precision Standardization (`float32`)**:
   - Raw disk files are stored as 16-bit signed integers (`int16`, range $[-32768, +32767]$).
   - PyTorch and torchaudio models require normalized single-precision floating point tensors (`float32`, range $[-1.0, +1.0]$).
   - Division by $32768.0$ maps integer codes to physical normalized voltage.

2. **Channel Downmixing (Mono Averaging)**:
   - Multi-channel stereo recordings exhibit microphone spatial separation.
   - If left and right channels are summed with unequal phase delays, high-frequency fricatives experience **comb-filter destructive cancellation**.
   - Downmixing computes the arithmetic mean across channels: $x_{\text{mono}}[n] = \frac{1}{C} \sum_{c=1}^C x_c[n]$.

3. **DC Offset Removal**:
   - Hardware bias in cheap analog-to-digital converters can introduce a constant direct-current voltage offset: $\mathbb{E}[x[n]] = V_{\text{DC}} \neq 0$.
   - A non-zero DC bias injects artificial energy at $0 \text{ Hz}$, corrupting the first Mel filterbank bin and distorting acoustic energy normalization.
   - Removed via mean subtraction: $x_{\text{clean}}[n] = x[n] - \frac{1}{N} \sum_{k=0}^{N-1} x[k]$.

4. **Dynamic Range Peak Normalization**:
   - Utterances recorded with varying microphone gains or distances must be normalized to prevent numerical underflow or digital clipping:
     $$\hat{x}[n] = \frac{x[n]}{\max_{k} |x[k]|} \times 0.95$$
   - The $0.95$ factor reserves $0.45 \text{ dB}$ of digital headroom to prevent clipping during downstream sinc resampling.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 03 (Sound Waves, Digital Audio, and Sampling)

## Pedagogical Objectives & Class Rhythm

In Lecture 01 and 02, students operated at the system and pipeline level. Today, we bring them down into the physics of sound and the mathematics of the analog-to-digital converter.

Many machine learning engineers treat audio tensors as arbitrary 1D arrays of numbers. Your job today is to demonstrate that **every single float in that tensor has a physical origin governed by fluid dynamics, acoustic wave equations, and Shannon's sampling theory**.

Class Duration: **90 Minutes**.

---

## Master Timetable (90 Minutes)

```
00:00 - 00:15 | Segment 1: The Physics of Sound & The 1D Wave Equation
00:15 - 00:35 | Segment 2: Source-Filter Theory & Kashmiri Formant Acoustics
00:35 - 00:55 | Segment 3: The Nyquist-Shannon Sampling Theorem & Aliasing Proof
00:55 - 01:15 | Segment 4: Uniform PCM Quantization & The 6.02 dB/bit Derivation
01:15 - 01:25 | Segment 5: Audio Invariants in Production (Code Walkthrough)
01:25 - 01:30 | Segment 6: Summary, Lab Assignment, and Q&A
```

---

## Minute-by-Minute Delivery Guide

### 00:00 - 00:15 | Segment 1: The Physics of Sound
- **Instructor Action**: Walk into the hall. Clap your hands together sharply once.
- **Speaking Script**:
  > "Listen to that. What just occurred between my two hands and your eardrums?
  > You didn't receive a Python list or a PyTorch tensor. You received a longitudinal mechanical disturbance traveling through the air at 343 meters per second.
  > Molecules of nitrogen and oxygen bumped into their neighbors, creating localized regions of condensation and rarefaction.
  > Look at the board. Ambient atmospheric pressure is 101 kilopascals. When I speak, the sound pressure deviation $p(t)$ is only a fraction of a pascal—around 0.05 Pascals for normal conversation!
  > Today, we answer: *How do we convert that fragile, continuous physical pressure fluctuation into a digital tensor that an acoustic model can decode?*"
- **Board Note**: Write $\nabla^2 p - \frac{1}{c^2}\frac{\partial^2 p}{\partial t^2} = 0$. Define $p_{\text{rms}}$, reference $p_0 = 20 \ \mu\text{Pa}$, and $L_p = 20 \log_{10}(p_{\text{rms}} / p_0)$.

---

### 00:15 - 00:35 | Segment 2: Source-Filter Theory & Kashmiri Formants
- **Board Layout (Left Panel)**:
  - Glottal Source $E(f)$: $-12\text{ dB/octave}$
  - Vocal Tract Filter $H(f)$: Standing wave tube resonances ($F_1, F_2, F_3$)
  - Lip Radiation $R(f)$: $+6\text{ dB/octave}$
  - Result: $-6\text{ dB/octave}$ net spectral roll-off.
- **Speaking Script**:
  > "Gunnar Fant in 1960 gave us the mathematical cornerstone of speech acoustics: $S(f) = E(f) \cdot H(f) \cdot R(f)$.
  > Your vocal folds buzz at $F_0$, producing harmonics that roll off at $-12\text{ dB}$ per octave.
  > Your vocal tract acts as a 17-centimeter pipe. The resonances of that pipe are called **formants**.
  > Now, why is this critical for our Kashmiri ASR project?
  > Look at $F_1$ and $F_2$. In Kashmiri, we have central vowels like /əː/ and /ɨ/. In English or Urdu, vowels are mostly front or back.
  > For Kashmiri /əː/, $F_2$ sits right in the middle at $1500\text{ Hz}$. If your audio pipeline smears or distorts frequencies around $1500\text{ Hz}$, the model cannot distinguish between 'to be' and 'to do'!
  > And notice the lips: radiating sound acts as a high-pass filter, giving $+6\text{ dB/octave}$. The net speech spectrum rolls off at $-6\text{ dB/octave}$. That is why speech has massive energy at low frequencies and tiny energy at high frequencies!"

---

### 00:35 - 00:55 | Segment 3: The Nyquist-Shannon Sampling Theorem
- **Board Layout (Center Panel)**:
  - Time domain: $x_s(t) = x(t) \sum_{n} \delta(t - n T_s)$
  - Frequency domain: $X_s(f) = \frac{1}{T_s} \sum_{k} X(f - k f_s)$
  - Diagram showing spectral copies spaced by $f_s$.
- **Speaking Script**:
  > "Now, we come to the magic of Claude Shannon and Harry Nyquist.
  > Can an infinite continuous curve be captured losslessly by a finite set of discrete points?
  > The answer is **yes**, provided the signal is band-limited and we sample at $f_s \ge 2 f_{\max}$.
  > Look at the math on the board. When you multiply a continuous wave $x(t)$ by an impulse train, what happens in frequency space?
  > Multiplication in time becomes convolution in frequency! The spectrum of an impulse train is another impulse train.
  > So the spectrum of our sampled audio is the original spectrum $X(f)$ replicated infinitely at every multiple of $f_s$: $+f_s, +2f_s, -f_s, -2f_s$.
  > If $f_s < 2 f_{\max}$, the copies crash into each other! High-frequency energy folds back into low frequencies. That irreversible corruption is called **aliasing**.
  > If you whistle at $10\text{ kHz}$ and sample at $16\text{ kHz}$ without an anti-aliasing filter, that $10\text{ kHz}$ tone will appear as a ghost tone at $16 - 10 = 6\text{ kHz}$!
  > And how do we reconstruct the continuous wave perfectly?
  > By passing the sampled impulses through an ideal brickwall filter. In the time domain, that filter is a **sinc function**: Whittaker-Shannon interpolation!"

---

### 00:55 - 01:15 | Segment 4: Uniform PCM Quantization & The 6.02 dB/Bit Rule
- **Board Layout (Right Panel)**:
  - Step size: $\Delta = \frac{2 V_{\max}}{2^B}$
  - Error distribution: $e \sim \mathcal{U}(-\Delta/2, \Delta/2)$
  - Noise variance: $\sigma_e^2 = \Delta^2 / 12$
  - Derivation of $\text{SQNR} \approx 6.02 B + 1.76\text{ dB}$.
- **Speaking Script**:
  > "Sampling discretizes time. Quantization discretizes amplitude.
  > In 16-bit audio, we have $2^{16} = 65,536$ discrete voltage steps.
  > How much noise does this rounding introduce?
  > Let's do the integral together. The error $e$ is uniformly distributed between $-\Delta/2$ and $+\Delta/2$.
  > The variance is $\int e^2 p(e) de = \Delta^2 / 12$.
  > When we compute the Signal-to-Quantization-Noise Ratio, the $2^{2B}$ term pulls out as $20 B \log_{10}(2)$.
  > And what is $20 \times 0.30103$?
  > Exactly **6.02**!
  > Memorize this number: **Every single bit of quantization depth gives you 6 dB of dynamic range.**
  > 8-bit audio gives you $48\text{ dB}$—you can hear the quantization hiss behind the voice.
  > 16-bit audio gives you $96\text{ dB}$—the noise floor is completely inaudible to human ears.
  > That is why EduCasheer standardizes strictly on 16-bit PCM audio."

---

### 01:15 - 01:30 | Segment 5 & 6: Code Walkthrough & Lab Briefing
- **Terminal Display**: Show [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py).
- Highlight lines 38-41: multi-channel mono downmixing via `np.mean(data, axis=1)`.
- Highlight lines 51-57: peak amplitude scaling to $0.95$ (reserving $0.45\text{ dB}$ headroom).
- **Wrap-up**:
  > "In today's lab, you will generate continuous sinusoids, simulate ADC sampling, observe aliasing folding directly in FFT plots, and verify the $6.02\text{ dB/bit}$ rule empirically in Python.
  > In Lecture 04, we will examine what happens when an audio corpus is sampled at 22.05 kHz instead of 16 kHz—and how that defect nearly derailed our research project.
  > Let's head to the lab!"
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Mathematical Foundations: Acoustic Physics, Sampling, and Quantization

---

## 1. Derivation of the 3D Acoustic Wave Equation

Let $\rho(\mathbf{x}, t)$, $p(\mathbf{x}, t)$, and $\mathbf{u}(\mathbf{x}, t)$ denote the total density, acoustic pressure, and particle velocity of air. Acoustic propagation is derived from three fundamental physical laws:

### 1.1 Conservation of Mass (Continuity Equation)
The net rate of mass entering a control volume equals the rate of mass accumulation:

$$\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{u}) = 0$$

Let $\rho = \rho_0 + \rho'$, where $\rho_0$ is ambient equilibrium density and $\rho'$ is acoustic density perturbation ($|\rho'| \ll \rho_0$). Neglecting second-order terms ($\rho' \mathbf{u} \approx 0$):

$$\frac{\partial \rho'}{\partial t} + \rho_0 (\nabla \cdot \mathbf{u}) = 0 \quad \text{--- (Equation 1)}$$

### 1.2 Conservation of Momentum (Euler's Equation)
Applying Newton's second law to an inviscid fluid element:

$$\rho \left( \frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} \right) = -\nabla P$$

Linearizing for small acoustic perturbations ($P = P_0 + p$, $|\mathbf{u}| \approx 0$):

$$\rho_0 \frac{\partial \mathbf{u}}{\partial t} = -\nabla p \quad \text{--- (Equation 2)}$$

### 1.3 Thermodynamic Equation of State
For adiabatic processes (where heat conduction between compressions and rarefactions is negligible):

$$P = P_0 \left( \frac{\rho}{\rho_0} \right)^\gamma \implies p \approx \left( \frac{\partial P}{\partial \rho} \right)_{\rho_0} \rho' = c^2 \rho' \quad \text{--- (Equation 3)}$$

where $c = \sqrt{\gamma P_0 / \rho_0}$ is the thermodynamic speed of sound.

### 1.4 Combining the Equations
Taking the time derivative of Equation 1:
$$\frac{\partial^2 \rho'}{\partial t^2} + \rho_0 \left( \nabla \cdot \frac{\partial \mathbf{u}}{\partial t} \right) = 0$$

Substituting $\rho' = p / c^2$ from Equation 3 and $\rho_0 \frac{\partial \mathbf{u}}{\partial t} = -\nabla p$ from Equation 2:

$$\frac{1}{c^2} \frac{\partial^2 p}{\partial t^2} + \nabla \cdot (-\nabla p) = 0 \implies \nabla^2 p - \frac{1}{c^2} \frac{\partial^2 p}{\partial t^2} = 0$$

This is the linear, lossless **3D acoustic wave equation**.

---

## 2. Spectrum of an Impulse-Sampled Signal (Nyquist Proof)

Let $x(t) \in L^2(\mathbb{R})$ be a continuous signal with Fourier transform $X(f) = \int_{-\infty}^\infty x(t) e^{-j 2\pi f t} dt$.

### 2.1 The Continuous Sampling Process
Sampled signal $x_s(t) = x(t) \cdot p(t)$, where the periodic Dirac comb is:
$$p(t) = \sum_{n=-\infty}^\infty \delta(t - n T_s)$$

Since $p(t)$ is periodic with period $T_s$, its complex exponential Fourier series representation is:
$$p(t) = \sum_{k=-\infty}^\infty c_k e^{j 2\pi k f_s t} \quad \text{where } c_k = \frac{1}{T_s} \int_{-T_s/2}^{T_s/2} \delta(t) e^{-j 2\pi k f_s t} dt = \frac{1}{T_s}$$

Thus:
$$p(t) = \frac{1}{T_s} \sum_{k=-\infty}^\infty e^{j 2\pi k f_s t}$$

### 2.2 Frequency-Domain Convolution
Taking the Fourier transform of $x_s(t)$:

$$X_s(f) = \mathcal{F}\{x(t) p(t)\} = \int_{-\infty}^\infty \left( x(t) \cdot \frac{1}{T_s} \sum_{k=-\infty}^\infty e^{j 2\pi k f_s t} \right) e^{-j 2\pi f t} dt$$

Exchanging summation and integration:

$$X_s(f) = \frac{1}{T_s} \sum_{k=-\infty}^\infty \int_{-\infty}^\infty x(t) e^{-j 2\pi (f - k f_s) t} dt = \frac{1}{T_s} \sum_{k=-\infty}^\infty X(f - k f_s)$$

### 2.3 Condition for Zero Spectral Aliasing
The continuous spectrum $X(f)$ is replicated at intervals of $f_s$. For the adjacent copies $k=0$ and $k=1$ not to overlap:

$$(0 + f_{\max}) \le (f_s - f_{\max}) \implies f_s \ge 2 f_{\max}$$

If $f_s < 2 f_{\max}$, high frequencies in the range $[f_s - f_{\max}, f_{\max}]$ fold over across the Nyquist boundary $f_s / 2$, corrupting lower frequencies with irreversible aliasing distortion.

---

## 3. Derivation of the Whittaker-Shannon Sinc Interpolation Formula

When $f_s \ge 2 f_{\max}$, the baseband spectrum $X(f)$ can be isolated by multiplying $X_s(f)$ with an ideal rectangular filter:

$$H(f) = T_s \cdot \text{rect}\left( \frac{f}{f_s} \right) = \begin{cases} T_s & \text{if } |f| \le \frac{f_s}{2} \\ 0 & \text{if } |f| > \frac{f_s}{2} \end{cases}$$

The inverse Fourier transform $h(t) = \mathcal{F}^{-1}\{H(f)\}$ is:

$$h(t) = \int_{-f_s/2}^{f_s/2} T_s e^{j 2\pi f t} df = T_s \left[ \frac{e^{j 2\pi f t}}{j 2\pi t} \right]_{-f_s/2}^{f_s/2} = T_s \frac{e^{j \pi f_s t} - e^{-j \pi f_s t}}{j 2\pi t} = \frac{\sin(\pi f_s t)}{\pi f_s t / T_s} = \text{sinc}\left( \frac{t}{T_s} \right)$$

Convolving the discrete impulses with $h(t)$:

$$x(t) = x_s(t) * h(t) = \left( \sum_{n=-\infty}^\infty x[n] \delta(t - n T_s) \right) * \text{sinc}\left( \frac{t}{T_s} \right)$$

Using the distribution convolution property $f(t) * \delta(t - t_0) = f(t - t_0)$:

$$x(t) = \sum_{n=-\infty}^\infty x[n] \text{sinc}\left( \frac{t - n T_s}{T_s} \right)$$

---

## 4. Derivation of the Uniform Quantization Noise Variance $\sigma_e^2 = \Delta^2 / 12$

Let $e \in [-\Delta/2, +\Delta/2]$ be a continuous random variable with uniform probability density function:

$$p_e(e) = \frac{1}{\Delta}$$

The expected noise power is the second moment:

$$\sigma_e^2 = \mathbb{E}[e^2] = \int_{-\infty}^\infty e^2 p_e(e) de = \int_{-\Delta/2}^{\Delta/2} e^2 \cdot \frac{1}{\Delta} de$$

Evaluating the definite integral:

$$\sigma_e^2 = \frac{1}{\Delta} \left[ \frac{e^3}{3} \right]_{-\Delta/2}^{\Delta/2} = \frac{1}{3\Delta} \left( \left(\frac{\Delta}{2}\right)^3 - \left(-\frac{\Delta}{2}\right)^3 \right) = \frac{1}{3\Delta} \left( \frac{\Delta^3}{8} - \left( -\frac{\Delta^3}{8} \right) \right) = \frac{1}{3\Delta} \cdot \frac{2\Delta^3}{8} = \frac{\Delta^2}{12}$$

### Signal-to-Quantization-Noise Ratio:
$$\text{SQNR} = \frac{\sigma_x^2}{\sigma_e^2} = \frac{\sigma_x^2}{\Delta^2 / 12} = \frac{12 \sigma_x^2}{\left( \frac{2 V_{\max}}{2^B} \right)^2} = 3 \cdot \left( \frac{\sigma_x^2}{V_{\max}^2} \right) \cdot 2^{2B}$$

Taking $10 \log_{10}$:

$$\text{SQNR}_{\text{dB}} = 10 \log_{10}(3) + 20 B \log_{10}(2) + 10 \log_{10}\left( \frac{\sigma_x^2}{V_{\max}^2} \right) = 4.77 + 6.02 B + 10 \log_{10}\left( \frac{\sigma_x^2}{V_{\max}^2} \right)$$

For a full-scale sinusoidal signal with $\sigma_x^2 = V_{\max}^2 / 2$:

$$\text{SQNR}_{\text{dB}} = 6.02 B + 4.77 - 3.01 = 6.02 B + 1.76 \text{ dB}$$
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Audio Loading, Preprocessing, and Invariant Verification

---

## 1. Primary Source Module: `src/data_processing/audio_processor.py`

In this code walkthrough, we examine the production audio preprocessing module implemented in [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py). Every speech utterance entering training, evaluation, or real-time inference must pass through this conditioning pipeline.

```python
# From src/data_processing/audio_processor.py
from pathlib import Path
from typing import Union, Tuple
import numpy as np
import soundfile as sf
import scipy.signal

from src.shared.logging import get_logger

logger = get_logger("audio_processor")
```

---

## 2. Step-by-Step Code Walkthrough

### Step 1: Disk Ingestion and Existence Validation
```python
def load_audio(
    file_path: Union[str, Path],
    target_sample_rate: int = 16000,
    to_mono: bool = True
) -> Tuple[np.ndarray, int]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Read audio array and native sampling rate via libsndfile
    data, sample_rate = sf.read(str(path))
```
- **Why `soundfile` instead of `librosa` or `scipy.io.wavfile`?**
  `soundfile` is built atop C-based `libsndfile`, offering memory-mapped reads, low overhead, and native support for 24-bit PCM, FLAC, and OGG containers.

### Step 2: Floating-Point Precision Standardization
```python
    # Convert multi-byte integer representation to standard float32
    if data.dtype != np.float32:
        data = data.astype(np.float32)
```
- Native 16-bit PCM samples on disk are signed integers in the range $[-32768, +32767]$. `soundfile.read()` automatically scales integer samples to normalized float values in the range $[-1.0, +1.0]$. The explicit `.astype(np.float32)` ensures memory compatibility with PyTorch CUDA tensors without requiring double-precision (float64) memory overhead.

### Step 3: Multi-Channel Downmixing (Mono Averaging)
```python
    # Convert multi-channel to mono
    if to_mono and data.ndim > 1:
        data = np.mean(data, axis=1)
```
- For multi-channel recordings, naive selection of a single channel (e.g. channel 0) risks selecting an unpowered or noisy secondary microphone. Averaging across the channel dimension (`axis=1`) collapses stereo audio to a balanced mono track.

### Step 4: Resampling to Standard 16,000 Hz
```python
    # Resample if sample rate differs
    if sample_rate != target_sample_rate:
        num_target_samples = int(round(len(data) * float(target_sample_rate) / float(sample_rate)))
        data = scipy.signal.resample(data, num_target_samples).astype(np.float32)
        sample_rate = target_sample_rate

    return data, sample_rate
```
- In Lecture 04, we study how rational multirate filtering is implemented. Here, `scipy.signal.resample` performs Fourier-domain sinc interpolation to map arbitrary sample counts to exactly $N_{\text{target}} = \text{round}(N_{\text{in}} \times f_{\text{target}} / f_{\text{in}})$.

---

## 3. Dynamic Range Normalization

```python
def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    # [Docstring]
    # Peak normalizes audio array to target_peak (default 0.95) to prevent clipping.
    # [Docstring]
    max_val = np.max(np.abs(audio))
    if max_val > 1e-6:
        return (audio / max_val * target_peak).astype(np.float32)
    return audio
```

### Critical Engineering Parameters:
1. **`1e-6` Threshold**: Protects against division-by-zero on pure silence buffers.
2. **`target_peak = 0.95`**: Scaling to $0.95$ leaves $-0.45 \text{ dB}$ of headroom, preventing digital clipping if downstream sinc filters overshoot the maximum amplitude.
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab: Audio Sampling, Quantization, and Aliasing Simulation

## Lab Objectives
In this laboratory session, students will:
1. Simulate the continuous-to-discrete sampling process in pure Python/NumPy.
2. Induce and visualize high-frequency aliasing foldback when $f_s < 2 f_{\max}$.
3. Implement a uniform linear $B$-bit quantizer and empirically verify the $6.02 \text{ dB/bit}$ SQNR rule.
4. Implement a DC offset removal filter and verify zero-bias signal conditioning.

---

## Exercise 1: Simulating Sampling and Aliasing Foldback

Run the following script to observe aliasing when a $9,000 \text{ Hz}$ tone is sampled at $16,000 \text{ Hz}$ (where the Nyquist limit is $8,000 \text{ Hz}$):

```python
#!/usr/bin/env python3
# Lab Exercise 1: Sampling and Aliasing Foldback Simulation
import numpy as np

# 1. Simulate "continuous" analog ground truth at 192 kHz
f_analog = 192000
duration = 0.05  # 50 ms
t_analog = np.linspace(0, duration, int(f_analog * duration), endpoint=False)

# Test tone: 9,000 Hz high-frequency fricative whistle
f_tone = 9000
x_analog = np.cos(2 * np.pi * f_tone * t_analog)

# 2. Sample at standard ASR rate: 16 kHz (Nyquist = 8,000 Hz)
f_sample = 16000
step = f_analog // f_sample
t_discrete = t_analog[::step]
x_discrete = x_analog[::step]

# 3. Compute FFT of discrete sampled signal
N = len(x_discrete)
fft_vals = np.fft.rfft(x_discrete)
freqs = np.fft.rfftfreq(N, d=1.0 / f_sample)
magnitudes = np.abs(fft_vals) / N

peak_idx = np.argmax(magnitudes)
perceived_freq = freqs[peak_idx]

print(f"True Analog Frequency:       {f_tone} Hz")
print(f"Sampling Frequency (f_s):    {f_sample} Hz (Nyquist limit = {f_sample//2} Hz)")
print(f"Perceived Aliased Frequency: {perceived_freq:.1f} Hz")
print(f"Theoretical Aliased Fold:    {abs(f_sample - f_tone)} Hz")
```

---

## Exercise 2: Implementing a Uniform Quantizer and Empirical SQNR Verification

```python
#!/usr/bin/env python3
# Lab Exercise 2: Uniform Quantization and SQNR Verification
import numpy as np

def uniform_quantize(signal, bit_depth, v_max=1.0):
    # [Docstring]
    # Uniform linear B-bit quantizer
    # [Docstring]
    num_levels = 2 ** bit_depth
    delta = (2.0 * v_max) / num_levels
    # Quantize and clip
    indices = np.round((signal + v_max) / delta - 0.5)
    indices = np.clip(indices, 0, num_levels - 1)
    quantized = indices * delta - v_max + (delta / 2.0)
    return quantized, delta

# Generate full-scale 1 kHz test sinusoid
fs = 16000
t = np.linspace(0, 1.0, fs, endpoint=False)
signal = 0.95 * np.sin(2 * np.pi * 1000 * t)
signal_power = np.mean(signal ** 2)

print("Bit Depth (B) | Measured Noise Power | Measured SQNR (dB) | Theory (6.02B + 1.76)")
print("-" * 75)

for B in [4, 6, 8, 12, 16]:
    quantized, delta = uniform_quantize(signal, bit_depth=B, v_max=1.0)
    noise = signal - quantized
    noise_power = np.mean(noise ** 2)
    
    sqnr_db = 10 * np.log10(signal_power / noise_power)
    theory_db = 6.02 * B + 1.76 + 10 * np.log10(signal_power / 1.0)
    
    print(f"{B:13d} | {noise_power:20.4e} | {sqnr_db:18.2f} | {theory_db:21.2f}")
```

---

## Exercise 3: DC Offset Removal Filter

```python
#!/usr/bin/env python3
# Lab Exercise 3: DC Offset Filtration
import numpy as np

# Simulate a 16 kHz audio buffer with a hardware DC bias of +0.12V
fs = 16000
t = np.linspace(0, 0.5, int(0.5 * fs), endpoint=False)
raw_speech = 0.4 * np.sin(2 * np.pi * 300 * t) + 0.12  # Hardware DC leak

print(f"Raw Audio Mean (DC Bias): {np.mean(raw_speech):.6f} V")

# Apply Mean Subtraction Conditioning
conditioned_speech = raw_speech - np.mean(raw_speech)
print(f"Conditioned Audio Mean:   {np.mean(conditioned_speech):.6f} V")
```
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 03 (Sound Waves, Digital Audio, and Sampling)

## Problem 1: Nyquist Rate and Aliasing Foldover
A speech signal contains acoustic energy up to $9.5 \text{ kHz}$ from sharp Kashmiri sibilant fricatives (/s/, /ʃ/).
A researcher incorrectly configures the ADC hardware to sample the speech at $f_s = 14 \text{ kHz}$ without an analog anti-aliasing lowpass filter.

1. What is the Nyquist frequency of the ADC system?
2. What happens to the acoustic spectral components in the range $7.0 \text{ kHz} < f \le 9.5 \text{ kHz}$?
3. Calculate the exact perceived frequency in the digital output for a fricative whistling frequency of $8.8 \text{ kHz}$.
4. What is the minimum sampling frequency required to digitize this signal without aliasing?

---

## Problem 2: Signal-to-Quantization-Noise Ratio and Dynamic Range
A high-fidelity speech recording studio uses a 24-bit ADC with an input voltage range of $[-2.5\text{ V}, +2.5\text{ V}]$.
A telecommunications system transmits speech using an 8-bit uniform quantizer over $[-1.0\text{ V}, +1.0\text{ V}]$.

1. Calculate the quantization step size $\Delta$ for both the 24-bit studio ADC and the 8-bit telephone system.
2. By how many decibels does the 24-bit studio system outperform the 8-bit system in theoretical full-scale SQNR?
3. If an ASR acoustic model requires an acoustic dynamic range of at least $85 \text{ dB}$ to distinguish quiet whisper consonants from loud vowels, prove whether an 8-bit quantizer is sufficient.

---

## Problem 3: Whittaker-Shannon Sinc Interpolation at Off-Grid Points
Consider a discrete audio sequence sampled at $f_s = 16,000 \text{ Hz}$ ($T_s = 62.5 \ \mu\text{s}$):
$$x[0] = 0.80, \quad x[1] = 0.50, \quad x[2] = -0.30$$
with $x[n] = 0$ for all other $n$.

1. Using the Whittaker-Shannon interpolation formula, write the exact mathematical expression for continuous reconstruction $x(t)$.
2. Calculate the reconstructed continuous amplitude at time $t = 0.5 T_s = 31.25 \ \mu\text{s}$. (Note: $\text{sinc}(0.5) = \frac{\sin(\pi / 2)}{\pi / 2} = \frac{2}{\pi} \approx 0.6366$).

---

## Problem 4: Vocal Tract Resonances (Formant Acoustics)
Model an adult speaker's vocal tract as a lossless uniform acoustic tube of length $L = 17.0 \text{ cm}$ open at the mouth and closed at the glottis. Assume the speed of sound is $c = 340 \text{ m/s}$.

1. Calculate the first three formant frequencies ($F_1, F_2, F_3$).
2. If the speaker inhales helium gas, increasing the speed of sound to $c_{\text{helium}} = 890 \text{ m/s}$, calculate the new formant frequencies.
3. Explain why the speaker's pitch ($F_0$) does not shift proportionally with helium, while formant frequencies ($F_1, F_2$) shift dramatically.
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions to Exercises: Lecture 03

## Solution to Problem 1: Nyquist Rate and Aliasing Foldover

### Part 1: Nyquist Frequency
The Nyquist frequency $f_N$ is half the sampling rate:
$$f_N = \frac{f_s}{2} = \frac{14,000 \text{ Hz}}{2} = \mathbf{7,000 \text{ Hz (7.0 kHz)}}$$

### Part 2: Consequence for Frequencies in $[7.0 \text{ kHz}, 9.5 \text{ kHz}]$
Because these frequencies exceed $f_N = 7.0 \text{ kHz}$, they undergo **spectral foldback aliasing**. They fold across the $7.0 \text{ kHz}$ boundary into the baseband $[4.5 \text{ kHz}, 7.0 \text{ kHz}]$, corrupting mid-frequency consonant representations.

### Part 3: Perceived Aliased Frequency for $f = 8.8 \text{ kHz}$
The aliased frequency $f_{\text{alias}}$ is:
$$f_{\text{alias}} = |f_s - f| = |14,000 - 8,800| = \mathbf{5,200 \text{ Hz (5.2 kHz)}}$$
The $8.8 \text{ kHz}$ high-frequency whistle appears as an artificial $5.2 \text{ kHz}$ tone.

### Part 4: Minimum Sampling Frequency
$$f_s \ge 2 f_{\max} = 2 \times 9,500 \text{ Hz} = \mathbf{19,000 \text{ Hz (19.0 kHz)}}$$

---

## Solution to Problem 2: SQNR and Dynamic Range

### Part 1: Quantization Step Size $\Delta$
- For 24-bit system ($V_{\max} = 2.5\text{ V}, 2^{24} = 16,777,216$ levels):
  $$\Delta_{24} = \frac{2 \times 2.5}{2^{24}} = \frac{5.0}{16,777,216} \approx \mathbf{2.980 \times 10^{-7} \text{ V (0.298 } \mu\text{V)}}$$
- For 8-bit system ($V_{\max} = 1.0\text{ V}, 2^8 = 256$ levels):
  $$\Delta_8 = \frac{2 \times 1.0}{256} = \frac{2.0}{256} = \mathbf{7.8125 \times 10^{-3} \text{ V (7.8125 mV)}}$$

### Part 2: SQNR Advantage
Using the $6.02 \text{ dB/bit}$ rule:
$$\Delta \text{SQNR} = 6.02 \times (24 - 8) = 6.02 \times 16 = \mathbf{96.32 \text{ dB}}$$
The 24-bit system provides **$96.32 \text{ dB}$ higher SQNR**.

### Part 3: Sufficiency of 8-bit Quantizer
An 8-bit quantizer provides:
$$\text{SQNR}_{\max} \approx 6.02 \times 8 + 1.76 = 49.92 \text{ dB}$$
Because $49.92 \text{ dB} < 85.0 \text{ dB}$, an 8-bit quantizer **fails to satisfy the dynamic range requirement by $35.08 \text{ dB}$**. Low-energy consonants will be buried under quantization noise. A minimum of 16 bits ($98.08 \text{ dB}$) is required.

---

## Solution to Problem 3: Whittaker-Shannon Sinc Interpolation

### Part 1: Continuous Expression
$$x(t) = 0.80 \cdot \text{sinc}\left(\frac{t}{T_s}\right) + 0.50 \cdot \text{sinc}\left(\frac{t - T_s}{T_s}\right) - 0.30 \cdot \text{sinc}\left(\frac{t - 2T_s}{T_s}\right)$$

### Part 2: Amplitude at $t = 0.5 T_s$
Evaluate each sinc term:
1. Term 1 ($n=0$): $\text{sinc}(0.5) = \frac{\sin(\pi / 2)}{\pi / 2} = \frac{2}{\pi} \approx 0.63662$
2. Term 2 ($n=1$): $\text{sinc}(0.5 - 1) = \text{sinc}(-0.5) = \frac{\sin(-\pi / 2)}{-\pi / 2} = \frac{2}{\pi} \approx 0.63662$
3. Term 3 ($n=2$): $\text{sinc}(0.5 - 2) = \text{sinc}(-1.5) = \frac{\sin(-3\pi / 2)}{-3\pi / 2} = \frac{1}{-1.5 \pi} = -\frac{2}{3\pi} \approx -0.21221$

Computing the sum:
$$x(0.5 T_s) = 0.80(0.63662) + 0.50(0.63662) - 0.30(-0.21221)$$
$$x(0.5 T_s) = 0.50930 + 0.31831 + 0.06366 = \mathbf{0.89127}$$

---

## Solution to Problem 4: Vocal Tract Resonances

### Part 1: Formant Frequencies in Air ($c = 340 \text{ m/s}, L = 0.17 \text{ m}$)
$$F_n = \frac{(2n - 1) c}{4 L} = \frac{(2n - 1) \times 340}{4 \times 0.17} = \frac{(2n - 1) \times 340}{0.68} = (2n - 1) \times 500 \text{ Hz}$$
- **$F_1$**: $1 \times 500 = \mathbf{500 \text{ Hz}}$
- **$F_2$**: $3 \times 500 = \mathbf{1500 \text{ Hz}}$
- **$F_3$**: $5 \times 500 = \mathbf{2500 \text{ Hz}}$

### Part 2: Formant Frequencies in Helium ($c = 890 \text{ m/s}$)
$$F_n = (2n - 1) \frac{890}{4 \times 0.17} = (2n - 1) \frac{890}{0.68} \approx (2n - 1) \times 1308.8 \text{ Hz}$$
- **$F_1$**: $1 \times 1308.8 = \mathbf{1309 \text{ Hz}}$ (shifted by $+162\%$)
- **$F_2$**: $3 \times 1308.8 = \mathbf{3926 \text{ Hz}}$
- **$F_3$**: $5 \times 1308.8 = \mathbf{6544 \text{ Hz}}$

### Part 3: Pitch ($F_0$) vs. Formant ($F_n$) Divergence
- **Formants ($F_n$)** are acoustic resonance frequencies of the vocal tract cavity. They depend directly on the medium's speed of sound: $F_n \propto c$.
- **Pitch ($F_0$)** is the mechanical vibration frequency of the vocal folds, determined by vocal fold mass, tension, and subglottal pressure: $F_0 \approx \frac{1}{2 L_{\text{cord}}} \sqrt{\frac{\sigma}{\rho_{\text{tissue}}}}$. It is independent of the surrounding air speed of sound.
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Conceptual Quiz: Lecture 03 (Sound Waves, Digital Audio, and Sampling)

## Question 1: Acoustic Physics & Spectral Tilt
According to Gunnar Fant's Source-Filter Model of speech production, what is the net spectral tilt of human speech radiated into open air, and why?

- [ ] A) $-12 \text{ dB/octave}$ because the vocal tract resonator absorbs high-frequency vibrations.
- [ ] B) $+6 \text{ dB/octave}$ because the lip opening acts as an acoustic amplifier.
- [ ] C) $-6 \text{ dB/octave}$ because the $-12 \text{ dB/octave}$ glottal source roll-off is partially offset by the $+6 \text{ dB/octave}$ lip radiation high-pass filter.
- [ ] D) $0 \text{ dB/octave}$ because the lungs maintain constant pressure across all frequencies.

---

## Question 2: Nyquist-Shannon Sampling Theorem
An acoustic engineer samples an audio signal containing frequencies up to $11 \text{ kHz}$ at a sampling frequency of $f_s = 16 \text{ kHz}$ without an anti-aliasing filter. At what frequency will a $10.5 \text{ kHz}$ sibilant component appear in the sampled digital output?

- [ ] A) $10.5 \text{ kHz}$
- [ ] B) $8.0 \text{ kHz}$
- [ ] C) $5.5 \text{ kHz}$
- [ ] D) $2.5 \text{ kHz}$

---

## Question 3: Quantization Noise Mathematics
In linear uniform Pulse Code Modulation (PCM) quantization, why does each additional bit of resolution increase the Signal-to-Quantization-Noise Ratio (SQNR) by approximately $6.02 \text{ dB}$?

- [ ] A) Because each bit doubles the sampling frequency $f_s$.
- [ ] B) Because doubling the number of levels ($2^{B+1}$) halves the quantization step size ($\Delta/2$), reducing noise power $\Delta^2 / 12$ by a factor of 4 ($10 \log_{10}(4) \approx 6.02 \text{ dB}$).
- [ ] C) Because the speed of sound in air increases by $6.02 \text{ m/s}$ per bit.
- [ ] D) Because the sinc interpolation filter order doubles with each bit.

---

## Question 4: Kashmiri Vowel Formant Identification
A phonetics researcher analyzes the formant profile of a recorded Kashmiri vowel and finds $F_1 \approx 500 \text{ Hz}$ and $F_2 \approx 1500 \text{ Hz}$. Which vowel is most likely being articulated?

- [ ] A) High front vowel /iː/ (expected $F_1 \approx 280\text{ Hz}, F_2 \approx 2300\text{ Hz}$)
- [ ] B) Low back vowel /aː/ (expected $F_1 \approx 800\text{ Hz}, F_2 \approx 1100\text{ Hz}$)
- [ ] C) Mid-central unrounded vowel /əː/ (characteristic $F_1 \approx 500\text{ Hz}, F_2 \approx 1500\text{ Hz}$)
- [ ] D) High back rounded vowel /uː/ (expected $F_1 \approx 300\text{ Hz}, F_2 \approx 800\text{ Hz}$)

---

## Question 5: Digital Preprocessing Invariants
In [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py), why is peak normalization scaled to `target_peak = 0.95` rather than `1.0`?

- [ ] A) To compensate for the $5\%$ loss of speech energy during MP3 compression.
- [ ] B) To reserve approximately $0.45 \text{ dB}$ of digital headroom, preventing inter-sample clipping during downstream band-limited sinc resampling.
- [ ] C) To ensure the mean DC offset is strictly zero.
- [ ] D) Because PyTorch CUDA kernels cannot allocate tensors with values equal to $1.0$.

---

## Answer Key & Distractor Post-Mortems

### Question 1:
- **Correct Answer**: **C**
- **Justification**: $S(f) = E(f) \cdot H(f) \cdot R(f)$. The glottal pulse rolls off at $-12 \text{ dB/octave}$ ($1/f^2$). Vocal tract resonances create formant peaks but impart no net tilt. Radiation at the lips acts as an acoustic differentiator, contributing $+6 \text{ dB/octave}$ ($j\omega$). The sum is $-12 + 6 = -6 \text{ dB/octave}$.
- **Distractor Autopsy**:
  - *Option A*: Omits the $+6 \text{ dB/octave}$ high-pass boost from lip radiation.
  - *Option B*: Inverts the glottal source contribution.
  - *Option D*: Violates aerodynamic conservation of energy.

### Question 2:
- **Correct Answer**: **C**
- **Justification**: The Nyquist limit is $f_s / 2 = 8.0 \text{ kHz}$. A frequency of $10.5 \text{ kHz}$ exceeds the Nyquist limit by $2.5 \text{ kHz}$. It folds over across $8.0 \text{ kHz}$ to $|16.0 - 10.5| = 5.5 \text{ kHz}$.
- **Distractor Autopsy**:
  - *Option A*: Assumes no aliasing occurs.
  - *Option B*: Conflates the Nyquist boundary with the aliased frequency.
  - *Option D*: Subtracts $10.5$ from $8.0$ rather than from $f_s = 16.0$.

### Question 3:
- **Correct Answer**: **B**
- **Justification**: Adding 1 bit doubles quantization levels ($2^B \to 2^{B+1}$), halving the step size $\Delta' = \Delta / 2$. Noise variance is $\sigma_e^2 = \Delta^2 / 12$, so $\sigma_{e,\text{new}}^2 = (\Delta/2)^2 / 12 = \frac{1}{4} \sigma_e^2$. A factor of 4 reduction in noise power corresponds to $10 \log_{10}(4) = 20 \log_{10}(2) \approx 6.02 \text{ dB}$ improvement in SQNR.
- **Distractor Autopsy**:
  - *Option A*: Quantization depth alters amplitude resolution, not sampling rate.
  - *Option C*: The speed of sound is an environmental constant unaffected by digital bit depth.
  - *Option D*: Sinc filter order is independent of quantization bit depth.

### Question 4:
- **Correct Answer**: **C**
- **Justification**: Central vowels in Kashmiri are characterized by an intermediate $F_2$ near $1500 \text{ Hz}$ and an intermediate $F_1 \approx 500 \text{ Hz}$, reflecting a neutral tongue position in the vocal tract.
- **Distractor Autopsy**:
  - *Option A*: High front vowels have low $F_1$ ($<300\text{ Hz}$) and very high $F_2$ ($>2200\text{ Hz}$).
  - *Option B*: Low vowels have high $F_1$ ($>750\text{ Hz}$).
  - *Option D*: Back rounded vowels have very low $F_2$ ($<900\text{ Hz}$) due to lip rounding and tongue retraction.

### Question 5:
- **Correct Answer**: **B**
- **Justification**: When discrete samples with peak amplitude $1.0$ are resampled using band-limited sinc interpolation, Gibbs ringing and intermediate continuous peaks can exceed $1.0$. Scaling to $0.95$ provides a safety margin ($20 \log_{10}(1.0 / 0.95) \approx 0.45 \text{ dB}$) preventing numerical clipping.
- **Distractor Autopsy**:
  - *Option A*: Peak normalization does not reverse MP3 psychoacoustic loss.
  - *Option C*: DC offset is handled by mean subtraction, not peak scaling.
  - *Option D*: CUDA tensors easily represent $1.0$.
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Connections: Repository Mapping and Acoustic Provenance

---

## 1. Concrete Research Lineage Across Historical Stages

The acoustic physics and sampling theory presented in Lecture 03 directly connect to the following repository research stages:

```
┌────────────────────────────────────────────────────────────────────────┐
│ STAGE 01: Raw Ingestion & Kaldi Format Compliance                      │
│ - Script: stages/stage_01/prepare_audio.sh                             │
│ - Requirement: Mandatory conversion from heterogeneous MP3 to 16 kHz   │
│ - Finding: Kaldi refused 24-bit audio; required strict 16-bit PCM.     │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ STAGE 03: Unified Audio Preprocessing & Format Harmonization           │
│ - Script: src/data_processing/audio_processor.py                       │
│ - Standard: Mono downmixing, float32 scaling, 0.95 peak normalization  │
│ - Provenance: Established project-wide audio invariants.               │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ STAGE 20R/20S: The 22.05 kHz Forensic Audio Audit                      │
│ - Script: stages/stage_20s/audit_sample_rates.py                       │
│ - Discovery: 1,842 Bolbosh files were unresampled 22.05 kHz audio      │
│ - Outcome: Enforced 16 kHz Kaiser sinc resampling across all data.     │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Source Code & Script Cross-Reference

| Topic | Codebase Location | Primary Function / Object |
| :--- | :--- | :--- |
| **Audio Loading & Resampling** | [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py) | `load_audio()` |
| **Peak Normalization & Clipping Guard** | [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py) | `normalize_audio(target_peak=0.95)` |
| **Batch Audio Duration Audit** | `src/data_audit/01_scan_physical_audio.py` | `scan_audio_metadata()` |
| **Audio Invariant Logger** | [`src/shared/logging.py`](file:///home/musa/Kashmiri%20Project/src/shared/logging.py) | `get_logger("audio_processor")` |

---

## 3. Dataset Audit Evidence: Historical Sampling Frequencies

During the comprehensive dataset forensic audit (`src/data_audit/01_scan_physical_audio.py`), physical audio files across all 12 ingested datasets were inspected for sampling rate, bit depth, and channel count:

| Source Dataset | Ingested Format | Native Sampling Rate | Native Channels | Production Transformation |
| :--- | :---: | :---: | :---: | :--- |
| **Bolbosh Radio Archive** | WAV (PCM) | **22,050 Hz** | Stereo (2) | Mono mix + Kaiser sinc to 16 kHz |
| **IndicVoices Kashmiri** | FLAC | 16,000 Hz | Mono (1) | Verified native 16 kHz |
| **WAAZ Religious Sermons** | MP3 | 44,100 Hz | Stereo (2) | Mono mix + Kaiser sinc to 16 kHz |
| **Kaeshur Quranic Speech** | MP3 | 44,100 Hz | Mono (1) | Kaiser sinc to 16 kHz |
| **Community Mobile Audio** | AAC / M4A | 48,000 Hz | Mono (1) | Kaiser sinc to 16 kHz |

Without strict verification of Nyquist limits and sampling rates during initial ingestion, acoustic models trained on raw inputs learn corrupted acoustic representations, motivating the deep exploration of resampling in Lecture 04.
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# Academic References: Lecture 03 (Sound Waves, Digital Audio, and Sampling)

---

## 1. Primary Foundational Literature

1. **Shannon, C. E.** (1949). *Communication in the presence of noise*. Proceedings of the IRE, 37(1), 10–21.
   - *Significance*: Established the mathematical proof of the sampling theorem for band-limited signals and the continuous Whittaker-Shannon sinc reconstruction formula.

2. **Nyquist, H.** (1928). *Certain topics in telegraph transmission theory*. Transactions of the American Institute of Electrical Engineers, 47(2), 617–644.
   - *Significance*: Formulated the relationship between transmission channel bandwidth and maximum independent signaling speed (the Nyquist rate).

3. **Fant, G.** (1960). *Acoustic Theory of Speech Production*. Mouton & Co., The Hague.
   - *Significance*: The foundational treatise on the source-filter model, formalizing vocal tract cavity standing waves, formant equations, and radiation impedance.

4. **Stevens, K. N.** (1998). *Acoustic Phonetics*. MIT Press, Cambridge, MA.
   - *Significance*: Exhaustive physical acoustics of speech articulation, source-tract interactions, and vowel/consonant spectral characteristics.

5. **Oppenheim, A. V., & Schafer, R. W.** (2009). *Discrete-Time Signal Processing* (3rd ed.). Prentice Hall, Upper Saddle River, NJ.
   - *Significance*: Authoritative textbook on discrete-time signals, continuous-to-discrete sampling, Dirac comb Fourier representations, and uniform quantization noise analysis.

6. **Bennett, W. R.** (1948). *Spectra of quantized signals*. Bell System Technical Journal, 27(3), 446–472.
   - *Significance*: Derived the statistical model of quantization noise variance ($\sigma_e^2 = \Delta^2 / 12$) under uniform quantization.

---

## 2. Kashmiri Phonology & Acoustic Phonetics

7. **Koul, O. N.** (2005). *Studies in Kashmiri Linguistics*. Indian Institute of Language Studies, Delhi.
   - *Significance*: Acoustic and articulatory measurements of Kashmiri central vowels /ə/, /əː/, /ɨ/, /ɨː/ and palatalized consonants.

8. **Wali, K., & Koul, O. N.** (1997). *Kashmiri: A Cognitive-Descriptive Grammar*. Routledge, London.
   - *Significance*: Detailed linguistic description of Kashmiri phonemic inventory, vowel length contrasts, and stress rules.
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
    print(f"Enhancing Module 02, Lecture 03 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        stripped_content = content.strip() + "\n"
        file_path.write_text(stripped_content, encoding="utf-8")
        line_count = len(stripped_content.splitlines())
        total_lines += line_count
        print(f"  [+] Wrote {filename:28s} ({line_count:4d} lines)")
        
    print(f"\nSuccessfully enhanced all 11 files in Lecture 03! Total lines: {total_lines}")

if __name__ == "__main__":
    main()
