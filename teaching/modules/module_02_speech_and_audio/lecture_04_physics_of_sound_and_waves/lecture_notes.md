# Lecture 04: Physics of Sound and Acoustic Waves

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
