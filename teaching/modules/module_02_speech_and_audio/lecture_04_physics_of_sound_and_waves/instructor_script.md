# Instructor Delivery Script: Lecture 04 (Physics of Sound and Acoustic Waves)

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
