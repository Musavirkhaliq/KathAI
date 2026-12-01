# Lecture 04: Physics of Sound and Acoustic Waves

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
