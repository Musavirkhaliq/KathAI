#!/usr/bin/env python3
"""
Enhancement Script for Module 02: README.md
"Speech Signal Processing & The Mathematics of Sound"
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MODULE_README = BASE_DIR / "teaching/modules/module_02_speech_and_audio/README.md"

README_CONTENT = r"""# Module 02: Speech Signal Processing & The Mathematics of Sound

---

## 1. Module Overview & Pedagogical Scope

Welcome to **Module 02** of the EduCasheer Kashmiri Automatic Speech Recognition (ASR) curriculum. Having established the conceptual sequence transduction formulation and production pipeline anatomy in Module 01, this module descends into the physical, mathematical, and algorithmic foundations of the acoustic signal itself: **the physics of speech production, analog-to-digital sampling, multirate signal processing, and time-frequency spectral analysis**.

Speech recognition systems do not operate on symbolic text or abstract concepts; they operate on continuous longitudinal pressure oscillations in air, converted by a microphone transducer into an electrical voltage, digitized via Pulse Code Modulation (PCM), conditioned through multirate polyphase filters, and transformed into spectral or learnable convolutional representations.

Every high-level machine learning success or failure in speech recognition is bounded by the integrity of this signal chain. In this module, students will uncover how a seemingly benign signal-processing oversight—the unresampled **22.05 kHz audio defect** in the historical Bolbosh Kashmiri radio archive—corrupted acoustic representations across 30+ experimental stages, distorted phonetic formants by 37.8%, and created hundreds of phantom word errors until forensic discovery and mathematical recovery in Stage 20R/20S.

```
+----------------------------------------------------------------------------------------------------+
|                                    MODULE 02 CONCEPTUAL FLOW                                        |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [Longitudinal Pressure Waves & Vocal Tract Acoustics]                                              |
|         │                                                                                          |
|         ▼                                                                                          |
|  [Continuous-to-Discrete Sampling & Quantization] ──▶ Nyquist-Shannon & 16-bit PCM (Lecture 03)    |
|         │                                                                                          |
|         ▼                                                                                          |
|  [Multirate Signal Processing & Resampling] ────────▶ Polyphase Kaiser Sinc Filters (Lecture 04)   |
|         │                                                                                          |
|         ▼                                                                                          |
|  [Forensic Case Study: The 22.05 kHz Defect] ───────▶ The Stage 20R/20S Forensic Recovery          |
|         │                                                                                          |
|         ▼                                                                                          |
|  [Time-Frequency Spectral Analysis] ────────────────▶ STFT, Spectrograms & Mel Banks (Lecture 05)  |
|         │                                                                                          |
|         ▼                                                                                          |
|  [Acoustic Representation Transition] ──────────────▶ Classical MFCCs vs. Modern Raw 1D Conv       |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Module Learning Objectives

Upon rigorous completion of this module, students and researchers will be able to:
1. **Model Speech Acoustic Physics**: Derive the 3D acoustic wave equation, apply Gunnar Fant's source-filter model ($S(f) = E(f) \cdot H(f) \cdot R(f)$), and compute acoustic impedance, sound pressure level (SPL), and vowel formant frequencies for Kashmiri central vowels (/ə/, /əː/, /ɨ/, /ɨː/).
2. **Apply Sampling & Quantization Theory**: Mathematically prove the Nyquist-Shannon Sampling Theorem using Dirac comb Fourier analysis, derive the Whittaker-Shannon sinc reconstruction formula, and prove the Signal-to-Quantization-Noise Ratio formula $\text{SQNR} \approx 6.02 B + 1.76 \text{ dB}$ for uniform $B$-bit PCM.
3. **Master Multirate Polyphase Resampling**: Formulate rational sampling rate conversion ($L/M$), contrast linear interpolation against windowed sinc interpolation, and configure optimal Kaiser window parameters ($\beta = 8.5555$, rolloff $= 0.94$) to guarantee $>80 \text{ dB}$ stopband rejection.
4. **Conduct Signal Processing Forensic Audits**: Dissect the historical Stage 20R/20S audio defect, mathematically proving how feeding 22.05 kHz audio into a 16 kHz model shifts perceived formants by $F_{\text{perceived}} = 0.7256 F_{\text{true}}$, turning central vowels into back rounded vowels and generating 493 phantom word errors.
5. **Formulate Time-Frequency Representations**: Compute the Discrete Fourier Transform (DFT), analyze the Gabor-Heisenberg uncertainty trade-off ($\Delta t \cdot \Delta f \ge \frac{1}{4\pi}$), and construct wideband vs. narrowband Short-Time Fourier Transform (STFT) spectrograms.
6. **Bridge Classical Filterbanks and Modern Convolutional Encoders**: Derive the non-linear Mel psychoacoustic scale, construct triangular Mel filterbanks, calculate Mel-Frequency Cepstral Coefficients (MFCCs) via DCT-II, and explain why modern self-supervised models (wav2vec 2.0, XLS-R) replace hand-crafted filterbanks with temporal 1D convolutional layers.

---

## 3. Detailed Lecture Index

Module 02 consists of three comprehensive, multi-part lectures:

| Lecture ID | Title | Core Pedagogical Concepts | Document Count |
| :---: | :--- | :--- | :---: |
| **Lecture 03** | [Sound Waves, Digital Audio, and Sampling](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_03_sound_waves_and_sampling/README.md) | Acoustic wave equation, impedance, source-filter theory of speech, Nyquist-Shannon theorem, Whittaker-Shannon sinc reconstruction, uniform PCM quantization, SQNR proof ($6.02B + 1.76\text{ dB}$), dynamic range, clipping, DC offset removal. | 11 Documents |
| **Lecture 04** | [Audio Preprocessing, Resampling, and the 22.05 kHz Defect](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_04_resampling_and_22khz_defect/README.md) | Rational factor resampling ($320/441$), linear interpolation defects, Whittaker-Shannon sinc kernel, Kaiser window polyphase filtering ($\beta=8.5555$, rolloff$=0.94$), Stage 20R/20S Bolbosh 22.05 kHz defect case study, 493 phantom word errors, production implementation in [`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py). | 11 Documents |
| **Lecture 05** | [Fourier Analysis, Spectrograms, and Filterbanks](file:///home/musa/Kashmiri%20Project/teaching/modules/module_02_speech_and_audio/lecture_05_fourier_analysis_and_filterbanks/README.md) | Continuous and Discrete Fourier Transforms (DFT/FFT), STFT, windowing functions, Gabor-Heisenberg uncertainty trade-off, wideband vs. narrowband analysis, Mel psychoacoustic scale, triangular filterbanks, MFCCs via DCT-II, transition to learnable 1D Conv feature extractors. | 11 Documents |

---

## 4. Primary Research Connections

The concepts in this module are anchored in historical experimental breakthroughs and engineering audits across the repository:
- **[`src/data_processing/audio_processor.py`](file:///home/musa/Kashmiri%20Project/src/data_processing/audio_processor.py)**: The production audio conditioning engine enforcing 16 kHz sampling, mono mixing, and float32 peak normalization.
- **Stage 20R / 20S Forensic Integrity Audit & Audio Recovery**: The pivotal research milestone documenting the discovery and resolution of the 22.05 kHz unresampled audio bug, invalidating premature sequence training claims and establishing the canonical benchmark.
- **[`docs/research/METRIC_RECONCILIATION.md`](file:///home/musa/Kashmiri%20Project/docs/research/METRIC_RECONCILIATION.md)**: Forensic evidence detailing how Kaiser sinc resampling recovered 493 word errors and reconciled discrepancies across historical benchmarks.
"""

def main():
    print(f"Updating Module 02 README: {MODULE_README}")
    MODULE_README.write_text(README_CONTENT.strip() + "\n", encoding="utf-8")
    print(f"[+] Successfully wrote {len(README_CONTENT.strip().splitlines())} lines to Module 02 README.")

if __name__ == "__main__":
    main()
