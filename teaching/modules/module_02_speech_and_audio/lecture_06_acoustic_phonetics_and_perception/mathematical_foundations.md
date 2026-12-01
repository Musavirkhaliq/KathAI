# Mathematical Foundations: Lecture 06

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
