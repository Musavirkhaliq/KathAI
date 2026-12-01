# Elementary Quantitative Foundations: Lecture 01

**Scope Note**: In keeping with the Module 01 Prerequisite Boundary, this document develops **only** elementary arithmetic and basic descriptive statistics for discrete audio arrays. Wave equations, Nyquist sampling proofs, Fourier transforms, and probabilistic ASR formulations appear in later lectures (starting with Bayes' Rule in Lecture 02).

---

## 1. Discrete Audio as an Indexed Numerical Sequence `[THEORY]`

When a computer loads a single-channel (mono) audio recording, it represents the sound as a finite sequence of $N$ real numbers:

$$\mathbf{x} = (x[0], x[1], x[2], \dots, x[N-1]), \quad x[n] \in [-1.0, +1.0]$$

- $n \in \{0, 1, \dots, N-1\}$ is the **sample index**.
- $x[n]$ is the normalized **amplitude** at sample $n$.

For a stereo recording with $C = 2$ channels, the computer stores two parallel sequences of length $N$ (a $N \times 2$ matrix).

---

## 2. Duration, Sample Count, and Sampling Rate Arithmetic `[DEDUCTION]`

Let $f_s$ denote the **sampling rate** (number of samples recorded per second, in Hertz, $\text{Hz}$) and $T_{\text{dur}}$ denote the **duration** of the audio clip in seconds.

The three quantities are linked by simple proportionality:

$$N = f_s \cdot T_{\text{dur}}$$

$$T_{\text{dur}} = \frac{N}{f_s}$$

$$f_s = \frac{N}{T_{\text{dur}}}$$

### Worked Example:
A Kashmiri utterance recorded at $f_s = 16,000 \text{ Hz}$ contains $N = 72,000$ samples. Its duration is:

$$T_{\text{dur}} = \frac{72,000 \text{ samples}}{16,000 \text{ samples/s}} = 4.50 \text{ seconds}$$

Each individual sample index step $n \to n+1$ corresponds to a physical time step of:

$$\Delta t = \frac{1}{f_s} = \frac{1}{16,000} \text{ s} = 0.0000625 \text{ s} = 0.0625 \text{ ms}$$

---

## 3. Elementary Amplitude & Loudness Summaries `[THEORY]`

Given an audio array $\mathbf{x} = (x[0], \dots, x[N-1])$, three simple summary statistics help us compare recordings quantitatively:

1. **Peak Amplitude**: The largest absolute excursion from zero:
   $$A_{\text{peak}} = \max_{0 \le n < N} |x[n]|$$
   If a recording hits the digital ceiling ($A_{\text{peak}} = 1.0$ across consecutive samples), **clipping** may have occurred.

2. **Mean Amplitude (DC Bias)**:
   $$\mu_x = \frac{1}{N} \sum_{n=0}^{N-1} x[n]$$
   A symmetric acoustic pressure wave oscillating around ambient pressure should have $\mu_x \approx 0$.

3. **Root-Mean-Square (RMS) Amplitude**:
   $$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x[n]^2}$$
   Because acoustic oscillations swing both positive and negative, averaging $x[n]$ directly cancels out to near zero. Squaring $x[n]^2$ first and taking the square root gives a reliable summary of overall signal strength (closely tied to perceived loudness).

---

## 4. Uncompressed Audio Storage Arithmetic `[DEDUCTION]`

An uncompressed PCM `.wav` file stores $N$ samples per channel, with $C$ channels and $b$ bytes per sample (e.g., $b = 2$ bytes for 16-bit audio):

$$\text{Audio Payload Size (bytes)} = N \cdot C \cdot b = (f_s \cdot T_{\text{dur}}) \cdot C \cdot b$$

For 1 hour ($3,600 \text{ s}$) of mono ($C=1$) 16-bit ($b=2$) speech at $16,000 \text{ Hz}$:

$$\text{Size} = 16,000 \times 3,600 \times 1 \times 2 = 115,200,000 \text{ bytes} \approx 109.86 \text{ MiB}$$

This explains why a 141-hour raw speech corpus requires tens of gigabytes of storage—and why formats, channel counts, and sampling rates immediately affect large-scale speech datasets.
