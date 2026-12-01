#!/usr/bin/env python3
"""Builder script for Module 03 Overview & Lecture 07: Digital Audio, Sampling and Quantization.

Generates:
  teaching/modules/module_03_digital_speech_and_signal_processing/README.md
  teaching/modules/module_03_digital_speech_and_signal_processing/lecture_07_digital_audio_sampling_and_quantization/lecture_07.ipynb
"""

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_DIR = REPO_ROOT / "teaching" / "modules" / "module_03_digital_speech_and_signal_processing"
OUT_NB = MOD_DIR / "lecture_07_digital_audio_sampling_and_quantization" / "lecture_07.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


MOD_README = """# Module 03: Digital Speech and Signal Processing

**Central Question:** *How can computers capture, represent, manipulate, and extract meaningful acoustic information from human speech?*  
**Manuscript Contribution:** Section 5.1 — Audio Preprocessing and Methodological Reliability.

## Lectures
- **L07:** [Digital Audio, Sampling and Quantization](lecture_07_digital_audio_sampling_and_quantization/lecture_07.ipynb)
- **L08:** Fourier Analysis and Frequency Representation *(planned)*
- **L09:** STFT, Windowing and Spectrograms *(planned)*
- **L10:** Mel Filterbanks, MFCCs and Acoustic Feature Representations *(planned)*
- **L11:** Digital Filtering, Audio Preprocessing and Resampling *(planned)*
"""


def build_notebook():
    cells = []

    # -------------------------------------------------------------------------
    # HEADER & LEARNING OBJECTIVES
    # -------------------------------------------------------------------------
    cells.append(md(r"""
# Lecture 07: Digital Audio, Sampling, and Quantization

**Module 03 — Digital Speech and Signal Processing**  
**Central Question:** *How can a continuous physical acoustic signal be represented by a finite collection of digital numbers?*  
**Prerequisites:** Module 01 and Module 02 (`L04–L06`: acoustic waves, source–filter theory, harmonics, formants, and human hearing).  
**Strictly Deferred:** Frequency-domain proof of sinc reconstruction, DFT/FFT (Lecture 08), STFT/spectrograms (Lecture 09), Mel filterbanks/MFCCs (Lecture 10), and the mathematical/forensic treatment of resampling and the `22.05 kHz` Bolbosh defect (Lecture 11).

---

### Learning Objectives
By the end of this lecture and Practical Lab 07, you will be able to:
1. **Trace the speech acquisition chain** and explain why digital samples are system-dependent measurements rather than calibrated physical Pascals.
2. **Distinguish time discretization (sampling), amplitude discretization (quantization), and numerical representation/encoding.**
3. **Derive mathematically** why frequencies separated by multiples of $f_s$ produce identical samples, apply the general folded alias formula, and explain phase ambiguity at $f = f_s/2$.
4. **Compare signal reconstruction methods** (zero-order hold, linear interpolation, and truncated sinc interpolation).
5. **Derive quantization error variance ($\Delta^2/12$) and ideal full-scale sine SQNR ($6.02 b + 1.76\text{ dB}$)**, and explain why real signals deviate when theoretical assumptions differ.
6. **Audit real Kashmiri audio headers, formats, per-channel peaks, and potential saturation**, and investigate digital information loss on real speech.
"""))

    # -------------------------------------------------------------------------
    # SETUP CELL
    # -------------------------------------------------------------------------
    cells.append(code(r"""
# Environment & optional repository manifest setup
# Dependency check: numpy, matplotlib, scipy, soundfile, ipywidgets
from pathlib import Path
from collections import Counter
import json
import csv
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import signal
from IPython.display import Audio, display
import ipywidgets as widgets

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

REPO_ROOT = None
_probe = Path.cwd().resolve()
while _probe != _probe.parent:
    if (_probe / "src").exists() and (_probe / "teaching").exists() and (_probe / "kashmiri_dataset").exists():
        REPO_ROOT = _probe
        break
    _probe = _probe.parent

MANIFEST_PATH = (
    REPO_ROOT / "teaching" / "datasets_for_teaching" / "kashmiri_teaching_samples.jsonl"
    if REPO_ROOT is not None
    else None
)
VAL_MANIFEST_PATH = (
    REPO_ROOT / "kashmiri_dataset" / "manifests" / "val.jsonl"
    if REPO_ROOT is not None
    else None
)
print(f"Standalone synthetic mode ready | Repo found: {REPO_ROOT is not None} | soundfile: {HAS_SOUNDFILE}")
"""))

    # -------------------------------------------------------------------------
    # PART 01 & 02: ACQUISITION CHAIN + CONTINUOUS VS DISCRETE SIGNALS
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 01 & 02 — From Physical Sound to Digital Audio & Signal Discretization

Physical speech arrives at a microphone as continuous pressure fluctuations $p(t)$. Turning $p(t)$ into numbers $x[n]$ requires an acquisition chain:

```text
Acoustic Pressure -> Microphone Transducer -> Analog Signal -> Conditioning/Gain -> Anti-Aliasing Filter -> ADC -> Digital Samples x[n]
```

### Scientific Precision on Acquisition
- **Microphone transduction:** Converts acoustic pressure variations into an electrical signal; the exact physical mechanism (condenser, dynamic, MEMS) depends on microphone design.
- **Practical anti-aliasing filters:** Real analog filters **attenuate** frequencies above a cutoff rather than cutting them off like a vertical brick wall, and therefore have **finite transition bandwidths**.
- **DAC reconstruction:** A Digital-to-Analog Converter reconstructs an analog representation from digital samples; **it cannot reverse information lost during quantization, clipping, or aliasing**.
- **Uncalibrated measurement:** Digital sample values depend on microphone sensitivity, preamp gain, and ADC scaling—they are not calibrated physical pressure in Pascals.

### Sampling vs. Quantization vs. Encoding
For a continuous-time signal $x(t)$ ($t \in \mathbb{R}$), **sampling** records values at uniform intervals $T_s = 1/f_s$:

$$x[n] = x(n T_s), \qquad n \in \mathbb{Z}$$

| Process | What Becomes Discrete? | Key Parameter |
|---|---|---|
| **Sampling** | **Time** ($t \rightarrow n T_s$) | Sampling frequency $f_s$ (Hz) |
| **Quantization** | **Amplitude** (mapping to $L = 2^b$ levels) | Bit depth $b$ |
| **Encoding / Format** | **Numerical representation & packaging** | Sample type (`PCM_16`, `float32`), codec (`FLAC`, `Opus`), container (`WAV`, `Ogg`) |
"""))

    cells.append(code(r"""
# Part 01 & 02 Visuals: Acquisition Chain + Continuous x(t) vs Discrete x[n]
fig, (ax_diag, ax_sig) = plt.subplots(2, 1, figsize=(12.5, 5.4), gridspec_kw={"height_ratios": [1.0, 1.35]})

ax_diag.set_xlim(0, 14)
ax_diag.set_ylim(0, 3)
ax_diag.axis("off")
blocks = [
    (0.2, 0.7, 1.8, 1.5, "#edf2f7", "Acoustic\nPressure p(t)"),
    (2.3, 0.7, 1.8, 1.5, "#fefcbf", "Microphone\nTransducer"),
    (4.4, 0.7, 1.8, 1.5, "#feebc8", "Analog Gain\nConditioning"),
    (6.5, 0.7, 1.9, 1.5, "#fed7d7", "Practical\nAnti-Aliasing"),
    (8.7, 0.7, 1.7, 1.5, "#bee3f8", "ADC\n(Sample+Quant)"),
    (10.7, 0.7, 3.0, 1.5, "#c6f6d5", "Digital Samples x[n]\n(Uncalibrated)"),
]
for x, y, w, h, fc, txt in blocks:
    ax_diag.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", fc=fc, ec="#2d3748", lw=1.5))
    ax_diag.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=8.3, fontweight="bold")
for x_end in [2.25, 4.35, 6.45, 8.65, 10.65]:
    ax_diag.annotate("", xy=(x_end, 1.45), xytext=(x_end - 0.25, 1.45), arrowprops=dict(arrowstyle="->", lw=2))
ax_diag.set_title("Speech Acquisition Chain (Simplified Model)", fontweight="bold", fontsize=11)

t_cont = np.linspace(0, 0.005, 1000)
x_cont = np.sin(2 * np.pi * 400.0 * t_cont)
fs_ex = 3200.0
t_samp = np.arange(0, 0.005 + 1e-9, 1.0 / fs_ex)
x_samp = np.sin(2 * np.pi * 400.0 * t_samp)
ax_sig.plot(t_cont * 1000, x_cont, color="#a0aec0", lw=2.2, label="Continuous x(t)")
ml, _, _ = ax_sig.stem(t_samp * 1000, x_samp, linefmt="#2b6cb0", markerfmt="o", basefmt="k-",
                       label=f"Sampled x[n] at fs={fs_ex:.0f} Hz (Ts={1000/fs_ex:.3f} ms)")
plt.setp(ml, color="#c53030", markersize=5.5)
ax_sig.set_xlabel("Time (ms)")
ax_sig.set_ylabel("Amplitude")
ax_sig.set_title("Time Discretization: x[n] = x(nTs)", fontweight="bold", fontsize=10.5)
ax_sig.legend(fontsize=8.5)
ax_sig.grid(alpha=0.25)

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 03–06: NYQUIST-SHANNON, ALIASING DERIVATION & NYQUIST BOUNDARY
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 03–06 — Nyquist–Shannon Condition, Aliasing Derivation, and Boundary Ambiguity

Under the ideal bandlimited assumption (no energy at or above $f_{\max}$), exact reconstruction is possible when:

$$f_s > 2 f_{\max}$$

Practical systems require a transition band below $f_s / 2$ because real anti-aliasing filters do not cut off instantaneously.

### Why Aliasing Occurs Mathematically (No Fourier Transform Needed!)
Consider two continuous sinusoids whose frequencies differ by an integer multiple $k \in \mathbb{Z}$ of the sampling rate $f_s$:

$$x_1(t) = \sin(2\pi f t), \qquad x_2(t) = \sin\!\left(2\pi(f + k f_s)t\right)$$

Sample $x_2(t)$ at $t = \frac{n}{f_s}$:

$$x_2[n] = \sin\!\left(2\pi(f + k f_s)\frac{n}{f_s}\right) = \sin\!\left(2\pi\frac{fn}{f_s} + 2\pi k n\right)$$

Because $k$ and $n$ are integers, $\sin(\theta + 2\pi k n) = \sin(\theta)$, so:

$$\boxed{x_2[n] = x_1[n]}$$

**Infinitely many continuous frequencies produce the exact same discrete samples!**

### General Folded Alias-Frequency Formula
For any frequency $f \ge 0$ sampled at $f_s$, its apparent folded frequency in $[0, f_s/2]$ is:

$$f_{\text{alias}} = \left|\left(f + \frac{f_s}{2}\right) \bmod f_s - \frac{f_s}{2}\right|$$

For example, $f = 7000\text{ Hz}$ sampled at $f_s = 10000\text{ Hz}$ gives $f_{\text{alias}} = 3000\text{ Hz}$ (with inverted sign/phase: $\sin(2\pi \cdot 7000 \cdot n/10000) = -\sin(2\pi \cdot 3000 \cdot n/10000)$).

### Ambiguity Exactly at the Nyquist Boundary ($f = f_s / 2$)
Consider $x(t) = \sin(2\pi f t + \phi)$ with $f = f_s/2$:

$$x[n] = \sin(\pi n + \phi)$$

- If $\phi = 0$: $x[n] = 0$ for **every** integer $n$ (a non-zero oscillation vanishes completely!).
- If $\phi = \pi/2$: $x[n] = (-1)^n$ (maximum oscillation!).

Thus $f = f_s/2$ cannot guarantee unambiguous reconstruction for arbitrary phase—which is why the theorem requires **strict** inequality $f_s > 2 f_{\max}$.
"""))

    cells.append(code(r"""
# Part 05 & 06: General Alias Formula, Nyquist Boundary Demo, Listening & Interactive Explorer
def folded_alias_freq(f_sig, fs):
    return abs(((f_sig + fs / 2.0) % fs) - fs / 2.0)

fig, (ax_al, ax_nyq) = plt.subplots(1, 2, figsize=(13, 3.8))

# Left: 7 kHz sampled at 10 kHz -> phase-inverted 3 kHz alias
t_b = np.linspace(0, 0.0012, 600)
ts_10k = np.arange(0, 0.0012 + 1e-9, 1.0 / 10000.0)
ax_al.plot(t_b * 1000, np.sin(2 * np.pi * 7000 * t_b), color="#a0aec0", lw=1.6, label="True 7000 Hz")
ax_al.plot(t_b * 1000, -np.sin(2 * np.pi * 3000 * t_b), color="#2b6cb0", ls="--", lw=2.0, label="Aliased 3000 Hz (phase-inverted)")
ax_al.scatter(ts_10k * 1000, np.sin(2 * np.pi * 7000 * ts_10k), color="#c53030", s=55, zorder=5, label="Samples at fs=10 kHz")
ax_al.set_title("7 kHz Sampled at 10 kHz -> f_alias = 3000 Hz", fontweight="bold")
ax_al.set_xlabel("Time (ms)")
ax_al.set_ylabel("Amplitude")
ax_al.legend(fontsize=8)

# Right: Nyquist Boundary f = fs/2 with phi=0 vs phi=pi/2
fs_n = 1000.0
f_n = 500.0
t_n = np.linspace(0, 0.006, 600)
ts_n = np.arange(0, 0.006 + 1e-9, 1.0 / fs_n)
ax_nyq.plot(t_n * 1000, np.sin(2 * np.pi * f_n * t_n), color="#cbd5e0", lw=2.0, label="f=fs/2, phi=0")
ax_nyq.scatter(ts_n * 1000, np.sin(2 * np.pi * f_n * ts_n), color="#1a202c", s=55, zorder=5, label="phi=0 samples: all 0!")
ax_nyq.plot(t_n * 1000, np.sin(2 * np.pi * f_n * t_n + np.pi/2), color="#90cdf4", lw=1.8, label="f=fs/2, phi=pi/2")
ax_nyq.scatter(ts_n * 1000, np.sin(2 * np.pi * f_n * ts_n + np.pi/2), color="#c53030", marker="s", s=45, zorder=5, label="phi=pi/2 samples: (-1)^n")
ax_nyq.set_title("Nyquist Boundary Ambiguity (f = fs/2 = 500 Hz)", fontweight="bold")
ax_nyq.set_xlabel("Time (ms)")
ax_nyq.legend(fontsize=7.5, loc="upper right")
plt.tight_layout()
plt.show()

# Listening Demo: 7 kHz true (fs=24 kHz) vs aliased 3 kHz (fs=10 kHz)
t_24 = np.arange(int(0.65 * 24000)) / 24000.0
t_10 = np.arange(int(0.65 * 10000)) / 10000.0
print("1) True 7,000 Hz tone (fs = 24,000 Hz):")
display(Audio(0.25 * np.sin(2 * np.pi * 7000 * t_24), rate=24000, normalize=False))
print("2) Exact same 7,000 Hz wave sampled at fs = 10,000 Hz -> heard as 3,000 Hz alias:")
display(Audio(0.25 * np.sin(2 * np.pi * 7000 * t_10), rate=10000, normalize=False))

# Improved Interactive Aliasing Explorer (original + aliased wave + phase slider)
def explore_aliasing_full(f_sig=7000, fs_sample=10000, phi_deg=0):
    phi = np.radians(phi_deg)
    nyq = fs_sample / 2.0
    f_al = folded_alias_freq(f_sig, fs_sample)
    t_f = np.linspace(0, 0.002, 800)
    ts = np.arange(0, 0.002 + 1e-9, 1.0 / fs_sample)
    y_true = np.sin(2 * np.pi * f_sig * t_f + phi)
    y_samp = np.sin(2 * np.pi * f_sig * ts + phi)

    # Fit alias wave with matching sign at samples
    k_fold = round(f_sig / fs_sample)
    sign_flip = -1.0 if (f_sig - k_fold * fs_sample) < 0 else 1.0
    y_alias = np.sin(2 * np.pi * sign_flip * f_al * t_f + phi)

    fig_i, ax_i = plt.subplots(figsize=(10, 3.0))
    ax_i.plot(t_f * 1000, y_true, color="#cbd5e0", lw=2.2, label=f"Original {f_sig} Hz")
    if f_sig >= nyq:
        ax_i.plot(t_f * 1000, y_alias, color="#2b6cb0", ls="--", lw=1.8, label=f"Apparent alias {f_al:.0f} Hz")
    ax_i.scatter(ts * 1000, y_samp, color="#c53030", s=45, zorder=5, label=f"Samples (fs={fs_sample} Hz)")
    status = "NYQUIST BOUNDARY (phase-dependent!)" if abs(f_sig - nyq) < 1e-6 else ("SAFE (f < fs/2)" if f_sig < nyq else f"ALIASED -> {f_al:.0f} Hz")
    ax_i.set_title(f"f={f_sig} Hz, fs={fs_sample} Hz (Nyquist={nyq:.0f} Hz), phi={phi_deg} deg | {status}", fontweight="bold")
    ax_i.set_xlabel("Time (ms)")
    ax_i.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

widgets.interact(
    explore_aliasing_full,
    f_sig=widgets.IntSlider(value=7000, min=500, max=12000, step=500, description="f_sig (Hz)"),
    fs_sample=widgets.IntSlider(value=10000, min=4000, max=24000, step=1000, description="fs (Hz)"),
    phi_deg=widgets.IntSlider(value=0, min=0, max=180, step=30, description="Phase (deg)"),
);
"""))

    # -------------------------------------------------------------------------
    # PART 07: SINC RECONSTRUCTION EXPERIMENT
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 07 — Ideal Sinc Reconstruction vs. Zero-Order Hold & Linear Interpolation

Digital audio is **not** meant to be reconstructed by connecting dots with straight lines!  
For a bandlimited signal sampled above Nyquist ($f_s > 2 f_{\max}$), ideal reconstruction uses the normalized **sinc** function:

$$\operatorname{sinc}(u) = \frac{\sin(\pi u)}{\pi u}, \qquad \operatorname{sinc}(0) = 1$$

$$x(t) = \sum_{n=-\infty}^{\infty} x[n]\,\operatorname{sinc}\!\left(\frac{t - n T_s}{T_s}\right)$$

*(In Lecture 08, we will prove why sinc interpolation corresponds to an ideal low-pass filter in the frequency domain.)*  
Below, we compare **Zero-Order Hold**, **Linear Interpolation**, and **Truncated Sinc Interpolation** on a bandlimited signal sampled safely above Nyquist (`400 Hz` at `fs = 1,600 Hz`, Nyquist `= 800 Hz`).
"""))

    cells.append(code(r"""
# Part 07 Experiment: ZOH vs Linear vs Truncated Sinc Reconstruction
f_test = 400.0
fs_rec = 1600.0
Ts_rec = 1.0 / fs_rec
t_eval = np.linspace(0.005, 0.015, 600)
x_true = np.sin(2 * np.pi * f_test * t_eval) + 0.4 * np.cos(2 * np.pi * 600.0 * t_eval)

n_all = np.arange(-20, 60)
t_n = n_all * Ts_rec
x_n = np.sin(2 * np.pi * f_test * t_n) + 0.4 * np.cos(2 * np.pi * 600.0 * t_n)

# 1) Zero-Order Hold
idx_zoh = np.clip(np.floor(t_eval / Ts_rec).astype(int) - n_all[0], 0, len(x_n) - 1)
x_zoh = x_n[idx_zoh]

# 2) Linear Interpolation
x_lin = np.interp(t_eval, t_n, x_n)

# 3) Truncated Sinc Interpolation (np.sinc(u) computes sin(pi*u)/(pi*u))
u_mat = (t_eval[:, None] - t_n[None, :]) / Ts_rec
x_sinc = np.sum(x_n[None, :] * np.sinc(u_mat), axis=1)

fig, (ax_r, ax_e) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
mask_vis = (t_n >= 0.005) & (t_n <= 0.015)
ax_r.plot(t_eval * 1000, x_true, color="#1a202c", lw=2.3, label="True bandlimited x(t)")
ax_r.step(t_eval * 1000, x_zoh, where="post", color="#dd6b20", lw=1.3, label="Zero-Order Hold")
ax_r.plot(t_eval * 1000, x_lin, color="#2b6cb0", ls="--", lw=1.5, label="Linear Interpolation")
ax_r.plot(t_eval * 1000, x_sinc, color="#2f855a", ls=":", lw=2.3, label="Truncated Sinc Interpolation")
ax_r.scatter(t_n[mask_vis] * 1000, x_n[mask_vis], color="#c53030", s=45, zorder=5, label="Samples x[n]")
ax_r.set_title("Bandlimited Reconstruction: ZOH vs. Linear vs. Truncated Sinc", fontweight="bold")
ax_r.set_ylabel("Amplitude")
ax_r.legend(fontsize=8, ncol=2)

for lbl, x_hat, col in [("ZOH", x_zoh, "#dd6b20"), ("Linear", x_lin, "#2b6cb0"), ("Truncated Sinc", x_sinc, "#2f855a")]:
    rmse = np.sqrt(np.mean((x_hat - x_true) ** 2))
    ax_e.plot(t_eval * 1000, x_hat - x_true, color=col, lw=1.4, label=f"{lbl} error (RMSE={rmse:.4f})")
ax_e.set_title("Reconstruction Error: x_hat(t) - x(t)", fontweight="bold", fontsize=10)
ax_e.set_xlabel("Time (ms)")
ax_e.set_ylabel("Error")
ax_e.legend(fontsize=8)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 08–11: QUANTIZATION, SQNR DERIVATION, EMPIRICAL VS THEORY & CLIPPING
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 08–11 — Quantization Derivation, Empirical vs. Theoretical SQNR, and Clipping

### First-Principles Derivation of $\mathrm{SQNR} \approx 6.02 b + 1.76\text{ dB}$
1. **Quantization Error Variance:** Assume uniform quantization step $\Delta = \frac{x_{\max} - x_{\min}}{2^b}$ and error $e \sim U(-\Delta/2, \Delta/2)$ (requires no clipping, small $\Delta$, and error uncorrelated with signal):
   $$\sigma_q^2 = \frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2} e^2\,de = \boxed{\frac{\Delta^2}{12}}$$
2. **Full-Scale Sinusoid Power:** For $x(t) = A\sin(2\pi f t)$ spanning $[-A, A]$:
   $$P_s = \frac{A^2}{2}, \qquad \Delta = \frac{2A}{2^b} \implies \sigma_q^2 = \frac{(2A/2^b)^2}{12} = \frac{A^2}{3 \cdot 2^{2b}}$$
3. **SQNR in Decibels:**
   $$\mathrm{SQNR} = 10\log_{10}\!\left(\frac{P_s}{\sigma_q^2}\right) = 10\log_{10}\!\left(\frac{3}{2}\,2^{2b}\right) = \boxed{6.02\,b + 1.76\text{ dB}}$$

### Why Real Speech / Mixtures Differ from Ideal Full-Scale Sine SQNR
In our experiments below, we simulate effective quantization precision in floating-point (rather than writing native 2-bit/4-bit files) across **two distinct signals**:
1. **Full-scale unit sinusoid** ($x_{\text{rms}} = 1/\sqrt{2} \approx 0.7071$) $\rightarrow$ matches $6.02 b + 1.76\text{ dB}$ closely!
2. **Harmonic vowel-like mixture** ($x_{\text{rms}} \approx 0.4076$) $\rightarrow$ lower signal power yields $\approx 4.8\text{ dB}$ lower SQNR than full-scale sine, illustrating why experimental conditions must match theoretical assumptions!

### Saturation / Hard Clipping
If signal amplitude exceeds $[-1.0, +1.0]$, peaks are flattened irreversibly. **Reducing the gain of an already-clipped signal afterwards cannot restore the lost waveform peaks.**
"""))

    cells.append(code(r"""
# Part 08-11: Full-Scale Sine vs Harmonic Mixture SQNR + Error Distribution + Dynamic Clipping Lab
def uniform_quantize(x, bits, x_min=-1.0, x_max=1.0):
    levels = 2 ** bits
    delta = (x_max - x_min) / levels
    x_clipped = np.clip(x, x_min, x_max - 1e-12)
    idx = np.floor((x_clipped - x_min) / delta)
    return x_min + (idx + 0.5) * delta, delta

sr_q = 16000
t_q = np.arange(int(0.8 * sr_q)) / sr_q
sig_sine = np.sin(2 * np.pi * 220.0 * t_q)  # full-scale sinusoid (rms = 0.7071)
sig_harm = 0.85 * (0.6 * np.sin(2 * np.pi * 220 * t_q) + 0.3 * np.sin(2 * np.pi * 660 * t_q) + 0.1 * np.sin(2 * np.pi * 1320 * t_q))

print(f"Full-scale sine RMS = {np.sqrt(np.mean(sig_sine**2)):.4f} | Harmonic mixture RMS = {np.sqrt(np.mean(sig_harm**2)):.4f}")
print(f"{'Bits':>4} | {'Theory Sine':>12} | {'Emp Sine':>10} | {'Emp Mixture':>12}")
print("-" * 48)
for b in [16, 8, 4, 2]:
    xs, _ = uniform_quantize(sig_sine, b)
    xh, _ = uniform_quantize(sig_harm, b)
    sqnr_s = 10.0 * np.log10(np.mean(sig_sine**2) / (np.mean((xs - sig_sine)**2) + 1e-15))
    sqnr_h = 10.0 * np.log10(np.mean(sig_harm**2) / (np.mean((xh - sig_harm)**2) + 1e-15))
    print(f"{b:4d} | {6.02*b+1.76:9.2f} dB | {sqnr_s:7.2f} dB | {sqnr_h:9.2f} dB")

# Plot quantization error waveform + distribution (4-bit harmonic mixture) + dynamic clipping
xq4, d4 = uniform_quantize(sig_harm, 4)
err4 = xq4 - sig_harm
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
axes[0].plot(t_q[:160] * 1000, err4[:160], color="#805ad5", lw=1.2)
axes[0].set_title("4-bit Quantization Error e[n]", fontweight="bold", fontsize=10)
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Error")

axes[1].hist(err4, bins=25, density=True, color="#805ad5", alpha=0.75, edgecolor="white")
axes[1].axhline(1.0 / d4, color="#1a202c", ls="--", lw=1.5, label="Ideal Uniform 1/Delta")
axes[1].set_title("Error Distribution vs. Uniform Model", fontweight="bold", fontsize=10)
axes[1].set_xlabel("Error e")
axes[1].legend(fontsize=8)

# Dynamic Clipping Calculation (NO hardcoded peak!)
sig_hot = 1.8 * sig_harm
orig_peak = float(np.max(np.abs(sig_harm)))
hot_peak = float(np.max(np.abs(sig_hot)))
clip_frac = float(np.mean(np.abs(sig_hot) > 1.0))
sig_clipped = np.clip(sig_hot, -1.0, 1.0)
axes[2].plot(t_q[:160] * 1000, sig_hot[:160], color="#a0aec0", ls="--", lw=1.5, label=f"Unclipped hot (peak={hot_peak:.4f})")
axes[2].plot(t_q[:160] * 1000, sig_clipped[:160], color="#c53030", lw=1.8, label=f"Hard-clipped ({100*clip_frac:.1f}% > 1.0)")
axes[2].set_title("Dynamic Clipping Audit", fontweight="bold", fontsize=10)
axes[2].set_xlabel("Time (ms)")
axes[2].legend(fontsize=7.8)
plt.tight_layout()
plt.show()
print(f"Computed peaks -> Original: {orig_peak:.4f} | Amplified (1.8x): {hot_peak:.4f} | Exceeding full scale: {100*clip_frac:.2f}%")

print("\nListening Demo — Quantization Reference (Original -> 16 -> 8 -> 4 -> 2 bit, normalize=False):")
display(Audio(0.35 * sig_harm, rate=sr_q, normalize=False))
for b in [16, 8, 4, 2]:
    xh, _ = uniform_quantize(sig_harm, b)
    display(Audio(0.35 * xh, rate=sr_q, normalize=False))

print("Listening Demo — Original vs. Hard-Clipped vs. Scaled-Down Clipped (information stays lost!):")
display(Audio(0.35 * sig_harm, rate=sr_q, normalize=False))
display(Audio(0.35 * sig_clipped, rate=sr_q, normalize=False))
display(Audio(0.175 * sig_clipped, rate=sr_q, normalize=False))

def interactive_clipping(gain=1.8):
    hot = gain * sig_harm
    pk = float(np.max(np.abs(hot)))
    frac = float(np.mean(np.abs(hot) > 1.0))
    cl = np.clip(hot, -1.0, 1.0)
    fig_c, ax_c = plt.subplots(figsize=(9.5, 2.5))
    ax_c.plot(t_q[:160] * 1000, hot[:160], color="#a0aec0", ls="--", lw=1.4, label=f"Pre-clip peak={pk:.3f}")
    ax_c.plot(t_q[:160] * 1000, cl[:160], color="#c53030", lw=1.7, label=f"Clipped={100*frac:.1f}%")
    ax_c.set_ylim(-1.6, 1.6)
    ax_c.set_title(f"Gain={gain:.2f}x | Peak={pk:.3f} | Saturated={100*frac:.2f}%", fontweight="bold")
    ax_c.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

widgets.interact(interactive_clipping, gain=widgets.FloatSlider(value=1.8, min=0.5, max=3.0, step=0.25, description="Gain"));
"""))

    # -------------------------------------------------------------------------
    # PART 12–15: AUDIO FORMATS, REAL SPEECH LOSS, KASHMIRI AUDIT & RESEARCH ACTIVITY 07
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 12–15 — Audio Formats, Real Kashmiri Information Loss & Corpus Audit

### Containers vs. Sample Representations vs. Codecs
- **Container:** `WAV`, `Ogg`, `Matroska` (`.wav` commonly holds PCM, but can hold other encodings!).
- **Sample representation:** `PCM_16`, `PCM_24`, `float32`.
- **Compression:** Uncompressed `PCM`, lossless `FLAC` (compression ratio depends on the signal), lossy `MP3` / `Opus`.
- **Uncompressed PCM payload formula** (excluding container headers/metadata):
  $$\text{Payload bytes} = f_s \times T \times C \times \frac{b}{8}$$
- **Upcasting caveat:** Converting `16-bit` audio into `24-bit` WAV increases storage without recovering lost precision.

Below we run **three real Kashmiri investigations** on verified non-test data:
1. **Format & Codec Comparison** (`WAV PCM16` vs `FLAC` bit-exact verification vs `WAV PCM24` vs `OGG` lossy).
2. **Real Speech Information-Loss Lab (`EDU-001`):** Clean `16 kHz` vs. properly anti-aliased `8 kHz` (`resample_poly`) vs. deliberately aliased `8 kHz` (`[::2]`) vs. `4-bit` quantized vs. hard-clipped speech.
3. **Research Activity 07 Audit & Export:** Per-channel peak inspection before downmixing, validated PCM subtype mapping, `KiB` units, potential saturation fraction, CSV/JSONL export, plus a corpus-level summary from `val.jsonl` (`945` dev utterances—not sealed test!).
"""))

    cells.append(code(r"""
# Part 12-15: Real Kashmiri Format Comparison, Information-Loss Lab & Validated Corpus Audit
SUBTYPE_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}

if REPO_ROOT is not None and MANIFEST_PATH.exists() and HAS_SOUNDFILE:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    sample_by_id = {s["sample_id"]: s for s in samples}

    # 1) Practical Format Comparison on EDU-001
    s_ref = sample_by_id["EDU-001"]
    p_ref = REPO_ROOT / s_ref["audio_path"]
    y_ref_int, sr_ref = sf.read(p_ref, dtype="int16")
    y_ref_f, _ = sf.read(p_ref, dtype="float32")
    with tempfile.TemporaryDirectory() as tmpd:
        tmpd = Path(tmpd)
        f_wav16 = tmpd / "test16.wav"
        f_wav24 = tmpd / "test24.wav"
        f_flac = tmpd / "test.flac"
        f_ogg = tmpd / "test.ogg"
        sf.write(f_wav16, y_ref_int, sr_ref, subtype="PCM_16")
        sf.write(f_wav24, y_ref_int, sr_ref, subtype="PCM_24")
        sf.write(f_flac, y_ref_int, sr_ref, format="FLAC", subtype="PCM_16")
        sf.write(f_ogg, y_ref_f, sr_ref, format="OGG")
        y_flac_dec, _ = sf.read(f_flac, dtype="int16")
        y_ogg_dec, _ = sf.read(f_ogg, dtype="float32")
        n_min = min(len(y_ref_f), len(y_ogg_dec))
        ogg_rmse = float(np.sqrt(np.mean((y_ref_f[:n_min] - y_ogg_dec[:n_min]) ** 2)))
        print("=== 1) Format & Codec Verification on EDU-001 ===")
        print(f"  WAV PCM_16 : {f_wav16.stat().st_size:>8} bytes")
        print(f"  WAV PCM_24 : {f_wav24.stat().st_size:>8} bytes (larger, zero new information over 16-bit!)")
        print(f"  FLAC       : {f_flac.stat().st_size:>8} bytes | Bit-exact lossless? {np.array_equal(y_ref_int, y_flac_dec)}")
        print(f"  OGG (lossy): {f_ogg.stat().st_size:>8} bytes | Waveform RMSE vs PCM16 = {ogg_rmse:.5f}")

    # 2) Real Kashmiri Speech Information-Loss Experiment (EDU-001)
    y_ks = y_ref_f / (np.max(np.abs(y_ref_f)) + 1e-9) * 0.45
    y_ds_good = signal.resample_poly(y_ks, up=1, down=2)   # anti-aliased 8 kHz (math in L11)
    y_ds_alias = y_ks[::2]                                 # deliberately aliased 8 kHz
    y_ks_4bit, _ = uniform_quantize(y_ks, 4)
    y_ks_clip = np.clip(y_ks * 3.5, -0.45, 0.45)

    print("\n=== 2) Real Kashmiri Information-Loss Listening Lab (EDU-001, normalize=False) ===")
    for lbl, sig_l, sr_l in [
        ("Reference (16 kHz)", y_ks, 16000),
        ("Anti-aliased 8 kHz (reduced bandwidth)", y_ds_good, 8000),
        ("Deliberately undersampled 8 kHz (aliased)", y_ds_alias, 8000),
        ("4-bit effective quantization", y_ks_4bit, 16000),
        ("Clipped speech", y_ks_clip, 16000),
    ]:
        print(f"  {lbl}:")
        display(Audio(sig_l, rate=sr_l, normalize=False))

    # 3) Validated Teaching Audit (Research Activity 07) + Export
    print("\n=== 3) Research Activity 07: Teaching Sample Audit (Educational Pilot) ===")
    audit_rows = []
    print(f"{'ID':<8} {'Source':<20} {'fs':>6} {'Ch':>2} {'Subtype':<8} {'Dur(s)':>6} {'FileKiB':>8} {'PCM_KiB':>8} {'Peak':>7} {'Sat%':>6}")
    print("-" * 92)
    for sid, s in sample_by_id.items():
        p = REPO_ROOT / s["audio_path"]
        try:
            info = sf.info(p)
            y_2d, sr = sf.read(p, dtype="float32", always_2d=True)
            ch_peaks = np.max(np.abs(y_2d), axis=0)
            peak = float(np.max(ch_peaks))
            sat_frac = float(np.mean(np.abs(y_2d) >= 0.999))
            y_mono = y_2d.mean(axis=1)
            rms = float(np.sqrt(np.mean(y_mono ** 2)))
            dc = float(np.mean(y_mono))
            bits = SUBTYPE_BITS.get(info.subtype)
            pcm_kib = (info.samplerate * info.duration * info.channels * (bits / 8.0)) / 1024.0 if bits else None
            file_kib = p.stat().st_size / 1024.0
            q_flag = "POTENTIAL_SATURATION" if sat_frac > 0 else "OK"
            row = {
                "sample_id": sid, "dataset_source": s["source"], "sample_rate_hz": info.samplerate,
                "channels": info.channels, "format": info.format, "subtype": info.subtype,
                "duration_seconds": round(info.duration, 4), "frames": info.frames,
                "actual_file_bytes": p.stat().st_size, "peak_amplitude": round(peak, 5),
                "rms_amplitude": round(rms, 5), "dc_offset": round(dc, 6),
                "saturation_fraction": round(sat_frac, 6), "quality_flag": q_flag,
                "observations": "Audited via Lecture 07 pipeline", "hypothesis": "22.05 kHz Bolbosh behavior deferred to L11",
            }
            audit_rows.append(row)
            print(f"{sid:<8} {s['source']:<20} {info.samplerate:>6} {info.channels:>2} {info.subtype:<8} {info.duration:>6.2f} {file_kib:>8.1f} {pcm_kib:>8.1f} {peak:>7.4f} {100*sat_frac:>5.2f}%")
        except Exception as exc:
            print(f"{sid:<8} ERROR: {exc}")

    out_dir = REPO_ROOT / "teaching" / "modules" / "module_03_digital_speech_and_signal_processing" / "lecture_07_digital_audio_sampling_and_quantization" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "lecture_07_audio_audit.csv"
    jsonl_out = out_dir / "lecture_07_audio_audit.jsonl"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)
    with open(jsonl_out, "w", encoding="utf-8") as f:
        for r in audit_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nExported Research Activity 07 records -> {csv_out.relative_to(REPO_ROOT)} & {jsonl_out.relative_to(REPO_ROOT)}")

    # 4) Corpus-level Dev Manifest Inventory (val.jsonl - non-sealed)
    if VAL_MANIFEST_PATH.exists():
        val_recs = [json.loads(line) for line in VAL_MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        sr_counts = Counter(r.get("sample_rate") for r in val_recs)
        dur_by_sr = {}
        for r in val_recs:
            sr_k = r.get("sample_rate")
            dur_by_sr[sr_k] = dur_by_sr.get(sr_k, 0.0) + float(r.get("duration", 0.0))
        print(f"\n=== 4) Validation Split Corpus Inventory (val.jsonl, N={len(val_recs)} utterances) ===")
        for sr_k, cnt in sorted(sr_counts.items()):
            print(f"  sample_rate={sr_k} Hz : {cnt:4d} recordings | total duration = {dur_by_sr[sr_k]/60.0:.1f} min")
else:
    print("Repository manifest unavailable; skipping Kashmiri corpus lab.")
"""))

    # -------------------------------------------------------------------------
    # CLOSING, EXERCISES, QUIZ & INSTRUCTOR GUIDE
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Summary, Exercises, Quiz & Transition to Lecture 08

### Closing Question
A digital waveform is a sequence of numbers $x[0], x[1], \dots, x[N-1]$.  
**How can we mathematically discover the acoustic frequencies hidden inside those numbers?**  
That is the subject of **Lecture 08: Fourier Analysis and Frequency Representation**.

---

### Exercises
1. **Mathematical Aliasing Proof:** Show directly that $x_1(t)=\sin(2\pi f t)$ and $x_2(t)=\sin(2\pi(f + 2 f_s)t)$ yield identical samples $x_1[n] = x_2[n]$ when sampled at $t = n/f_s$.
2. **Folded Alias Formula:** Use $f_{\text{alias}} = \left|\left(f + \frac{f_s}{2}\right)\bmod f_s - \frac{f_s}{2}\right|$ to find the alias frequency when $f = 13,500\text{ Hz}$ is sampled at $f_s = 10,000\text{ Hz}$.
3. **SQNR Discrepancy:** Why did our `4-bit` harmonic mixture yield $\approx 20.8\text{ dB}$ SQNR while the ideal full-scale sine formula gives $\approx 25.8\text{ dB}$?

### Concept Check Quiz
1. Which statement about sampling exactly at the Nyquist boundary $f = f_s/2$ is true?  
   A) Reconstruction is always exact  B) Phase $\phi = 0$ produces all-zero samples $x[n]=0$  C) SQNR doubles  D) Quantization noise vanishes
2. Why does the ideal full-scale sine SQNR increase by $6.02\text{ dB}$ per bit?  
   A) Doubling levels halves $\Delta$ and quarters $\sigma_q^2 = \Delta^2/12$  B) Sampling rate doubles  C) Anti-aliasing filters sharpen  D) FLAC compression improves
3. Which statement accurately describes `.wav` and `.flac` files?  
   A) `.wav` always means 16-bit PCM  B) Converting 16-bit WAV to 24-bit WAV recovers lost detail  C) FLAC is lossless and decodes bit-for-bit identically to its PCM source  D) Lossy Ogg preserves exact sample values
4. If an audio recording is hard-clipped during ADC capture, reducing its gain by $0.5\times$ later:  
   A) Restores the original peaks  B) Leaves the flattened peak distortion irreversible  C) Doubles the sampling rate  D) Eliminates quantization noise
5. Which factor explains why `EDU-001` (`peak=0.0613`) vs `EDU-004` (`peak=0.9731`) cannot be interpreted directly as physical speaker loudness in Pascals?  
   A) Both files are stereo  B) Digital amplitudes depend on uncalibrated microphone, preamp, and recording-chain gain  C) `EDU-001` is 24-bit  D) `EDU-004` is 22.05 kHz

<details>
<summary><strong>Click to reveal Worked Solutions &amp; Quiz Key</strong></summary>

- **Ex. 1:** $x_2[n] = \sin\!\left(2\pi(f + 2f_s)\frac{n}{f_s}\right) = \sin\!\left(2\pi\frac{fn}{f_s} + 4\pi n\right) = \sin\!\left(2\pi\frac{fn}{f_s}\right) = x_1[n]$.
- **Ex. 2:** $((13500 + 5000)\bmod 10000) - 5000 = 8500 - 5000 = 3500\text{ Hz}$.
- **Ex. 3:** The harmonic mixture has $x_{\text{rms}} \approx 0.4076$ vs. full-scale sine $1/\sqrt{2} \approx 0.7071$, reducing signal power by $\approx 4.8\text{ dB}$.
- **Quiz Key:** 1: **B**, 2: **A**, 3: **C**, 4: **B**, 5: **B**.

</details>

---

<details>
<summary><strong>Instructor Delivery Guide (90-Minute Session + Practical Lab)</strong></summary>

1. **00–15 min (Parts 01–02):** Acquisition chain, calibration caveat, sampling vs. quantization vs. encoding.
2. **15–40 min (Parts 03–07):** Aliasing derivation, $f=f_s/2$ phase demo, `7 kHz -> 3 kHz` listening, and ZOH/linear/sinc reconstruction.
3. **40–65 min (Parts 08–11):** SQNR derivation, full-scale sine vs. mixture SQNR, quantization & dynamic clipping demos.
4. **65–85 min (Parts 12–15):** Format verification (`FLAC` bit-exactness), real Kashmiri information-loss listening, and Research Activity 07 audit + `val.jsonl` summary.
5. **85–90 min:** Closing question transitioning to Lecture 08 (Fourier Analysis).

</details>
"""))

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    return nb


def main():
    MOD_DIR.mkdir(parents=True, exist_ok=True)
    (MOD_DIR / "README.md").write_text(MOD_README, encoding="utf-8")
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with open(OUT_NB, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {len(nb['cells'])} cells to {OUT_NB}")


if __name__ == "__main__":
    main()
