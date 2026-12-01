#!/usr/bin/env python3
"""Builder script for Lecture 08: Fourier Analysis and Frequency Representation.

Generates:
  teaching/modules/module_03_digital_speech_and_signal_processing/lecture_08_fourier_analysis_and_frequency_representation/lecture_08.ipynb
"""

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_DIR = REPO_ROOT / "teaching" / "modules" / "module_03_digital_speech_and_signal_processing"
OUT_NB = MOD_DIR / "lecture_08_fourier_analysis_and_frequency_representation" / "lecture_08.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook():
    cells = []

    # -------------------------------------------------------------------------
    # HEADER & LEARNING OBJECTIVES
    # -------------------------------------------------------------------------
    cells.append(md(r"""
# Lecture 08: Fourier Analysis and Frequency Representation

**Module 03 — Digital Speech and Signal Processing**  
**Central Question:** *How can we mathematically discover the individual frequency components hidden inside a complex speech signal?*  
**Prerequisites:** Module 02 (harmonics, formants, source–filter theory) and [Lecture 07: Digital Audio, Sampling and Quantization](../lecture_07_digital_audio_sampling_and_quantization/lecture_07.ipynb).  
**Strictly Deferred:** Short-Time Fourier Transform & spectrograms (Lecture 09), Mel filterbanks & MFCCs (Lecture 10), and digital filtering / resampling design (Lecture 11).

---

### Learning Objectives
By the end of this lecture and Practical Lab 08, you will be able to:
1. **Explain Fourier analysis as the inverse of superposition**, decomposing a complex waveform into oscillatory basis functions via inner-product projection.
2. **Use complex exponentials** ($e^{j\theta} = \cos\theta + j\sin\theta$) to represent oscillation magnitude and phase compactly.
3. **Derive and compute Fourier Series coefficients** $c_k$ for periodic waveforms and observe approximation error and the **Gibbs phenomenon**.
4. **Implement the Discrete Fourier Transform (DFT)** via direct projection, Python loops, and matrix multiplication, verify equivalence with `np.fft.fft`, and compare $O(N^2)$ vs. $O(N \log N)$ scaling.
5. **Distinguish frequency-bin spacing** ($\Delta f = f_s/N$) from **true frequency resolving power** (observation duration and windowing).
6. **Analyze magnitude vs. phase spectra** on synthetic source–filter speech and verified **Kashmiri speech recordings**.
"""))

    # -------------------------------------------------------------------------
    # SETUP CELL
    # -------------------------------------------------------------------------
    cells.append(code(r"""
# Environment & optional repository setup
from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from scipy import signal
from IPython.display import Audio, display, HTML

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

# Shared Source-Filter synthesizer from Lecture 05
def synthesize_source_filter(
    formants_hz=(500.0, 1500.0, 2500.0),
    bandwidths_hz=(70.0, 100.0, 140.0),
    f0_hz=130.0,
    duration_s=0.60,
    sr=16000,
    excitation="periodic",
    radiation=True,
    seed=42,
):
    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples) / sr
    if excitation == "periodic":
        src = np.zeros(n_samples, dtype=np.float64)
        for k in range(1, int((sr * 0.45) // f0_hz) + 1):
            src += (1.0 / (k ** 2)) * np.sin(2.0 * np.pi * k * f0_hz * t)
    elif excitation == "whisper":
        src = np.random.default_rng(seed).standard_normal(n_samples)
    else:
        raise ValueError("excitation must be 'periodic' or 'whisper'")

    y = src.copy()
    for f_k, bw_k in zip(formants_hz, bandwidths_hz):
        r = np.exp(-np.pi * bw_k / sr)
        w = 2.0 * np.pi * f_k / sr
        a = np.array([1.0, -2.0 * r * np.cos(w), r ** 2])
        b = np.array([1.0 - 2.0 * r * np.cos(w) + r ** 2])
        y = signal.lfilter(b, a, y)
    if radiation:
        y = np.diff(y, prepend=y[0])
    fade_n = int(0.012 * sr)
    win = np.ones(n_samples)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
    win[:fade_n] = ramp
    win[-fade_n:] = ramp[::-1]
    y = y * win
    peak = np.max(np.abs(y))
    return t, 0.38 * (y / peak) if peak > 0 else y

print(f"Setup ready | Repo found: {REPO_ROOT is not None} | soundfile: {HAS_SOUNDFILE}")
"""))

    # -------------------------------------------------------------------------
    # PART 1: FROM SOUND CONSTRUCTION TO SOUND DECOMPOSITION
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 1 — From Sound Construction to Sound Decomposition

In Lecture 04, we built complex waves by **superposition**:

$$x(t) = \sum_{k=1}^{K} A_k \sin(2\pi f_k t + \phi_k)$$

```text
Lecture 04 (Superposition):    Simple Waves  --->  Complex Signal
Lecture 08 (Fourier Analysis): Complex Signal ---> Individual Frequency Components
```

Listen to and inspect the **mystery waveform** below. Can you tell—just by looking at the time-domain plot—which frequencies generated it? *(We will crack it open mathematically in Part 6!)*
"""))

    cells.append(code(r"""
# Part 1: Mystery Complex Waveform (frequencies hidden until Part 6 DFT!)
sr_m = 16000
t_m = np.arange(int(0.8 * sr_m)) / sr_m
_hidden_freqs = [(210.0, 0.45, 0.2), (570.0, 0.30, 1.1), (1140.0, 0.20, 0.0), (2180.0, 0.12, 2.0)]
x_mystery = sum(a * np.sin(2 * np.pi * f * t_m + ph) for f, a, ph in _hidden_freqs)
x_mystery = 0.35 * x_mystery / np.max(np.abs(x_mystery))

fig, ax = plt.subplots(figsize=(10.5, 3.0))
ax.plot(t_m[:400] * 1000, x_mystery[:400], color="#2b6cb0", lw=1.6)
ax.set_title("Mystery Waveform: Which Individual Frequencies Are Hidden Inside?", fontweight="bold")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Amplitude")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()

display(Audio(x_mystery, rate=sr_m, normalize=False))
"""))

    # -------------------------------------------------------------------------
    # PART 2: MATHEMATICAL PREREQUISITES (COMPLEX EXPONENTIALS & ANIMATION)
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 2 — Mathematical Prerequisites: Complex Exponentials & Euler's Formula

Why do signal analysts use complex numbers ($j = \sqrt{-1}$)? Because a single complex number $z = a + jb$ encodes **both amplitude and phase** as a 2D vector with magnitude $|z| = \sqrt{a^2 + b^2}$ and angle $\theta = \operatorname{atan2}(b, a)$.

By **Euler's formula**:

$$e^{j\theta} = \cos\theta + j\sin\theta$$

Replacing $\theta$ with $2\pi f t$ produces a **rotating unit vector** in the complex plane whose real and imaginary projections are pure cosine and sine oscillations:

$$e^{j 2\pi f t} = \cos(2\pi f t) + j\sin(2\pi f t)$$

Instead of juggling separate $\cos$ and $\sin$ identities for phase shifts, multiplying by $e^{j\phi}$ simply rotates the phasor by $\phi$! Watch the animation below.
"""))

    cells.append(code(r"""
# Part 2: Animated Rotating Complex Exponential e^{j 2 pi f t}
fig_e, (ax_c, ax_p) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.0, 1.5]})
thetas = np.linspace(0, 2 * np.pi, 40, endpoint=False)
cos_vals = np.cos(thetas)
sin_vals = np.sin(thetas)

def anim_euler(i):
    th = thetas[i]
    x_val, y_val = np.cos(th), np.sin(th)

    ax_c.clear()
    circ = plt.Circle((0, 0), 1.0, fill=False, color="#cbd5e0", lw=1.8)
    ax_c.add_patch(circ)
    ax_c.axhline(0, color="#edf2f7", lw=1)
    ax_c.axvline(0, color="#edf2f7", lw=1)
    ax_c.annotate("", xy=(x_val, y_val), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.4, color="#2b6cb0"))
    ax_c.plot([x_val, x_val], [0, y_val], ls="--", color="#c53030", lw=1.2)
    ax_c.plot([0, x_val], [y_val, y_val], ls=":", color="#2f855a", lw=1.2)
    ax_c.set_xlim(-1.3, 1.3)
    ax_c.set_ylim(-1.3, 1.3)
    ax_c.set_aspect("equal")
    ax_c.set_xlabel("Real: cos(theta)")
    ax_c.set_ylabel("Imag: sin(theta)")
    ax_c.set_title(f"Rotating Phasor (theta={np.degrees(th):3.0f} deg)", fontweight="bold", fontsize=10)

    ax_p.clear()
    ax_p.plot(np.degrees(thetas), cos_vals, color="#2f855a", alpha=0.35, lw=1.5)
    ax_p.plot(np.degrees(thetas), sin_vals, color="#c53030", alpha=0.35, lw=1.5)
    ax_p.plot(np.degrees(thetas[:i+1]), cos_vals[:i+1], color="#2f855a", lw=2.2, label="Re{e^jθ} = cos(θ)")
    ax_p.plot(np.degrees(thetas[:i+1]), sin_vals[:i+1], color="#c53030", lw=2.2, label="Im{e^jθ} = sin(θ)")
    ax_p.scatter([np.degrees(th), np.degrees(th)], [x_val, y_val], color=["#2f855a", "#c53030"], s=45, zorder=5)
    ax_p.set_xlim(0, 360)
    ax_p.set_ylim(-1.25, 1.25)
    ax_p.set_xlabel("Phase theta = 2*pi*f*t (degrees)")
    ax_p.set_title("Real & Imaginary Projections", fontweight="bold", fontsize=10)
    ax_p.legend(loc="upper right", fontsize=8)

ani_e = animation.FuncAnimation(fig_e, anim_euler, frames=len(thetas), interval=85)
plt.close(fig_e)
display(HTML(ani_e.to_jshtml()))
"""))

    # -------------------------------------------------------------------------
    # PART 3: ORTHOGONALITY AND SIGNAL PROJECTION
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 3 — Orthogonality and Signal Projection

How do we test whether a signal $x(t)$ contains a probe frequency $f$? We compute the **inner product** (signal projection):

$$\langle x, y \rangle = \int x(t)\,y^*(t)\,dt$$

When $x(t) = \sin(2\pi f_1 t)$ and $y(t) = \sin(2\pi f_2 t)$ over an integer number of periods $T$:
- If $f_1 = f_2$, the product $x(t)y(t) = \sin^2(2\pi f_1 t) \ge 0$ everywhere $\implies$ **strictly positive integral**!
- If $f_1 \neq f_2$ (distinct harmonics), positive and negative lobes cancel **exactly** $\implies \langle x, y \rangle = 0$ (**orthogonality**)!

This inner-product projection is the entire secret behind Fourier analysis.
"""))

    cells.append(code(r"""
# Part 3 Visual: Orthogonality via Signal Projection
t_o = np.linspace(0, 1.0, 1000, endpoint=False)
x_sig = np.sin(2 * np.pi * 3.0 * t_o)
probe_match = np.sin(2 * np.pi * 3.0 * t_o)
probe_ortho = np.sin(2 * np.pi * 5.0 * t_o)

prod_match = x_sig * probe_match
prod_ortho = x_sig * probe_ortho

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 3.4), sharey=True)
ax1.fill_between(t_o, 0, prod_match, color="#2f855a", alpha=0.35)
ax1.plot(t_o, prod_match, color="#276749", lw=1.6)
ax1.set_title(f"Matched (3 Hz vs 3 Hz): Integral = {np.trapezoid(prod_match, t_o):.3f} (> 0)", fontweight="bold", fontsize=10)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("x(t) * probe(t)")

ax2.fill_between(t_o, 0, prod_ortho, where=(prod_ortho >= 0), color="#2b6cb0", alpha=0.35, label="Positive")
ax2.fill_between(t_o, 0, prod_ortho, where=(prod_ortho < 0), color="#c53030", alpha=0.35, label="Negative")
ax2.plot(t_o, prod_ortho, color="#2d3748", lw=1.3)
ax2.set_title(f"Orthogonal (3 Hz vs 5 Hz): Integral = {np.trapezoid(prod_ortho, t_o):.4f} (Cancels!)", fontweight="bold", fontsize=10)
ax2.set_xlabel("Time (s)")
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 4: FOURIER SERIES & PROGRESSIVE HARMONIC RECONSTRUCTION
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 4 — Fourier Series & Progressive Harmonic Reconstruction

Any reasonably well-behaved **periodic** signal $x(t)$ with period $T_0 = 1/f_0$ can be written as a sum of harmonically related complex exponentials:

$$x(t) = \sum_{k=-\infty}^{\infty} c_k\,e^{j 2\pi k f_0 t}$$

Multiplying both sides by $e^{-j 2\pi m f_0 t}$ and integrating over one period $T_0$ isolates $c_m$ by orthogonality:

$$c_k = \frac{1}{T_0}\int_{T_0} x(t)\,e^{-j 2\pi k f_0 t}\,dt$$

Each complex coefficient $c_k$ encodes the **magnitude** ($|c_k|$) and **phase** ($\angle c_k$) of harmonic $k f_0$.

### Gibbs Phenomenon & Approximation Error
Below, we progressively reconstruct **square**, **triangle**, **sawtooth**, and **simplified voiced speech** waveforms using $K \in \{1, 3, 9, 25\}$ harmonics. Notice that at sharp discontinuities (square & sawtooth), finite Fourier sums exhibit a persistent **$\approx 9\%$ overshoot** known as the **Gibbs phenomenon**!
"""))

    cells.append(code(r"""
# Part 4 Demonstration: Progressive Harmonic Reconstruction (Square, Triangle, Sawtooth, Voiced-like)
t_fs = np.linspace(0, 1.0, 1000, endpoint=False)
f0_fs = 2.0

def square_partial(t, K, f0=2.0):
    return (4.0 / np.pi) * sum(np.sin(2 * np.pi * (2*m - 1) * f0 * t) / (2*m - 1) for m in range(1, K + 1))

def triangle_partial(t, K, f0=2.0):
    return (8.0 / (np.pi ** 2)) * sum((((-1)**(m - 1)) / ((2*m - 1)**2)) * np.sin(2 * np.pi * (2*m - 1) * f0 * t) for m in range(1, K + 1))

def sawtooth_partial(t, K, f0=2.0):
    return (2.0 / np.pi) * sum((((-1)**(k + 1)) / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, K + 1))

def voiced_partial(t, K, f0=2.0):
    # Simplified periodic voiced-like harmonic roll-off (-12 dB/oct) shaped near k=3
    return sum((1.0 / (k**1.6)) * (1.0 + 1.8 * np.exp(-((k - 3.0)/1.3)**2)) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, K + 1))

fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.2), sharex=True)
specs = [
    (axes[0, 0], "Square Wave (Gibbs overshoot at jumps)", square_partial),
    (axes[0, 1], "Triangle Wave (1/k^2 decay -> fast convergence)", triangle_partial),
    (axes[1, 0], "Sawtooth Wave (all harmonics, 1/k decay)", sawtooth_partial),
    (axes[1, 1], "Simplified Voiced Speech Harmonics", voiced_partial),
]
for ax, title, fn in specs:
    for K, col in [(1, "#cbd5e0"), (3, "#2b6cb0"), (9, "#2f855a"), (25, "#c53030")]:
        ax.plot(t_fs, fn(t_fs, K), lw=1.4, color=col, label=f"K={K}")
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(alpha=0.2)
axes[1, 0].set_xlabel("Time (s)")
axes[1, 1].set_xlabel("Time (s)")
plt.tight_layout()
plt.show()

# Playable Square Wave Progression at 220 Hz (K=1 vs K=3 vs K=15)
t_play = np.arange(int(0.6 * 16000)) / 16000.0
for K_p in [1, 3, 15]:
    y_sq = 0.22 * square_partial(t_play, K_p, f0=220.0)
    print(f"220 Hz Square Wave Partial Sum with K={K_p} odd harmonics:")
    display(Audio(y_sq, rate=16000, normalize=False))
"""))

    # -------------------------------------------------------------------------
    # PART 5 & 6: CONTINUOUS FT & DISCRETE FOURIER TRANSFORM (DFT / FFT)
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 5 & 6 — Continuous Fourier Transform and Discrete Fourier Transform (DFT / FFT)

### Continuous Fourier Transform (Non-Periodic Signals)
As period $T_0 \to \infty$, discrete harmonics merge into a continuous frequency variable $f$:

$$X(f) = \int_{-\infty}^{\infty} x(t)\,e^{-j 2\pi f t}\,dt, \qquad x(t) = \int_{-\infty}^{\infty} X(f)\,e^{j 2\pi f t}\,df$$

- **Magnitude spectrum** $|X(f)|$: how much energy lies at frequency $f$.
- **Phase spectrum** $\angle X(f)$: the relative timing/alignment of each frequency component.
- **Negative frequencies:** For real signals $x(t) \in \mathbb{R}$, $X(-f) = X^*(f)$ (Hermitian symmetry)—positive and negative frequencies pair together to cancel imaginary parts.
- **Link to Lecture 07:** Ideal sinc reconstruction corresponds to multiplying $X(f)$ by a rectangular low-pass window $[-f_s/2, f_s/2]$ in frequency!

### Discrete Fourier Transform (DFT)
For a finite sequence $x[0], \dots, x[N-1]$:

$$X[k] = \sum_{n=0}^{N-1} x[n]\,e^{-j 2\pi k n / N}, \qquad x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\,e^{j 2\pi k n / N}$$

With sampling rate $f_s$, the **frequency-bin spacing** is:

$$\Delta f = \frac{f_s}{N}$$

> **Crucial Distinction (Bin Spacing vs. Resolving Power):** Appending zeros (zero-padding) increases $N$ and makes $\Delta f = f_s/N$ smaller (interpolating the spectrum), **but true resolving power**—separating two closely spaced frequencies—depends on the actual **observation duration $T$ and window shape** (studied further in Lecture 09)!

Below we implement the **complete 5-step DFT/FFT progression**, verify all methods match to machine precision, benchmark $O(N^2)$ vs. $O(N \log N)$, and **solve the Part 1 mystery waveform**!
"""))

    cells.append(code(r"""
# Part 6: 5-Step DFT Progression, O(N^2) vs O(N log N) Benchmark & Mystery Signal Solution
def dft_direct_projection(x):
    N = len(x)
    n = np.arange(N)
    X = np.zeros(N, dtype=np.complex128)
    for k in range(N):
        basis = np.exp(-1j * 2.0 * np.pi * k * n / N)
        X[k] = np.dot(x, basis)
    return X

def dft_python_loops(x):
    N = len(x)
    X = np.zeros(N, dtype=np.complex128)
    for k in range(N):
        s = 0j
        for n in range(N):
            s += x[n] * np.exp(-1j * 2.0 * np.pi * k * n / N)
        X[k] = s
    return X

def dft_matrix(x):
    N = len(x)
    n = np.arange(N)
    k = n[:, None]
    W = np.exp(-1j * 2.0 * np.pi * k * n[None, :] / N)
    return W @ x

# 1) Verify equivalence on N=128 signal
x_chk = np.random.default_rng(0).standard_normal(128)
X_proj = dft_direct_projection(x_chk)
X_loop = dft_python_loops(x_chk)
X_mat = dft_matrix(x_chk)
X_fft = np.fft.fft(x_chk)
x_rec = np.fft.ifft(X_fft).real
print("Max diff (Projection vs FFT):", f"{np.max(np.abs(X_proj - X_fft)):.2e}")
print("Max diff (Loops      vs FFT):", f"{np.max(np.abs(X_loop - X_fft)):.2e}")
print("Max diff (Matrix     vs FFT):", f"{np.max(np.abs(X_mat  - X_fft)):.2e}")
print("Max IFFT reconstruction err :", f"{np.max(np.abs(x_rec  - x_chk)):.2e}")

# 2) O(N^2) vs O(N log N) Runtime Benchmark
sizes = [64, 128, 256, 512, 1024]
t_mat, t_fft = [], []
for N_b in sizes:
    xb = np.random.default_rng(1).standard_normal(N_b)
    t0 = time.perf_counter()
    _ = dft_matrix(xb)
    t_mat.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    _ = np.fft.fft(xb)
    t_fft.append((time.perf_counter() - t0) * 1000)

fig, (ax_bench, ax_mys) = plt.subplots(1, 2, figsize=(13, 3.6))
ax_bench.plot(sizes, t_mat, "o-", color="#c53030", lw=2, label="Matrix DFT O(N^2)")
ax_bench.plot(sizes, t_fft, "s-", color="#2b6cb0", lw=2, label="NumPy FFT O(N log N)")
ax_bench.set_xlabel("Signal Length N")
ax_bench.set_ylabel("Runtime (ms)")
ax_bench.set_title("Computational Complexity: O(N^2) vs O(N log N)", fontweight="bold")
ax_bench.legend()
ax_bench.grid(alpha=0.25)

# 3) Solve Part 1 Mystery Waveform (Magnitude + Phase)
N_m = len(x_mystery)
X_m = np.fft.rfft(x_mystery)
freqs_m = np.fft.rfftfreq(N_m, 1.0 / sr_m)
mag_m = np.abs(X_m) * (2.0 / N_m)
peaks_idx = np.where(mag_m > 0.03)[0]
print("\nMystery Waveform Recovered Frequencies (Hz):")
for pi in peaks_idx:
    print(f"  f = {freqs_m[pi]:7.1f} Hz | amplitude ~ {mag_m[pi]:.3f} | phase = {np.angle(X_m[pi]):+.2f} rad")

ax_mys.plot(freqs_m, mag_m, color="#2f855a", lw=1.6)
ax_mys.scatter(freqs_m[peaks_idx], mag_m[peaks_idx], color="#c53030", zorder=5)
for pi in peaks_idx:
    ax_mys.text(freqs_m[pi] + 40, mag_m[pi], f"{freqs_m[pi]:.0f} Hz", fontsize=8.5, fontweight="bold")
ax_mys.set_xlim(0, 3000)
ax_mys.set_xlabel("Frequency (Hz)")
ax_mys.set_ylabel("Magnitude")
ax_mys.set_title("Part 1 Mystery Waveform Decoded via FFT!", fontweight="bold")
ax_mys.grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 7: UNDERSTANDING SPEECH IN THE FREQUENCY DOMAIN
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 7 — Understanding Speech in the Frequency Domain

Now we connect Fourier analysis back to **Module 02 speech science** using our Lecture 05 source–filter synthesizer:

| Speech Phenomenon | Frequency-Domain Observation |
|---|---|
| **Pure tone** | Concentrated spike at one frequency |
| **Voiced speech** | Approximately harmonic comb ($k F_0$) |
| **Vowels** | Resonance-shaped spectral envelope ($F_1, F_2, F_3$) |
| **Fricatives** | Broad, articulation-dependent spectral energy |
| **Whispered speech** | Continuous turbulent spectrum shaped by formants (no $F_0$ comb) |
| **Background noise** | Additional broadband or narrowband spectral components |
| **Speaker variability** | Differences in harmonic spacing ($F_0$) and formant locations |
"""))

    cells.append(code(r"""
# Part 7: Time & Frequency Comparison of Synthetic Speech Phenomena (Magnitude + Phase)
_, y_voiced_a = synthesize_source_filter((730, 1090, 2440), f0_hz=130.0, excitation="periodic")
_, y_voiced_i = synthesize_source_filter((270, 2290, 3010), f0_hz=130.0, excitation="periodic")
_, y_whisper_i = synthesize_source_filter((270, 2290, 3010), f0_hz=130.0, excitation="whisper")
y_noisy_a = y_voiced_a + 0.05 * np.random.default_rng(9).standard_normal(len(y_voiced_a))

fig, axes = plt.subplots(2, 2, figsize=(13, 5.6), sharex=True, sharey=True)
items = [
    (axes[0, 0], y_voiced_a, "Voiced /a/-like (F0=130 Hz: harmonics + F1/F2)"),
    (axes[0, 1], y_voiced_i, "Voiced /i/-like (F0=130 Hz: low F1, high F2)"),
    (axes[1, 0], y_whisper_i, "Whispered /i/-like (no harmonic comb, formants intact)"),
    (axes[1, 1], y_noisy_a, "Noisy /a/-like (elevated spectral floor)"),
]
for ax, sig, title in items:
    seg = sig[1600:5696] * np.hanning(4096)
    sp = np.fft.rfft(seg)
    fr = np.fft.rfftfreq(4096, 1.0 / 16000)
    db = 20.0 * np.log10(np.abs(sp) + 1e-8)
    ax.plot(fr, db - np.max(db), lw=1.2, color="#2b6cb0")
    ax.set_xlim(0, 4500)
    ax.set_ylim(-60, 3)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.grid(alpha=0.2)
axes[1, 0].set_xlabel("Frequency (Hz)")
axes[1, 1].set_xlabel("Frequency (Hz)")
axes[0, 0].set_ylabel("Relative Mag (dB)")
axes[1, 0].set_ylabel("Relative Mag (dB)")
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 8 & PRACTICAL LAB 08: KASHMIRI SPEECH & MAGNITUDE-VS-PHASE
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 8 & Practical Lab 08 — Frequencies in Kashmiri Speech & Magnitude vs. Phase

Both magnitude $|X[k]|$ and phase $\angle X[k]$ are required for exact signal reconstruction, yet they play very different perceptual roles:
- **Preserving magnitude + randomizing phase** retains rough spectral envelope/formant cues (sounding whispery or reverberant).
- **Preserving phase + flattening magnitude** destroys the vocal-tract spectral shape and yields harsh broadband buzz.

Below, we investigate verified **Kashmiri recordings** (`EDU-001`–`EDU-004` from `kashmiri_teaching_samples.jsonl`) to:
1. Run the **magnitude-vs.-phase** listening experiment on real Kashmiri speech (`EDU-001`).
2. Compare spectra of **voiced vs. high-ZCR fricative windows**, **multiple speakers**, **community (`IndicVoices_Kashmiri`) vs. broadcast (`Gaash_Bolbosh`)**, and **clean vs. noise-perturbed** speech.
3. Ask whether `16 kHz` (`8 kHz` Nyquist) adequately preserves the spectral energy observed in these recordings *(noting carefully that a visually different spectrum does not automatically imply an ASR recognition error)*.
"""))

    cells.append(code(r"""
# Part 8 & Practical Lab 08: Magnitude vs Phase + Real Kashmiri Spectral Comparisons
if REPO_ROOT is not None and MANIFEST_PATH.exists() and HAS_SOUNDFILE:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        s_map = {r["sample_id"]: r for r in (json.loads(l) for l in f if l.strip())}

    y1, sr1 = sf.read(REPO_ROOT / s_map["EDU-001"]["audio_path"], dtype="float32")
    if y1.ndim > 1:
        y1 = y1.mean(axis=1)
    y1 = 0.35 * y1 / (np.max(np.abs(y1)) + 1e-9)

    # 1) Magnitude vs. Phase Experiment on EDU-001
    X1 = np.fft.rfft(y1)
    mag1 = np.abs(X1)
    ph1 = np.angle(X1)
    rng_ph = np.random.default_rng(42)
    rand_ph = rng_ph.uniform(-np.pi, np.pi, size=len(X1))
    rand_ph[0] = 0.0
    if len(y1) % 2 == 0:
        rand_ph[-1] = 0.0

    y_mag_only = np.fft.irfft(mag1 * np.exp(1j * rand_ph), n=len(y1))
    y_mag_only = 0.35 * y_mag_only / (np.max(np.abs(y_mag_only)) + 1e-9)

    y_ph_only = np.fft.irfft(np.mean(mag1) * np.exp(1j * ph1), n=len(y1))
    y_ph_only = 0.35 * y_ph_only / (np.max(np.abs(y_ph_only)) + 1e-9)

    print("=== 1) Magnitude vs. Phase on Real Kashmiri EDU-001 (normalize=False) ===")
    print("  Original EDU-001:")
    display(Audio(y1, rate=sr1, normalize=False))
    print("  Same Magnitude + Randomized Phase (whispery/reverberant wash):")
    display(Audio(y_mag_only, rate=sr1, normalize=False))
    print("  Flattened Magnitude + Original Phase (buzz/noise):")
    display(Audio(y_ph_only, rate=sr1, normalize=False))

    # 2) Voiced vs High-ZCR Fricative Window + Multi-Speaker/Source Spectra
    def auto_windows(y, sr):
        fl, hl = int(0.032 * sr), int(0.010 * sr)
        n_fr = 1 + (len(y) - fl) // hl
        rms = np.array([np.sqrt(np.mean(y[i*hl:i*hl+fl]**2) + 1e-12) for i in range(n_fr)])
        zcr = np.array([np.mean(np.abs(np.diff(np.signbit(y[i*hl:i*hl+fl])))) for i in range(n_fr)])
        v_i = int(np.argmax(np.where(zcr < np.percentile(zcr, 40), rms, 0.0)))
        f_i = int(np.argmax(np.where(rms > np.percentile(rms, 30), zcr, 0.0)))
        return y[v_i*hl:v_i*hl+fl], y[f_i*hl:f_i*hl+fl]

    v_seg, f_seg = auto_windows(y1, sr1)
    fig, (ax_vf, ax_ms) = plt.subplots(1, 2, figsize=(13, 3.8))
    for seg, lbl, col in [(v_seg, "Voiced-like window (EDU-001)", "#2b6cb0"),
                          (f_seg, "High-ZCR fricative-like window (EDU-001)", "#c53030")]:
        w = np.hanning(len(seg))
        sp = np.fft.rfft(seg * w, n=2048)
        fr = np.fft.rfftfreq(2048, 1.0 / sr1)
        db = 20.0 * np.log10(np.abs(sp) + 1e-8)
        ax_vf.plot(fr, db - np.max(db), lw=1.4, color=col, label=lbl)
    ax_vf.set_xlim(0, 8000)
    ax_vf.set_ylim(-60, 3)
    ax_vf.set_title("Kashmiri Voiced vs. Fricative-Like Spectrum", fontweight="bold")
    ax_vf.set_xlabel("Frequency (Hz)")
    ax_vf.set_ylabel("Relative Mag (dB)")
    ax_vf.legend(fontsize=8)
    ax_vf.grid(alpha=0.2)

    # Compare Community (EDU-001, EDU-002) vs Broadcast (EDU-003) vs Noisy Perturbation
    for sid, col in [("EDU-001", "#2b6cb0"), ("EDU-002", "#2f855a"), ("EDU-003", "#805ad5")]:
        yk, srk = sf.read(REPO_ROOT / s_map[sid]["audio_path"], dtype="float32")
        if yk.ndim > 1:
            yk = yk.mean(axis=1)
        vk, _ = auto_windows(yk, srk)
        sp = np.fft.rfft(vk * np.hanning(len(vk)), n=2048)
        fr = np.fft.rfftfreq(2048, 1.0 / srk)
        db = 20.0 * np.log10(np.abs(sp) + 1e-8)
        ax_ms.plot(fr, db - np.max(db), lw=1.3, color=col, label=f"{sid} ({s_map[sid]['source']}, fs={srk})")
    ax_ms.set_xlim(0, 8000)
    ax_ms.set_ylim(-60, 3)
    ax_ms.set_title("Multi-Speaker / Source Voiced Spectra", fontweight="bold")
    ax_ms.set_xlabel("Frequency (Hz)")
    ax_ms.legend(fontsize=7.8)
    ax_ms.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
else:
    print("Kashmiri manifest unavailable; skipping real speech section.")
"""))

    # -------------------------------------------------------------------------
    # CLOSING QUESTION, EXERCISES, QUIZ & INSTRUCTOR GUIDE
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Summary, Closing Question, Exercises & Quiz

### Closing Question (Transition to Lecture 09)
Fourier analysis tells us **which** frequencies exist across an entire signal, **but human speech changes continuously over time!**  
**How can we determine *when* each frequency occurs?**  
That is the subject of **Lecture 09: STFT, Windowing, and Spectrograms**.

---

### Exercises
1. **Bin Spacing vs. Window Length:** If $f_s = 16,000\text{ Hz}$ and we take an $N = 512$ FFT, what is $\Delta f$? If we zero-pad to $N = 2048$, what changes and what does *not* change?
2. **Complexity Ratio:** For $N = 1024$, compute the approximate operation-count ratio $N^2 / (N \log_2 N)$ between a naive DFT and an FFT.
3. **Magnitude vs. Phase:** Explain why randomizing phase in `EDU-001` leaves rough speech identity partially audible, whereas flattening magnitude makes speech unintelligible.

### Concept Check Quiz
1. Which expression defines the inner product used to test frequency overlap between two signals?  
   A) $x(t) + y(t)$  B) $\int x(t)y^*(t)\,dt$  C) $\Delta = 2A/2^b$  D) $f_s / 2$
2. What causes the **Gibbs phenomenon** when truncating a Fourier series of a square wave?  
   A) Quantization noise  B) Sharp jump discontinuities approximated by smooth finite sinusoids  C) Aliasing  D) Negative frequencies
3. For a real-valued sequence $x[n]$, the DFT satisfies $X[N-k] = X^*[k]$. This means:  
   A) Phase is always zero  B) Negative-frequency bins are conjugate mirrors of positive-frequency bins  C) $\Delta f = 0$  D) FFT is $O(N^2)$
4. Zero-padding a `20 ms` speech frame from `320` samples to `2048` samples:  
   A) Increases frequency resolving power indefinitely  B) Reduces bin spacing $\Delta f$ by interpolating the spectrum, without adding new signal information  C) Removes background noise  D) Doubles $f_s$

<details>
<summary><strong>Click to reveal Worked Solutions &amp; Quiz Key</strong></summary>

- **Ex. 1:** $\Delta f = 16000 / 512 = 31.25\text{ Hz}$. Zero-padding to `2048` shrinks $\Delta f$ to `7.8125 Hz` (smoother interpolation), **not** true resolving power (which stays limited by the `32 ms` observation window).
- **Ex. 2:** $1024^2 / (1024 \times 10) = 102.4\times$.
- **Ex. 3:** Vowel/consonant spectral envelopes (formants, fricative bands) live primarily in $|X[k]|$, while phase controls local temporal alignment.
- **Quiz Key:** 1: **B**, 2: **B**, 3: **B**, 4: **B**.

</details>

---

<details>
<summary><strong>Instructor Delivery Guide (90-Minute Session)</strong></summary>

1. **00–10 min (Part 1):** Play the mystery waveform and challenge students to guess its frequencies.
2. **10–30 min (Parts 2–3):** Run the animated rotating phasor and orthogonality projection demo.
3. **30–50 min (Parts 4–5):** Progressive Fourier series (Gibbs phenomenon + square wave audio) and CFT concepts.
4. **50–70 min (Part 6):** Walk through the 5-step DFT progression, benchmark $O(N^2)$ vs $O(N\log N)$, and decode the mystery waveform.
5. **70–90 min (Parts 7–8):** Source–filter spectra + Kashmiri magnitude-vs-phase lab and multi-speaker spectra; pose the closing question for Lecture 09.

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
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with open(OUT_NB, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {len(nb['cells'])} cells to {OUT_NB}")


if __name__ == "__main__":
    main()
