#!/usr/bin/env python3
"""Builder script for Lecture 09: STFT, Windowing and Spectrograms.

Generates:
  teaching/modules/module_03_digital_speech_and_signal_processing/lecture_09_stft_windowing_and_spectrograms/lecture_09.ipynb
"""

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_DIR = REPO_ROOT / "teaching" / "modules" / "module_03_digital_speech_and_signal_processing"
OUT_NB = MOD_DIR / "lecture_09_stft_windowing_and_spectrograms" / "lecture_09.ipynb"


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
# Lecture 09: STFT, Windowing, and Spectrograms

**Module 03 — Digital Speech and Signal Processing**  
**Central Question:** *How can we analyse a speech signal whose frequency characteristics change continuously over time?*  
**Prerequisites:** Module 02 (harmonics, formants, stop bursts, frication) and [Lecture 08: Fourier Analysis and Frequency Representation](../lecture_08_fourier_analysis_and_frequency_representation/lecture_08.ipynb).  
**Strictly Deferred:** Mel filterbanks & MFCCs (Lecture 10) and digital filtering / resampling design (Lecture 11).

---

### Learning Objectives
By the end of this lecture and Practical Lab 09, you will be able to:
1. **Explain why a global magnitude spectrum fails** to localize time-varying speech events and why short-time analysis relies on **local approximate stationarity**.
2. **Frame a discrete signal** using frame length $N$, hop size $H$, and overlap, and distinguish conventional DSP settings (`25 ms / 10 ms`) from neural model framing (e.g., XLS-R).
3. **Explain spectral leakage** and compare the main-lobe vs. sidelobe trade-offs of **Rectangular, Hann, Hamming, and Blackman** windows.
4. **Implement the Short-Time Fourier Transform (STFT)** from scratch via framing, windowing, and FFT, and verify it against `scipy.signal.stft`.
5. **Interpret magnitude, squared-magnitude, and log-dB spectrograms**, and explore the **time–frequency resolution trade-off** across `5 ms` to `100 ms` windows.
6. **Connect spectrograms back to Kashmiri acoustic phonetics**, overlaying and auditing Module 02 formant measurements on real Kashmiri speech.
"""))

    # -------------------------------------------------------------------------
    # SETUP CELL
    # -------------------------------------------------------------------------
    cells.append(code(r"""
# Environment & optional repository setup
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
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
L06_PILOT_PATH = (
    REPO_ROOT
    / "teaching"
    / "modules"
    / "module_02_speech_and_audio"
    / "lecture_06_acoustic_phonetics_and_perception"
    / "outputs"
    / "lecture_06_pilot_measurements.jsonl"
    if REPO_ROOT is not None
    else None
)
print(f"Setup ready | Repo found: {REPO_ROOT is not None} | soundfile: {HAS_SOUNDFILE}")
"""))

    # -------------------------------------------------------------------------
    # PART 1: WHY GLOBAL FOURIER TRANSFORM IS INSUFFICIENT
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 1 — Why a Global Fourier Transform Is Insufficient for Speech

Speech is **nonstationary**: vocal tract shape, glottal voicing, and constrictions change continuously from phoneme to phoneme.  
While a complete global Fourier transform preserves all information in magnitude *and* phase, its **global magnitude spectrum $|X[k]|$ discards *when* each frequency occurred**.

Listen to and inspect the two signals below:
- **Signal A:** `440 Hz` first, then `1100 Hz`.
- **Signal B:** `1100 Hz` first, then `440 Hz`.

They sound completely different—yet their global magnitude spectra are nearly identical! Over short intervals (`~10–30 ms`), however, speech is **locally approximately stationary**, motivating **short-time analysis**.
"""))

    cells.append(code(r"""
# Part 1 Demonstration: Same Frequencies, Opposite Temporal Order -> Nearly Identical Global |X[k]|
sr_d = 16000
t_half = np.arange(int(0.35 * sr_d)) / sr_d
fade = np.hanning(int(0.02 * sr_d))
def tone_burst(f):
    y = 0.30 * np.sin(2 * np.pi * f * t_half)
    y[:len(fade)//2] *= fade[:len(fade)//2]
    y[-len(fade)//2:] *= fade[len(fade)//2:]
    return y

sig_AB = np.concatenate([tone_burst(440.0), tone_burst(1100.0)])
sig_BA = np.concatenate([tone_burst(1100.0), tone_burst(440.0)])

print("Signal A (440 Hz -> 1100 Hz):")
display(Audio(sig_AB, rate=sr_d, normalize=False))
print("Signal B (1100 Hz -> 440 Hz):")
display(Audio(sig_BA, rate=sr_d, normalize=False))

fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(13, 3.5))
t_full = np.arange(len(sig_AB)) / sr_d
ax_t.plot(t_full, sig_AB, lw=0.8, color="#2b6cb0", label="Signal A (440 -> 1100)")
ax_t.plot(t_full, sig_BA - 0.75, lw=0.8, color="#c53030", label="Signal B (1100 -> 440, offset)")
ax_t.set_title("Time Domain: Clearly Different Temporal Order", fontweight="bold")
ax_t.set_xlabel("Time (s)")
ax_t.legend(fontsize=8)

fr = np.fft.rfftfreq(len(sig_AB), 1.0 / sr_d)
ax_f.plot(fr, np.abs(np.fft.rfft(sig_AB)), color="#2b6cb0", lw=1.8, label="|FFT(A)|")
ax_f.plot(fr, np.abs(np.fft.rfft(sig_BA)), color="#c53030", ls="--", lw=1.5, label="|FFT(B)|")
ax_f.set_xlim(0, 1800)
ax_f.set_title("Global Magnitude Spectra: Virtually Identical!", fontweight="bold")
ax_f.set_xlabel("Frequency (Hz)")
ax_f.set_ylabel("|X[k]|")
ax_f.legend(fontsize=8.5)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 2 & 3: FRAMING, WINDOWING & SPECTRAL LEAKAGE
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 2 & 3 — Framing Speech Signals, Windowing, and Spectral Leakage

### Framing
To track time-varying speech, we slice the signal into overlapping short frames:
- Conventional illustrative DSP setup at $f_s = 16,000\text{ Hz}$:
  $$T_{\text{frame}} = 25\text{ ms} \implies N_{\text{frame}} = 400\text{ samples}, \qquad T_{\text{hop}} = 10\text{ ms} \implies H = 160\text{ samples}$$
*(Note: these are conventional acoustic-analysis settings, not necessarily the internal framing configuration of neural models like XLS-R.)*

### Windowing & Spectral Leakage
Cutting out a finite frame of length $N$ multiplies the signal by a window $w[n]$. If a sinusoid does **not** complete an exact integer number of cycles inside $N$ samples, its energy "leaks" into neighbouring DFT bins (**spectral leakage**).

| Window | Scientific Trade-off |
|---|---|
| **Rectangular** | Narrowest main lobe (sharpest peak) but high sidelobes ($\approx -13\text{ dB}$) |
| **Hann** | $w[n] = \frac{1}{2}\left(1 - \cos\frac{2\pi n}{N-1}\right)$ — strong sidelobe decay, wider main lobe |
| **Hamming** | Lower first sidelobe ($\approx -42\text{ dB}$), slower far-sidelobe decay |
| **Blackman** | Deepest sidelobe suppression ($\approx -58\text{ dB}$), widest main lobe |

**No single window is universally optimal**—choosing a window balances frequency sharpness against leakage suppression.
"""))

    cells.append(code(r"""
# Part 2 & 3 Visuals: Overlapping Frames + Spectral Leakage & Window Comparison
fig, (ax_fr, ax_leak, ax_win) = plt.subplots(1, 3, figsize=(14, 3.8))

# 1) Overlapping frames schematic
t_fr = np.linspace(0, 0.06, 960)
ax_fr.plot(t_fr * 1000, np.sin(2*np.pi*180*t_fr) * np.exp(-((t_fr-0.03)/0.02)**2), color="#4a5568", lw=1.1)
for m, col in enumerate(["#2b6cb0", "#2f855a", "#c53030", "#805ad5"]):
    start_ms = m * 10.0
    win_t = np.linspace(start_ms, start_ms + 25.0, 200)
    win_y = 0.5 * (1 - np.cos(2 * np.pi * np.linspace(0, 1, 200)))
    ax_fr.plot(win_t, win_y - 1.25 - m * 0.28, color=col, lw=2, label=f"Frame {m+1} [{start_ms:.0f}-{start_ms+25:.0f} ms]")
ax_fr.set_title("Overlapping Frames (25 ms, 10 ms hop)", fontweight="bold", fontsize=10)
ax_fr.set_xlabel("Time (ms)")
ax_fr.set_yticks([])
ax_fr.legend(fontsize=7.2, loc="lower right")

# 2) Spectral leakage: bin-aligned (1000 Hz) vs non-bin-aligned (1031.25 Hz) for N=256, fs=16000
N_lk, fs_lk = 256, 16000.0
n_lk = np.arange(N_lk)
fr_lk = np.fft.rfftfreq(2048, 1.0 / fs_lk)
for f_in, lbl, col in [(1000.0, "Bin-aligned 1000 Hz (16.0 cycles)", "#2b6cb0"),
                       (1031.25, "Off-bin 1031.25 Hz (16.5 cycles)", "#c53030")]:
    x_in = np.sin(2 * np.pi * f_in * n_lk / fs_lk)
    sp_rect = np.abs(np.fft.rfft(x_in, n=256))
    fr_bin = np.fft.rfftfreq(256, 1.0 / fs_lk)
    db_rect = 20 * np.log10(sp_rect / np.max(sp_rect) + 1e-8)
    ax_leak.plot(fr_bin, db_rect, "o-", ms=3, lw=1.3, color=col, label=lbl)
ax_leak.set_xlim(400, 1700)
ax_leak.set_ylim(-60, 3)
ax_leak.set_title("Spectral Leakage (Rectangular Window)", fontweight="bold", fontsize=10)
ax_leak.set_xlabel("Frequency (Hz)")
ax_leak.set_ylabel("Mag (dB)")
ax_leak.legend(fontsize=7.5)

# 3) Window Frequency Responses (Main Lobe vs Sidelobes)
N_w = 64
for w_name, w_arr, col in [
    ("Rectangular", np.ones(N_w), "#4a5568"),
    ("Hann", np.hanning(N_w), "#2b6cb0"),
    ("Hamming", np.hamming(N_w), "#2f855a"),
    ("Blackman", np.blackman(N_w), "#c53030"),
]:
    W = np.fft.rfft(w_arr, n=2048)
    db_w = 20 * np.log10(np.abs(W) / np.max(np.abs(W)) + 1e-10)
    bins_norm = np.fft.rfftfreq(2048, 1.0) * N_w
    ax_win.plot(bins_norm, db_w, lw=1.4, color=col, label=w_name)
ax_win.set_xlim(0, 8)
ax_win.set_ylim(-85, 3)
ax_win.set_title("Window Responses (Main Lobe vs Sidelobes)", fontweight="bold", fontsize=10)
ax_win.set_xlabel("Normalized Frequency (DFT bins)")
ax_win.legend(fontsize=7.8)

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 4 & 5: STFT FROM SCRATCH & SPECTROGRAM INTERPRETATION
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 4 & 5 — Short-Time Fourier Transform (STFT) and Spectrograms

Applying the DFT to each windowed frame $m$ shifted by hop size $H$ produces the **STFT**:

$$X[m, k] = \sum_{n=0}^{N-1} x[n + mH]\,w[n]\,e^{-j 2\pi k n / N}$$

- **Magnitude spectrogram:** $M[m, k] = |X[m, k]|$
- **Squared-magnitude spectrogram:** $P[m, k] = |X[m, k]|^2$ *(additional window/sample-rate normalization is needed to interpret $P[m,k]$ as physical power or PSD).*
- **Log-dB spectrogram:** $S_{\text{dB}}[m, k] = 20\log_{10}\!\left(\frac{\max(M[m, k], \epsilon)}{M_{\text{ref}}}\right)$ using a documented floor $\epsilon$ and reference $M_{\text{ref}}$.

| Spectrogram Pattern | Typical Acoustic Meaning |
|---|---|
| **Horizontal bands / striations** | Persistent harmonics ($k F_0$) or formants ($F_1, F_2, F_3$) |
| **Sharp vertical spike** | Transient event (stop release burst, click) |
| **Broad high-frequency smear** | Frication or aspiration turbulence |

Below we implement `compute_stft` from scratch, verify equivalence with `scipy.signal.stft`, and inspect a synthetic speech sequence (**vowel $\rightarrow$ stop gap + burst $\rightarrow$ fricative $\rightarrow$ vowel**)!
"""))

    cells.append(code(r"""
# Part 4 & 5: From-Scratch STFT Verified Against SciPy + Annotated Synthetic Spectrogram
def get_window(name, N):
    if name == "hann":
        return np.hanning(N)
    if name == "hamming":
        return np.hamming(N)
    if name == "blackman":
        return np.blackman(N)
    if name == "rectangular":
        return np.ones(N)
    raise ValueError(f"Unknown window: {name}")

def compute_stft(x, fs, win_ms=25.0, hop_ms=10.0, n_fft=512, window="hann"):
    N = int(round(win_ms * fs / 1000.0))
    H = int(round(hop_ms * fs / 1000.0))
    if n_fft < N:
        raise ValueError("n_fft must be >= frame length N")
    w = get_window(window, N)
    n_frames = 1 + max(0, (len(x) - N) // H)
    frames = np.stack([x[m * H : m * H + N] * w for m in range(n_frames)], axis=0)
    X = np.fft.rfft(frames, n=n_fft, axis=1).T  # shape: (n_bins, n_frames)
    times_s = (np.arange(n_frames) * H + N / 2.0) / fs
    freqs_hz = np.fft.rfftfreq(n_fft, 1.0 / fs)
    return freqs_hz, times_s, X

# Verify our unnormalized STFT matches scipy.signal.stft (boundary=None, padded=False, scaling='spectrum'*sum(w))
x_test = np.random.default_rng(3).standard_normal(4000)
f_our, t_our, X_our = compute_stft(x_test, 16000, win_ms=25.0, hop_ms=10.0, n_fft=512, window="hann")
w_sp = np.hanning(400)
f_sp, t_sp, X_sp = signal.stft(x_test, fs=16000, window=w_sp, nperseg=400, noverlap=240,
                               nfft=512, boundary=None, padded=False, scaling="spectrum")
X_sp_unnorm = X_sp * np.sum(w_sp)
print("Max diff (our compute_stft vs scipy.signal.stft):", f"{np.max(np.abs(X_our - X_sp_unnorm)):.2e}")

# Build annotated synthetic speech-like sequence: Vowel -> Stop Gap + Burst -> Fricative -> Vowel
sr_s = 16000
rng_s = np.random.default_rng(5)
def syn_vowel(f1, f2, dur=0.22):
    t = np.arange(int(dur * sr_s)) / sr_s
    src = sum((1.0 / k**2) * np.sin(2 * np.pi * k * 140.0 * t) for k in range(1, 25))
    for fk, bw in [(f1, 70), (f2, 100), (2500, 140)]:
        r, w0 = np.exp(-np.pi * bw / sr_s), 2 * np.pi * fk / sr_s
        src = signal.lfilter([1 - 2*r*np.cos(w0) + r**2], [1, -2*r*np.cos(w0), r**2], src)
    return 0.35 * src / (np.max(np.abs(src)) + 1e-9)

v_a = syn_vowel(730, 1090, 0.22)
gap = np.zeros(int(0.08 * sr_s))
burst = 0.45 * rng_s.standard_normal(int(0.012 * sr_s))
fric = signal.butter(4, 3200 / (sr_s / 2), btype="high", output="sos")
fric_sig = 0.22 * signal.sosfilt(fric, rng_s.standard_normal(int(0.18 * sr_s)))
v_i = syn_vowel(290, 2250, 0.24)
seq_syn = np.concatenate([v_a, gap, burst, fric_sig, v_i])
seq_syn = 0.45 * seq_syn / (np.max(np.abs(seq_syn)) + 1e-9)

fr_s, tm_s, X_syn = compute_stft(seq_syn, sr_s, win_ms=15.0, hop_ms=4.0, n_fft=512)
M_syn = np.abs(X_syn)
S_db = 20.0 * np.log10(np.maximum(M_syn, 1e-6) / np.max(M_syn))

fig, (ax_w, ax_sp) = plt.subplots(2, 1, figsize=(11.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 2.0]})
ax_w.plot(np.arange(len(seq_syn)) / sr_s, seq_syn, lw=0.8, color="#2d3748")
ax_w.set_title("Annotated Synthetic Speech Sequence: Vowel -> Closure -> Burst -> Fricative -> Vowel", fontweight="bold")
ax_w.set_ylabel("Amp")

pcm = ax_sp.pcolormesh(tm_s, fr_s, S_db, shading="auto", cmap="magma", vmin=-55, vmax=0)
ax_sp.set_ylim(0, 6500)
ax_sp.set_xlabel("Time (s)")
ax_sp.set_ylabel("Frequency (Hz)")
ax_sp.text(0.11, 5600, "Vowel /a/ Formants", color="white", fontweight="bold", ha="center", fontsize=8.5)
ax_sp.text(0.26, 5600, "Gap+Burst", color="cyan", fontweight="bold", ha="center", fontsize=8.5)
ax_sp.text(0.40, 5600, "High-Freq Frication", color="yellow", fontweight="bold", ha="center", fontsize=8.5)
ax_sp.text(0.60, 5600, "Vowel /i/ (High F2)", color="white", fontweight="bold", ha="center", fontsize=8.5)
plt.colorbar(pcm, ax=ax_sp, label="Level (dB rel. peak)")
plt.tight_layout()
plt.show()
display(Audio(seq_syn, rate=sr_s, normalize=False))
"""))

    # -------------------------------------------------------------------------
    # PART 6: FLAGSHIP INTERACTIVE EXPERIMENT — TIME-FREQUENCY TRADE-OFF
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 6 — Flagship Experiment: Time–Frequency Resolution Trade-Off

| Window Duration | General Acoustic Consequence |
|---|---|
| **5 ms** *(Wideband)* | Sharp **temporal** resolution (sees individual glottal pulses & stop bursts) + broad formant bands |
| **10 ms** | Tracks rapid articulatory transitions |
| **25 ms** | Common speech-processing compromise |
| **50–100 ms** *(Narrowband)* | Sharp **frequency** resolution (resolves individual harmonics $k F_0$) + blurred timing |

Remember: **FFT size (`n_fft`)** only refines bin spacing $\Delta f = f_s / N_{\text{fft}}$ via zero-padding—true resolving power comes from **window length**!  
Explore both the static multi-window comparison and the interactive `ipywidgets` spectrogram controls on Kashmiri utterance `EDU-001` below.
"""))

    cells.append(code(r"""
# Part 6 Flagship Experiment: Wideband (5 ms) vs Compromise (25 ms) vs Narrowband (60 ms) + Interactive Explorer
if REPO_ROOT is not None and MANIFEST_PATH.exists() and HAS_SOUNDFILE:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        s_map = {r["sample_id"]: r for r in (json.loads(l) for l in f if l.strip())}
    y_k0, sr_k0 = sf.read(REPO_ROOT / s_map["EDU-001"]["audio_path"], dtype="float32")
    if y_k0.ndim > 1:
        y_k0 = y_k0.mean(axis=1)
    y_k0 = y_k0[: min(len(y_k0), int(2.2 * sr_k0))]
    lab_sig, lab_sr, lab_name = y_k0, sr_k0, "Kashmiri EDU-001 (first 2.2 s)"
else:
    lab_sig, lab_sr, lab_name = seq_syn, sr_s, "Synthetic Speech Sequence"

fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
for ax, w_ms, title in [
    (axes[0], 5.0, "5 ms (Wideband: Formants & Pulses)"),
    (axes[1], 25.0, "25 ms (Compromise)"),
    (axes[2], 60.0, "60 ms (Narrowband: Harmonics)"),
]:
    n_fft_use = max(512, 2 ** int(np.ceil(np.log2(w_ms * lab_sr / 1000.0))))
    fr, tm, X_k = compute_stft(lab_sig, lab_sr, win_ms=w_ms, hop_ms=4.0, n_fft=n_fft_use)
    M_k = np.abs(X_k)
    db_k = 20.0 * np.log10(np.maximum(M_k, 1e-6) / (np.max(M_k) + 1e-12))
    ax.pcolormesh(tm, fr, db_k, shading="auto", cmap="magma", vmin=-55, vmax=0)
    ax.set_ylim(0, 4500)
    ax.set_title(title, fontweight="bold", fontsize=9.8)
    ax.set_xlabel("Time (s)")
axes[0].set_ylabel("Frequency (Hz)")
fig.suptitle(f"Time-Frequency Trade-off on {lab_name}", fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

def interactive_spectrogram(win_ms=25, hop_ms=10, n_fft=512, window="hann"):
    n_win = int(round(win_ms * lab_sr / 1000.0))
    n_fft_eff = max(n_fft, 2 ** int(np.ceil(np.log2(n_win))))
    fr, tm, X_k = compute_stft(lab_sig, lab_sr, win_ms=win_ms, hop_ms=hop_ms, n_fft=n_fft_eff, window=window)
    M_k = np.abs(X_k)
    db_k = 20.0 * np.log10(np.maximum(M_k, 1e-6) / (np.max(M_k) + 1e-12))
    fig_i, ax_i = plt.subplots(figsize=(10.5, 3.4))
    ax_i.pcolormesh(tm, fr, db_k, shading="auto", cmap="magma", vmin=-55, vmax=0)
    ax_i.set_ylim(0, 5000)
    ax_i.set_title(f"win={win_ms} ms (N={n_win}), hop={hop_ms} ms, n_fft={n_fft_eff} (df={lab_sr/n_fft_eff:.1f} Hz), {window}", fontweight="bold")
    ax_i.set_xlabel("Time (s)")
    ax_i.set_ylabel("Frequency (Hz)")
    plt.tight_layout()
    plt.show()

widgets.interact(
    interactive_spectrogram,
    win_ms=widgets.IntSlider(value=25, min=5, max=100, step=5, description="Win (ms)"),
    hop_ms=widgets.IntSlider(value=10, min=2, max=25, step=2, description="Hop (ms)"),
    n_fft=widgets.Dropdown(options=[256, 512, 1024, 2048], value=512, description="n_fft"),
    window=widgets.Dropdown(options=["hann", "hamming", "blackman", "rectangular"], value="hann", description="Window"),
);
"""))

    # -------------------------------------------------------------------------
    # PART 7 & 8: REVISITING KASHMIRI ACOUSTIC PHONETICS & LAB 09
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 7 & 8 — Revisiting Kashmiri Acoustic Phonetics on Real Spectrograms (Practical Lab 09)

In Lecture 06, we extracted midpoint $F_1, F_2$ estimates using Parselmouth without seeing the full time–frequency spectrogram.  
Now we can **audit our Lecture 06 measurements directly on our own STFT spectrograms** for Kashmiri recordings `EDU-001` (`IndicVoices_Kashmiri`, `16 kHz`) and `EDU-003` (`Gaash_Bolbosh`, `22.05 kHz`)!

Check visually:
- Do the Lecture 06 $F_1, F_2$ points sit directly on bright formant bands in the spectrogram?
- Where do high-frequency fricative bands, voiced harmonics, and stop gaps/bursts appear?
"""))

    cells.append(code(r"""
# Part 7 & 8: Overlay Lecture 06 Pilot Formants onto Kashmiri STFT Spectrograms
if REPO_ROOT is not None and MANIFEST_PATH.exists() and HAS_SOUNDFILE:
    l06_by_sid = {}
    if L06_PILOT_PATH.exists():
        for line in L06_PILOT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                l06_by_sid[rec["sample_id"]] = rec

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4))
    for ax, sid in zip(axes, ["EDU-001", "EDU-003"]):
        yk, srk = sf.read(REPO_ROOT / s_map[sid]["audio_path"], dtype="float32")
        if yk.ndim > 1:
            yk = yk.mean(axis=1)
        fr, tm, X_k = compute_stft(yk, srk, win_ms=20.0, hop_ms=5.0, n_fft=1024, window="hann")
        M_k = np.abs(X_k)
        db_k = 20.0 * np.log10(np.maximum(M_k, 1e-6) / (np.max(M_k) + 1e-12))
        ax.pcolormesh(tm, fr, db_k, shading="auto", cmap="magma", vmin=-55, vmax=0)
        ax.set_ylim(0, min(6500, srk / 2.0))
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"{sid} ({s_map[sid]['source']}, fs={srk} Hz): {s_map[sid]['transcript']}", fontweight="bold", fontsize=10)
        if sid in l06_by_sid:
            r6 = l06_by_sid[sid]
            t_mid = 0.5 * (r6["start_time"] + r6["end_time"])
            ax.axvspan(r6["start_time"], r6["end_time"], color="cyan", alpha=0.18)
            for f_val, lbl in [(r6["f1_hz"], f"F1={r6['f1_hz']} Hz"), (r6["f2_hz"], f"F2={r6['f2_hz']} Hz")]:
                if f_val is not None:
                    ax.scatter([t_mid], [f_val], color="cyan", s=55, edgecolor="black", zorder=5)
                    ax.text(t_mid + 0.04, f_val + 120, lbl, color="cyan", fontweight="bold", fontsize=8.5)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()
else:
    print("Kashmiri manifest unavailable; skipping spectrogram audit.")
"""))

    # -------------------------------------------------------------------------
    # CLOSING, EXERCISES, QUIZ & INSTRUCTOR GUIDE
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Summary, Closing Question, Exercises & Quiz

### Closing Question (Transition to Lecture 10)
A spectrogram contains substantial acoustic detail—yet human ears do not space frequencies linearly like an FFT!  
**Can we construct frequency-domain representations that emphasize characteristics particularly useful for recognizing human speech?**  
That is the subject of **Lecture 10: Mel Filterbanks, MFCCs, and Acoustic Feature Representations**.

---

### Exercises
1. **Framing Arithmetic:** At $f_s = 16,000\text{ Hz}$, compute $N_{\text{frame}}$ and $N_{\text{hop}}$ for a `30 ms` frame with `15 ms` hop. How many complete frames fit in a `2.0 s` recording?
2. **Wideband vs. Narrowband:** If you want to measure individual harmonics ($F_0 \approx 120\text{ Hz}$) in a spectrogram, would you pick a `5 ms` or a `50 ms` window? Why?
3. **Zero-Padding:** Explain why setting `n_fft = 2048` on a `5 ms` (`80`-sample) window produces a smoother plot *without* revealing harmonics.

### Concept Check Quiz
1. Why do two signals with identical frequencies in reversed temporal order have nearly identical global magnitude spectra?  
   A) FFT ignores amplitude  B) Global magnitude spectra collapse time into a single average without showing when events occurred  C) Sampling rate is too low  D) Hann windows remove phase
2. Which window provides the narrowest main lobe at the cost of high sidelobe leakage ($\approx -13\text{ dB}$)?  
   A) Blackman  B) Hann  C) Rectangular  D) Hamming
3. In $X[m, k] = \sum_{n=0}^{N-1} x[n + mH]\,w[n]\,e^{-j2\pi k n / N}$, what does $H$ represent?  
   A) Sampling rate  B) Hop size in samples between consecutive frames  C) Number of formants  D) Nyquist frequency
4. On a speech spectrogram, a sharp vertical line spanning many frequencies most likely indicates:  
   A) A sustained vowel  B) A transient event such as a stop release burst  C) Steady $F_0$  D) Zero-padding

<details>
<summary><strong>Click to reveal Worked Solutions &amp; Quiz Key</strong></summary>

- **Ex. 1:** $N_{\text{frame}} = 480$, $N_{\text{hop}} = 240$. Total samples $= 32,000$, so $1 + (32000 - 480)//240 = 132$ frames.
- **Ex. 2:** `50 ms` (narrowband): a `50 ms` window has bandwidth $\sim 20\text{–}40\text{ Hz}$, narrow enough to resolve `120 Hz` harmonics, whereas `5 ms` ($\sim 200+\text{ Hz}$) merges harmonics into formant bands.
- **Ex. 3:** Zero-padding interpolates between bins ($\Delta f$ shrinks), but the `5 ms` observation window already blurred neighbouring harmonics together.
- **Quiz Key:** 1: **B**, 2: **C**, 3: **B**, 4: **B**.

</details>

---

<details>
<summary><strong>Instructor Delivery Guide (90-Minute Session)</strong></summary>

1. **00–15 min (Part 1):** Play Signal A vs Signal B (`440 -> 1100` vs `1100 -> 440`) and motivate local stationarity.
2. **15–35 min (Parts 2–3):** Framing arithmetic (`400 / 160`) and spectral leakage + window comparison.
3. **35–55 min (Parts 4–5):** STFT equation, `compute_stft` verification vs SciPy, and synthetic annotated spectrogram.
4. **55–75 min (Part 6):** Flagship `5 ms` vs `25 ms` vs `60 ms` trade-off + interactive `ipywidgets` demo.
5. **75–90 min (Parts 7–8):** Overlay Lecture 06 Kashmiri formants on `EDU-001`/`EDU-003` spectrograms; close with Lecture 10 motivation.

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
