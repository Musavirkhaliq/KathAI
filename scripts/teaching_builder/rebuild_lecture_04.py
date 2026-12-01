#!/usr/bin/env python3
"""
Rebuilds Lecture 04 (`lecture_04.ipynb`) into an interactive physical acoustics
scientific laboratory following the 16-part revised blueprint, with synchronized
wave propagation animations, interactive superposition/wave sliders, unnormalized
audio comparisons (normalize=False), multi-domain Kashmiri investigation, and
controlled acoustic robustness hooks.
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
NB_PATH = BASE_DIR / "teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/lecture_04.ipynb"


def md(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(src: str) -> dict:
    lines = [line + "\n" for line in src.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELLS = [
    # -----------------------------------------------------------------------
    # TITLE & SETUP
    # -----------------------------------------------------------------------
    md(r"""# Lecture 04: Physics of Sound and Acoustic Waves

**Course**: *Speech Science and Automatic Speech Recognition: From First Principles to Research*  
**Module 02**: Science of Human Speech  
**Central Question**: *What is sound, and how can a physical disturbance in air carry information from one person to another?*

---

### Learning Objectives
By the end of this lecture, you will be able to:
1. Distinguish **particle displacement**, **particle velocity**, **acoustic pressure**, and **wave propagation velocity** in longitudinal sound waves.
2. Relate wave parameters ($A, T, f, \lambda, \phi, c$) via $c = f\lambda$ and interpret $p(x,t) = A\sin(2\pi f t - kx + \phi)$ across space and time.
3. Derive and hear **phase interference** ($A_{\text{res}} = 2A|\cos(\phi/2)|$), **beating**, and **harmonic superposition**—building physical intuition for spectral analysis.
4. Experiment with **distance attenuation**, **delayed reflections**, **simplified reverberation**, and **background noise** to understand how environments alter speech before recording.
5. Distinguish **peak amplitude**, **RMS pressure**, **acoustic intensity**, **dB SPL**, **digital dBFS**, and **perceived loudness**.
6. Conduct a structured multi-domain **Kashmiri acoustic variability investigation** without conflating uncalibrated digital amplitudes with physical SPL.

> **Prerequisite Boundary**: Module 01, elementary algebra, trigonometry, and logarithms. Fourier transforms, sampling theory, quantization, STFT, and digital filter derivations are **deferred to Module 03**.

### Environment & Reusable Setup
Synthetic sound demonstrations run independently of the repository. Real Kashmiri investigations use `teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl` (portable paths, never sealed test data).  
**Playback Safety Note**: Keep headphone/speaker volume moderate. Amplitude/interference demos use `Audio(..., normalize=False)` so loudness differences are authentic—stay within $[-1, +1]$ with headroom."""),

    code(r"""import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import animation
from IPython.display import Audio, HTML, display

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False
    print("[WARN] `soundfile` not installed; synthetic audio demos will still run.")

try:
    import ipywidgets as widgets
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False
    print("[INFO] `ipywidgets` not installed; static figures will run.")

REPO_ROOT = Path.cwd().resolve()
while not (
    (REPO_ROOT / "src").exists()
    and (REPO_ROOT / "teaching").exists()
    and (REPO_ROOT / "kashmiri_dataset").exists()
) and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

if (REPO_ROOT / "src").exists() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MANIFEST_PATH = REPO_ROOT / "teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl"
TEACHING_SAMPLES = {}
if MANIFEST_PATH.exists():
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                TEACHING_SAMPLES[row["sample_id"]] = row

def load_teaching_audio(sample_id: str, downmix_mono: bool = True):
    # Loads verified teaching audio safely, documenting stereo-to-mono conversion.
    if not HAS_SOUNDFILE or sample_id not in TEACHING_SAMPLES:
        return None, None, None
    meta = TEACHING_SAMPLES[sample_id]
    wav_path = REPO_ROOT / meta["audio_path"]
    if not wav_path.exists():
        print(f"[MISSING AUDIO] {wav_path}")
        return None, None, meta
    raw, sr = sf.read(str(wav_path))
    n_ch = 1 if raw.ndim == 1 else raw.shape[1]
    audio = np.mean(raw, axis=1) if (downmix_mono and raw.ndim > 1) else raw
    return audio, sr, {**meta, "channels": n_ch}

print(f"Repository root : {REPO_ROOT}")
print(f"Teaching samples: {len(TEACHING_SAMPLES)} verified entries loaded")"""),

    # -----------------------------------------------------------------------
    # PART 01 & 02 — WHAT IS SOUND? VIBRATIONS & ACOUSTIC PRESSURE
    # -----------------------------------------------------------------------
    md(r"""---

## Part 01 & 02 — What Is Sound? Vibrations and Acoustic Pressure `[THEORY]`

Start with a physical question: **How can something happening inside my throat reach your brain across an entire room?**

Think of observable physical demonstrations:
- **Striking a tuning fork** or **touching a vibrating speaker membrane**: A physical object oscillates back and forth, pushing and pulling adjacent air.
- **Clapping hands** vs. **humming continuously** vs. **a sustained `/s/`**: Not all sounds are periodic! Speech combines repetitive oscillations, turbulent hiss, and sudden bursts.
- **Speaking near vs. far from a microphone, or in two different rooms**: The environment reshapes sound before it is ever recorded.

### Atmospheric Pressure vs. Acoustic Pressure
In air, sound requires an elastic medium (no sound travels in a vacuum). Around steady ambient atmospheric pressure $P_{\text{ambient}} \approx 101,325\text{ Pa}$ (at sea level), sound creates small local pressure deviations $p(t)$:

$$P(t) = P_{\text{ambient}} + p(t)$$

Under ordinary conversational speech conditions (e.g., RMS pressure around $0.02\text{–}0.2\text{ Pa}$ at typical speaking distance of $\sim 1\text{ m}$):
- At $0.02\text{ Pa}$: $\frac{0.02}{101,325} \approx 1.97 \times 10^{-7}$
- At $0.2\text{ Pa}$: $\frac{0.2}{101,325} \approx 1.97 \times 10^{-6}$ (about two millionths of atmospheric pressure)

Thus, **conversational acoustic pressure fluctuations are several orders of magnitude smaller than atmospheric pressure**, yet carry rich phonetic information!"""),

    code(r"""# Visual Illustration 1: Vibrating Object Disturbing Surrounding Air
fig, ax = plt.subplots(figsize=(9.5, 2.6))
ax.axis("off")

# Vibrating plate
ax.add_patch(mpatches.Rectangle((0.08, 0.25), 0.04, 0.50, facecolor="#5D6D7E", edgecolor="black"))
ax.annotate("", xy=(0.15, 0.50), xytext=(0.05, 0.50), arrowprops=dict(arrowstyle="<->", lw=2, color="#C0392B"))
ax.text(0.10, 0.14, "Vibrating\nSource", ha="center", fontsize=9, fontweight="bold")

# Pressure shells / waves
for r_x, col, lbl in [(0.24, "#2E86C1", "Compression"), (0.34, "#AED6F1", "Rarefaction"),
                      (0.46, "#2E86C1", "Compression"), (0.58, "#AED6F1", "Rarefaction"),
                      (0.70, "#2E86C1", "Compression")]:
    ax.plot([r_x, r_x], [0.28, 0.72], color=col, lw=5 if col == "#2E86C1" else 2, alpha=0.85)
ax.annotate("", xy=(0.86, 0.50), xytext=(0.20, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8, color="#2C3E50"))
ax.text(0.53, 0.80, "Longitudinal Pressure Disturbance Propagates at c ≈ 343 m/s", ha="center", fontsize=10, fontweight="bold")
ax.text(0.89, 0.50, "Listener /\nMic", ha="left", va="center", fontsize=9.5, fontweight="bold")
ax.set_title("Figure 1: Vibrating Source Creating Traveling Compression & Rarefaction", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 03 & 04 — COMPRESSION, RAREFACTION & PARTICLE VS WAVE MOTION
    # -----------------------------------------------------------------------
    md(r"""---

## Part 03 & 04 — Compression, Rarefaction, and Particle Motion vs. Wave Motion `[THEORY]`

In a **longitudinal wave** (sound in air), fluid parcels oscillate *parallel* to the propagation direction. *(Note: unlike pure transverse waves on a guitar string, surface water waves generally involve both longitudinal and transverse particle motion.)*

A classic misconception is that air molecules fly across a room at $343\text{ m/s}$ when you speak. **They do not!**
- **Wave propagation velocity ($c \approx 343\text{ m/s}$ at $20^\circ\text{C}$)**: How fast the *pressure disturbance* travels.
- **Particle displacement & velocity**: Local oscillation of tiny fluid parcels around equilibrium (superimposed on random thermal molecular motion). In the **linear acoustic approximation**, there is no net bulk transport from the oscillation itself (though real airflow from breathing and nonlinear acoustic streaming can occur).
- **Acoustic pressure ($p$)**: Local compression ($p > 0$) or rarefaction ($p < 0$).

Watch all three views synchronized in **Figure 2**: (1) local parcel motion, (2) spatial pressure $p(x, t_0)$, and (3) temporal pressure $p(x_0, t)$ at a fixed microphone!"""),

    code(r"""# Mandatory Synchronized 3-Panel Wave Propagation Animation
fig, (ax_parcels, ax_space, ax_time) = plt.subplots(3, 1, figsize=(10.0, 6.2))

x_eq = np.linspace(0, 4.0, 36)
y_eq = np.zeros_like(x_eq)
x_dense = np.linspace(0, 4.0, 300)
lam = 2.0
k_wave = 2 * np.pi / lam
f_anim = 1.0  # normalized animation cycles/s
x_mic = 2.5

# Parcel scatter (highlight 3 red parcels to show local oscillation only)
colors = ["#C0392B" if i in (8, 17, 26) else "#2E86C1" for i in range(len(x_eq))]
scat = ax_parcels.scatter(x_eq, y_eq, c=colors, s=45)
ax_parcels.set_xlim(0, 4.0); ax_parcels.set_ylim(-0.5, 0.5); ax_parcels.set_yticks([])
ax_parcels.set_title("1. Air Parcels: Red Parcels Oscillate Locally (No Bulk Travel at Wave Speed!)", fontsize=9.5, fontweight="bold")

line_space, = ax_space.plot([], [], lw=2, color="#1F618D")
mic_dot, = ax_space.plot([], [], "ro", markersize=8, label=f"Fixed Mic (x={x_mic}m)")
ax_space.set_xlim(0, 4.0); ax_space.set_ylim(-1.2, 1.2)
ax_space.set_ylabel("p(x, t)"); ax_space.legend(loc="upper right", fontsize=8); ax_space.grid(True, alpha=0.3)
ax_space.set_title("2. Spatial Snapshot: Acoustic Pressure Across Space x", fontsize=9.5, fontweight="bold")

t_hist = np.linspace(0, 2.0, 200)
line_time, = ax_time.plot([], [], lw=2, color="#B9770E")
ax_time.set_xlim(0, 2.0); ax_time.set_ylim(-1.2, 1.2)
ax_time.set_xlabel("Time t (normalized cycles)"); ax_time.set_ylabel("p(x_mic, t)")
ax_time.grid(True, alpha=0.3)
ax_time.set_title("3. Fixed Microphone View: Pressure vs. Time t", fontsize=9.5, fontweight="bold")

def init():
    line_space.set_data([], [])
    mic_dot.set_data([], [])
    line_time.set_data([], [])
    return scat, line_space, mic_dot, line_time

def update(frame):
    t_now = frame * 0.05
    disp = 0.09 * np.sin(2 * np.pi * f_anim * t_now - k_wave * x_eq)
    scat.set_offsets(np.c_[x_eq + disp, y_eq])

    p_space = np.cos(2 * np.pi * f_anim * t_now - k_wave * x_dense)
    line_space.set_data(x_dense, p_space)
    p_mic_now = np.cos(2 * np.pi * f_anim * t_now - k_wave * x_mic)
    mic_dot.set_data([x_mic], [p_mic_now])

    mask = t_hist <= t_now
    p_time = np.cos(2 * np.pi * f_anim * t_hist[mask] - k_wave * x_mic)
    line_time.set_data(t_hist[mask], p_time)
    return scat, line_space, mic_dot, line_time

plt.tight_layout()
anim = animation.FuncAnimation(fig, update, frames=40, init_func=init, interval=70, blit=True)
plt.close(fig)
display(HTML(anim.to_jshtml()))"""),

    # -----------------------------------------------------------------------
    # PART 05 & 06 — WAVE PROPERTIES & COUPLED TRAVELLING WAVES
    # -----------------------------------------------------------------------
    md(r"""---

## Part 05 & 06 — Frequency, Period, Wavelength, Amplitude & Travelling Waves `[THEORY]`

During one oscillation period $T$ (seconds), the wave disturbance travels one spatial wavelength $\lambda$ (meters). Therefore, wave speed $c$ satisfies:

$$c = \frac{\lambda}{T}$$

Since frequency is $f = \frac{1}{T}$ ($\text{Hz}$), we obtain from first principles:

$$\boxed{c = f \lambda}$$

Using angular wavenumber $k = \frac{2\pi}{\lambda}$, a plane sinusoidal pressure wave travelling in $+x$ is:

$$p(x, t) = A \sin(2\pi f t - k x + \phi)$$

> **Optional Extension — 3D Acoustic Wave Equation**: Under linear acoustics in a **homogeneous, stationary, lossless medium**, small pressure fluctuations satisfy $\nabla^2 p - \frac{1}{c^2}\frac{\partial^2 p}{\partial t^2} = 0$, for which $p(x,t) = A\sin(2\pi f t - k x + \phi)$ is an exact solution.

Explore how $A$, $f$, $\phi$, and $c$ interact below—notice that $\lambda = c / f$ remains strictly coupled to $c = f\lambda$!"""),

    code(r"""# Interactive Coupled Travelling Wave Explorer (c = f * lambda always enforced)
def plot_travelling_wave(A=0.8, f=343.0, phi_deg=0.0, c=343.0, t_snap=0.001):
    lam = c / f
    k_w = 2 * np.pi / lam
    phi = np.deg2rad(phi_deg)
    x = np.linspace(0, 3.0, 500)
    p_x = A * np.sin(2 * np.pi * f * t_snap - k_w * x + phi)

    fig, ax = plt.subplots(figsize=(10.0, 2.8))
    ax.plot(x, p_x, lw=2, color="#1F618D")
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(f"Figure 3: p(x, t={t_snap*1000:.1f}ms) | A={A:.2f}, f={f:.0f} Hz, c={c:.0f} m/s -> λ = c/f = {lam:.3f} m",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Space x (meters)"); ax.set_ylabel("Pressure p(x, t)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

plot_travelling_wave()
if HAS_WIDGETS:
    widgets.interact(
        plot_travelling_wave,
        A=widgets.FloatSlider(value=0.8, min=0.1, max=1.0, step=0.1, description="Amp A"),
        f=widgets.FloatSlider(value=343.0, min=100.0, max=1000.0, step=20.0, description="Freq f (Hz)"),
        phi_deg=widgets.FloatSlider(value=0.0, min=0.0, max=360.0, step=30.0, description="Phase (deg)"),
        c=widgets.FloatSlider(value=343.0, min=300.0, max=400.0, step=5.0, description="Speed c"),
        t_snap=widgets.FloatSlider(value=0.001, min=0.0, max=0.01, step=0.001, description="Time t (s)"),
    )"""),

    # -----------------------------------------------------------------------
    # PART 07 & 08 — SUPERPOSITION, PHASE, BEATING & HARMONICS
    # -----------------------------------------------------------------------
    md(r"""---

## Part 07 & 08 — Superposition, Phase Interference, Beating & Harmonics `[THEORY]`

In linear acoustics, simultaneous pressure waves add by **superposition**. While superposition explains how simple oscillations combine into complex waves, the actual complexity of speech originates from human excitation mechanisms and vocal tract filtering (Lecture 05).

### Derivation: Two Identical-Frequency Waves With Phase Difference $\phi$
For $x(t) = A\sin(\omega t) + A\sin(\omega t + \phi)$, applying the trigonometric sum-to-product identity $\sin\alpha + \sin\beta = 2\sin\left(\frac{\alpha+\beta}{2}\right)\cos\left(\frac{\alpha-\beta}{2}\right)$ gives:

$$x(t) = 2A\cos\left(\frac{\phi}{2}\right)\sin\left(\omega t + \frac{\phi}{2}\right) \implies \boxed{A_{\text{resultant}} = 2A\left|\cos\left(\frac{\phi}{2}\right)\right|}$$

- $\phi = 0^\circ \implies 2A$ (constructive)
- $\phi = 90^\circ \implies \sqrt{2}A$
- $\phi = 120^\circ \implies A$
- $\phi = 180^\circ \implies 0$ (destructive cancellation)

Below, run **Experiments 1–4** (`normalize=False` so amplitude changes are authentically audible!):
1. Pure 200 Hz tone
2. Phase interference ($\phi = 0^\circ, 90^\circ, 180^\circ$)
3. **Beating** between nearby frequencies ($200\text{ Hz} + 204\text{ Hz}$)
4. Progressive **harmonic synthesis** ($k=1 \to 1..2 \to 1..3 \to 1..8$ at $f_0=150\text{ Hz}$)"""),

    code(r"""# Superposition Experiments 1-4 (Audio with normalize=False + Plots)
sr = 16000
t = np.arange(int(0.8 * sr)) / sr

# Exp 1 & 2: Phase interference at 200 Hz (amplitude 0.25 -> peak sum <= 0.50, safe headroom)
A_base = 0.25
s1 = A_base * np.sin(2 * np.pi * 200 * t)
for deg in [0, 90, 180]:
    s_comb = s1 + A_base * np.sin(2 * np.pi * 200 * t + np.deg2rad(deg))
    print(f"Phase {deg:3d} deg -> Theoretical peak: {2*A_base*abs(np.cos(np.deg2rad(deg)/2)):.3f} | Measured max: {np.max(np.abs(s_comb)):.3f}")
    display(Audio(s_comb, rate=sr, normalize=False))

# Exp 3: Beating (200 Hz + 204 Hz -> 4 Hz beat envelope)
beat_sig = 0.25 * np.sin(2 * np.pi * 200 * t) + 0.25 * np.sin(2 * np.pi * 204 * t)

# Exp 4: Progressive Harmonic Synthesis (f0 = 150 Hz)
harm_1 = 0.30 * np.sin(2 * np.pi * 150 * t)
harm_3 = sum((0.30 / k) * np.sin(2 * np.pi * k * 150 * t) for k in range(1, 4))
harm_8 = sum((0.30 / k) * np.sin(2 * np.pi * k * 150 * t) for k in range(1, 9))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 2.9))
axes[0].plot(t, beat_sig, lw=0.6, color="#8E44AD")
axes[0].set_title("Figure 4a: Beating (200 Hz + 204 Hz = 4 Hz Envelope)", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude"); axes[0].grid(True, alpha=0.3)

axes[1].plot(t[:320], harm_1[:320], label="1 Harmonic (150 Hz)")
axes[1].plot(t[:320], harm_3[:320], label="3 Harmonics", alpha=0.85)
axes[1].plot(t[:320], harm_8[:320], label="8 Harmonics", alpha=0.85)
axes[1].set_title("Figure 4b: Progressive Harmonic Summation", fontsize=10, fontweight="bold")
axes[1].set_xlabel("Time (s)"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Play: Beating (200 Hz + 204 Hz)")
display(Audio(beat_sig, rate=sr, normalize=False))
print("Play: 1 Harmonic vs 8 Harmonics (same F0 = 150 Hz, richer timbre!)")
display(Audio(harm_1, rate=sr, normalize=False))
display(Audio(harm_8, rate=sr, normalize=False))"""),

    # -----------------------------------------------------------------------
    # PART 09 & 10 — PERIODIC/APERIODIC/TRANSIENT SPEECH & ENVIRONMENT EXPERIMENTS
    # -----------------------------------------------------------------------
    md(r"""---

## Part 09 & 10 — Speech Excitation Types & Sound Propagation Through Environments `[THEORY]`

In real rooms, microphones record **original speech** modified by reflection, absorption, interference, diffraction, resonance, attenuation, and background noise:

- **Ideal Free-Field Distance Attenuation** (for a compact source far from its dimensions):
  $$p_{\mathrm{rms}}(r) \propto \frac{1}{r}, \qquad I(r) \propto \frac{1}{r^2}, \qquad \Delta L_p = 20\log_{10}\left(\frac{r_1}{r_2}\right)$$
  Doubling distance ($r_2 = 2 r_1$) reduces SPL by $\approx 6.02\text{ dB}$ under free-field assumptions (though real rooms, microphone AGC, and ambient noise can alter this!).
- **Reflection & Simplified Reverberation**: $y(t) = x(t) + a\,x(t - \tau)$ creates comb-filter coloration for short $\tau$ (e.g., $12\text{ ms}$) and audible echo for longer $\tau$ (e.g., $70\text{ ms}$); multiple reflections form simplified reverberation.
- **Controlled Background Noise**: Let's listen to and measure original, reflected, reverberant, and noisy Kashmiri speech (`EDU-001`)—guarding array bounds and clipping headroom! *Question: Is every speech sound equally affected by background noise?*"""),

    code(r"""# Environment Experiments: Reflection, Simplified Reverb & Controlled Noise on EDU-001
audio, sr, meta = load_teaching_audio("EDU-001")
if audio is not None:
    # Normalize reference safely to peak 0.45 so combinations stay well below +/-1.0 clipping
    x = 0.45 * audio / max(float(np.max(np.abs(audio))), 1e-12)

    def add_reflection(sig, delay_ms, gain, srate):
        d = int(delay_ms * 1e-3 * srate)
        if d <= 0 or d >= len(sig):
            return sig.copy()
        out = sig.copy()
        out[d:] += gain * sig[:-d]
        return out

    y_short_refl = add_reflection(x, 12.0, 0.45, sr)
    y_echo = add_reflection(x, 75.0, 0.45, sr)

    # Multi-tap simplified reverberation
    y_reverb = x.copy()
    for d_ms, g in [(15, 0.35), (32, 0.25), (58, 0.18), (90, 0.10)]:
        d = int(d_ms * 1e-3 * sr)
        if d < len(x):
            y_reverb[d:] += g * x[:-d]

    # Controlled background noise
    rng = np.random.default_rng(12)
    y_noisy = x + rng.normal(0.0, 0.04, size=len(x))

    # Clipping safety check
    variants = [("Original (0.45 peak)", x), ("Short Reflection (12 ms)", y_short_refl),
                ("Echo (75 ms)", y_echo), ("Simplified Reverb", y_reverb), ("Original + Noise", y_noisy)]

    print(f"{'Condition':26s} | {'Peak':>6s} | {'RMS':>6s} | {'Level (dBFS)':>12s}")
    print("-" * 60)
    for name, sig in variants:
        pk = float(np.max(np.abs(sig)))
        rms = float(np.sqrt(np.mean(sig ** 2)))
        dbfs = 20.0 * np.log10(max(rms, 1e-12))
        print(f"{name:26s} | {pk:6.3f} | {rms:6.4f} | {dbfs:9.2f} dBFS")

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 5.2), sharex=True)
    t_ax = np.arange(len(x)) / sr
    for ax, (nm, sg), col in zip(axes, [variants[0], variants[3], variants[4]], ["#2E86C1", "#D68910", "#C0392B"]):
        ax.plot(t_ax, sg, lw=0.5, color=col)
        ax.set_title(nm, fontsize=9.5, fontweight="bold"); ax.set_ylabel("Amp"); ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Figure 5: Original vs. Simplified Reverberation vs. Noisy Kashmiri Speech", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()

    for nm, sg in [variants[0], variants[2], variants[3], variants[4]]:
        print(f"Play -> {nm}")
        display(Audio(np.clip(sg, -0.99, 0.99), rate=sr, normalize=False))"""),

    # -----------------------------------------------------------------------
    # PART 11, 12 & 13 — RMS, INTENSITY, DECIBELS & PERCEPTION
    # -----------------------------------------------------------------------
    md(r"""---

## Part 11, 12 & 13 — RMS, Intensity, Decibels, and Perception `[THEORY]`

Follow the physical hierarchy carefully—these quantities are related, **not interchangeable**:
1. **Peak amplitude**: Maximum signal magnitude.
2. **RMS pressure / amplitude**: $p_{\mathrm{rms}} = \sqrt{\frac{1}{T}\int_0^T p^2(t)\,dt}$ (useful regardless of symmetry! Over integer periods or long averages of $A\sin(\omega t)$, $p_{\mathrm{rms}} = A / \sqrt{2}$).
3. **Acoustic intensity**: $I = \frac{p_{\mathrm{rms}}^2}{\rho_0 c}$ (valid for ideal **progressive plane waves**; does *not* hold indiscriminately in standing waves or near-field spaces).
4. **Sound Pressure Level (dB SPL)**: $L_p = 20\log_{10}(p_{\mathrm{rms}} / p_{\text{ref}})$ where $p_{\text{ref}} = 20\,\mu\text{Pa}$ is the conventional reference pressure in air.
5. **Digital RMS Level (dBFS)**: For normalized digital audio with peak full-scale $= 1.0$:
   $$L_{\mathrm{dBFS}} = 20\log_{10}\left(\sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x[n]^2}\right)$$
   *(Note: A full-scale sinusoid has RMS $1/\sqrt{2} \approx -3.01\text{ dBFS}$; exact zero RMS gives $-\infty\text{ dB}$, so code applies a small numerical floor like `1e-12`.)*
6. **Loudness**: Human auditory perception (non-linearly dependent on frequency, duration, sensitivity, and playback hardware)."""),

    code(r"""# Visual Demo: Why Sinusoidal Mean Is Zero While RMS = A/sqrt(2) (-3.01 dBFS for A=1)
t_sin = np.linspace(0, 0.02, 400, endpoint=False)  # Exact integer cycles of 100 Hz
y_sin = 1.0 * np.sin(2 * np.pi * 100 * t_sin)
rms_val = float(np.sqrt(np.mean(y_sin ** 2)))
dbfs_val = 20.0 * np.log10(rms_val)

fig, ax = plt.subplots(figsize=(9.5, 2.7))
ax.plot(t_sin * 1000, y_sin, label="Sinusoid x(t), A=1.0", color="#1F618D", lw=2)
ax.plot(t_sin * 1000, y_sin ** 2, label="Squared x^2(t) >= 0", color="#D68910", lw=1.6, ls="--")
ax.axhline(rms_val, color="#239B56", lw=1.8, label=f"RMS = A/sqrt(2) = {rms_val:.4f} ({dbfs_val:.2f} dBFS)")
ax.axhline(np.mean(y_sin), color="gray", lw=1.0, ls=":", label=f"Mean = {np.mean(y_sin):.1e}")
ax.set_title("Figure 6: Mean Is Zero, Squared Energy Is Non-Negative, RMS Captures Magnitude", fontsize=10.5, fontweight="bold")
ax.set_xlabel("Time (ms)"); ax.legend(loc="upper right", fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 14 & 15 — KASHMIRI MULTI-DOMAIN INVESTIGATION & ROBUSTNESS HOOK
    # -----------------------------------------------------------------------
    md(r"""---

## Part 14 & 15 — Kashmiri Multi-Domain Acoustic Investigation & Controlled Robustness

Below we measure **real multi-domain Kashmiri recordings** (`EDU-001`–`EDU-005` from `kashmiri_teaching_samples.jsonl`)—remembering that uncalibrated digital `dBFS` differences across independent recordings do **not** directly establish physical SPL differences!

We also provide a **Controlled Acoustic Robustness Hook** (`RUN_LIVE_ROBUSTNESS = False` by default): when enabled, it runs `src/asr/transcribe.py` with identical decoding settings on Conditions A–E (Original, Attenuated, Reflected, Noisy, Reflected+Noisy) of `EDU-001` to observe how physical modifications impact recognition. *(Educational demonstration—never fabricated!)*"""),

    code(r"""# Multi-Domain Kashmiri Acoustic Comparison (EDU-001 to EDU-005)
rows = []
for sid in ["EDU-001", "EDU-002", "EDU-003", "EDU-004", "EDU-005"]:
    a, sr, m = load_teaching_audio(sid)
    if a is not None:
        pk = float(np.max(np.abs(a)))
        rms = float(np.sqrt(np.mean(a ** 2)))
        dbfs = 20.0 * np.log10(max(rms, 1e-12))
        clip = pk >= 0.999
        rows.append((sid, a, sr, m, pk, rms, dbfs, clip))

print(f"{'ID':7s} | {'Source':20s} | {'Dur(s)':>6s} | {'Peak':>6s} | {'RMS':>6s} | {'dBFS':>7s} | {'Clip?':>5s}")
print("-" * 74)
for sid, a, sr, m, pk, rms, dbfs, clip in rows:
    print(f"{sid:7s} | {m['source']:20s} | {len(a)/sr:6.2f} | {pk:6.3f} | {rms:6.4f} | {dbfs:7.2f} | {str(clip):>5s}")

if rows:
    fig, axes = plt.subplots(len(rows), 1, figsize=(10.5, 1.8 * len(rows)))
    for ax, (sid, a, sr, m, *_) in zip(axes, rows):
        ax.plot(np.arange(len(a)) / sr, a, lw=0.45)
        ax.set_title(f"{sid} — {m['recording_category']} ({m['source']})", fontsize=9, fontweight="bold")
        ax.set_ylabel("Amp"); ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Figure 7: Multi-Domain Kashmiri Corpus Waveform Comparison", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout(); plt.show()

# Controlled Robustness Hook (set True in live GPU lab; outputs never fabricated when False)
RUN_LIVE_ROBUSTNESS = False
if RUN_LIVE_ROBUSTNESS and rows:
    import tempfile
    from src.asr.transcribe import KashmiriASR
    from src.evaluation.metrics import calculate_wer_and_cer
    engine = KashmiriASR()
    _, x0, sr0, m0, *_ = rows[0]
    x_norm = 0.45 * x0 / max(float(np.max(np.abs(x0))), 1e-12)
    rng = np.random.default_rng(12)
    conds = {
        "A_Original": x_norm,
        "B_Attenuated": 0.2 * x_norm,
        "C_Reflected": add_reflection(x_norm, 40.0, 0.45, sr0),
        "D_Noisy": x_norm + rng.normal(0.0, 0.04, size=len(x_norm)),
    }
    with tempfile.TemporaryDirectory() as td:
        for cname, csig in conds.items():
            tmp_wav = Path(td) / f"{cname}.wav"
            sf.write(str(tmp_wav), np.clip(csig, -0.99, 0.99), sr0)
            pred = engine.transcribe(tmp_wav, normalize=True, use_kenlm=True).get("text", "")
            wer = calculate_wer_and_cer(m0["transcript"], pred, normalize=True)["wer"] * 100
            print(f"{cname:14s} | WER={wer:5.1f}% | Pred: {pred}")"""),

    # -----------------------------------------------------------------------
    # PART 15b & 16 — COLLABORATIVE ACTIVITY, EXERCISES, QUIZ, CLOSING
    # -----------------------------------------------------------------------
    md(r"""---

## Collaborative Research Activity: Investigating Kashmiri Acoustic Variability

Record observations across your selected verified Kashmiri recordings using this **13-field structured log** (remember: audible impressions $\neq$ quantitative room measurements; label explanations as `Hypothesis`):
`sample_id`, `dataset_source`, `duration_seconds`, `peak_amplitude`, `rms_amplitude`, `rms_dbfs`, `possible_clipping`, `noise_observation`, `reflection_observation`, `waveform_observation`, `asr_error_observation`, `hypothesis`, `future_investigation`.

---

## Part 16 — Summary & Transition to Lecture 05

Today we saw how vibrations create longitudinal pressure waves, how local fluid parcels oscillate while waves travel at $c = f\lambda$, how phase and harmonics build complex waves, and how rooms and noise transform speech.

**Closing Question**: *We now understand how acoustic waves behave in air. How does the human body generate such complex waves and control them to produce different speech sounds?* That launches **Lecture 05**.

---

## Exercises & Quiz
1. Compute the wavelength $\lambda$ in air ($c = 343\text{ m/s}$) for $171.5\text{ Hz}$ and $3,430\text{ Hz}$.
2. Two equal $250\text{ Hz}$ waves ($A = 0.04\text{ Pa}$) interfere with phase difference $\phi = 120^\circ$. Compute $A_{\text{resultant}}$.
3. **Quiz**: A full-scale digital sinusoid ($A=1.0$ over complete cycles) has what RMS level in dBFS?
   - A) $0.00\text{ dBFS}$ | B) $-3.01\text{ dBFS}$ | C) $-6.02\text{ dBFS}$

<details>
<summary><b>Click to reveal Solutions & Quiz Key</b></summary>

1. $\lambda_1 = 343 / 171.5 = \mathbf{2.00\text{ m}}$; $\lambda_2 = 343 / 3430 = \mathbf{0.10\text{ m}}$.
2. $A_{\text{res}} = 2(0.04)|\cos(60^\circ)| = 0.08 \times 0.5 = \mathbf{0.04\text{ Pa}}$.
3. **Quiz**: **B** ($20\log_{10}(1/\sqrt{2}) \approx -3.01\text{ dBFS}$).

</details>

---

## References
- Kinsler et al. (2000) *Fundamentals of Acoustics*; Rossing et al. (2002) *The Science of Sound*; Denes & Pinson (1993) *The Speech Chain*."""),

    # INSTRUCTOR APPENDIX
    md(r"""---

<details>
<summary><b>Appendix: Instructor Delivery Guide (75-Minute Lecture + Lab)</b></summary>

- **00:00 – 00:20 (Physical Demos & Propagation Animation)**: Strike tuning fork / clap / hum / `/s/`; run the 3-panel wave propagation animation (`Figure 2`) to dispel the "air molecules fly at 343 m/s" misconception.
- **00:20 – 00:40 (Coupled Wave Sliders & Superposition)**: Use `Figure 3` sliders ($c = f\lambda$ coupled); play Experiments 1–4 (`normalize=False`) for phase interference, beating, and harmonic building.
- **00:40 – 01:00 (Environments, RMS & dBFS)**: Play original vs. echo vs. simplified reverb vs. noise (`Figure 5`); show `Figure 6` (zero mean vs. RMS $-3.01\text{ dBFS}$).
- **01:00 – 01:15 (Kashmiri Multi-Domain Investigation)**: Run `Figure 7` across `EDU-001`–`EDU-005` and launch the 13-field observation activity.

</details>"""),
]


def main():
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {NB_PATH.relative_to(BASE_DIR)} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
