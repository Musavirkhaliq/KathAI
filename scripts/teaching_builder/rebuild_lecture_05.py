#!/usr/bin/env python3
"""Builder script for Lecture 05: Biology of Speech Production and Source-Filter Theory.

Generates a teaching-ready and book-ready Jupyter notebook at:
  teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/lecture_05.ipynb
"""

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_NB = (
    REPO_ROOT
    / "teaching"
    / "modules"
    / "module_02_speech_and_audio"
    / "lecture_05_biology_of_speech_production_and_source_filter"
    / "lecture_05.ipynb"
)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook():
    cells = []

    # -------------------------------------------------------------------------
    # HEADER & ROADMAP
    # -------------------------------------------------------------------------
    cells.append(md(r"""
# Lecture 05: Biology of Speech Production and Source-Filter Theory

**Module 02 — Speech Physics, Biology, and Signal Representation**  
**Prerequisites:** Module 01 (Human Communication, ASR Formulation, Kashmiri Research Context) and [Lecture 04: Physics of Sound and Acoustic Waves](../lecture_04_physics_of_sound_and_waves/lecture_04.ipynb).  
**Strictly Deferred (Do Not Derive Here):** Fourier transform mathematics, digital filter design/coefficients, convolution derivations, pitch-tracking algorithms (Module 03), and the complete Kashmiri phonological inventory (Module 04).

---

### Learning Objectives
By the end of this lecture, you will be able to:
1. **Experience and classify** the biological mechanisms inside your own body that generate periodic, turbulent, and transient speech sounds.
2. **Explain the three coupled physiological subsystems** of speech production: respiration (power supply), phonation (laryngeal sound source), and articulation (vocal tract filter).
3. **Describe myoelastic–aerodynamic phonation**, including variable glottal closure, vertical phase difference, and mucosal wave propagation.
4. **Apply the linear Source-Filter model** $S(f) = E(f)\,H(f)\,R(f)$ to separate glottal fundamental frequency $F_0 = 1/T_0$ from vocal tract resonances ($F_1, F_2, F_3$).
5. **Derive and explore the quarter-wave resonator approximation** $F_n = \frac{(2n-1)c}{4L}$ for an idealized uniform closed–open vocal tract tube.
6. **Connect articulatory mechanics** (vowel space, consonant place/manner, nasalization, palatalization, aspiration, coarticulation) to real **Kashmiri speech** waveforms and ASR challenges.
"""))

    # -------------------------------------------------------------------------
    # SETUP CELL
    # -------------------------------------------------------------------------
    cells.append(code(r"""
# Environment & portable repository setup
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import animation
from scipy import signal
from IPython.display import Audio, display, HTML
import ipywidgets as widgets

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Locate repository root portably
REPO_ROOT = Path.cwd().resolve()
while REPO_ROOT != REPO_ROOT.parent:
    if (REPO_ROOT / "src").exists() and (REPO_ROOT / "teaching").exists() and (REPO_ROOT / "kashmiri_dataset").exists():
        break
    REPO_ROOT = REPO_ROOT.parent
else:
    raise RuntimeError("Could not locate repository root containing src/, teaching/, and kashmiri_dataset/.")

MANIFEST_PATH = REPO_ROOT / "teaching" / "datasets_for_teaching" / "kashmiri_teaching_samples.jsonl"
PRED_PATH = (
    REPO_ROOT
    / "kashmiri_dataset"
    / "experiments"
    / "stage23_acoustic_lm_interaction"
    / "evaluation"
    / "dev_c_clean_e2201_temp108_predictions.jsonl"
)

print(f"Repository root : {REPO_ROOT}")
print(f"Manifest exists : {MANIFEST_PATH.exists()}")
print(f"Predictions file: {PRED_PATH.exists()}")
"""))

    # -------------------------------------------------------------------------
    # PART 01: START WITH YOUR OWN BODY AS AN ACOUSTIC INSTRUMENT
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 01 — Physical Warm-Up: Your Body as an Acoustic Instrument

In [Lecture 04](../lecture_04_physics_of_sound_and_waves/lecture_04.ipynb), we studied how pressure waves travel through air. Before drawing a single equation today, perform **four 5-second experiments on yourself** right now:

1. **Place two fingers gently on the front of your throat** (the thyroid cartilage / "Adam's apple") and sustain `/z/` (*zoo*) vs. `/s/` (*sue*).  
   - *Observe:* You feel strong mechanical vibration during `/z/` and **no laryngeal vibration** during `/s/`.
2. **Hold your palm 3 cm in front of your mouth** and say `/pɑ/` (*pa*) vs. `/pʰɑ/` (strongly aspirated *p-ha*) or `/s/`.  
   - *Observe:* You feel a sharp burst of air on `/pʰɑ/` and a steady turbulent jet on `/s/`.
3. **Hum `/m/` while gently pinching your nostrils closed.**  
   - *Observe:* The sound stops abruptly! Why? Because for `/m/`, the oral cavity is sealed at the lips and acoustic energy exits **only through the nose**.
4. **Say `/i/` (*ee*) and glide smoothly to `/u/` (*oo*)** while noticing your tongue height and lip rounding, then glide to `/ɑ/` (*ah*).  
   - *Observe:* Your larynx can stay on the exact same musical pitch while the **sound quality (vowel identity)** transforms completely.

These four physical observations reveal the entire architecture of human speech: **airflow power**, **sound generation (sources)**, and **acoustic shaping (filters)**.
"""))

    # -------------------------------------------------------------------------
    # PART 02 & 03: ANATOMICAL OVERVIEW & THREE SUBSYSTEMS
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 02 & 03 — The Vocal Apparatus and Its Three Functional Subsystems

Human speech production is an evolutionary repurposing of organs built primarily for **breathing** and **swallowing**. Acoustically and physiologically, we organize the vocal apparatus into **three interacting subsystems**:

| Subsystem | Key Anatomical Structures | Primary Physical Role |
|---|---|---|
| **1. Respiratory System** *(Power Supply)* | Lungs, diaphragm, external/internal intercostal muscles, abdominal muscles, trachea | Establishes subglottal air pressure $P_{\text{sub}}$ and sustained airflow during speech exhalation |
| **2. Phonatory System** *(Laryngeal Source)* | Larynx (thyroid, cricoid, arytenoid cartilages), vocal folds, glottis | Converts steady DC airflow into rapid AC pressure pulses (voicing) or glottal turbulence |
| **3. Articulatory System** *(Acoustic Filter & Secondary Sources)* | Pharynx, velum (soft palate), nasal cavity, tongue (tip, blade, body, root), hard palate, alveolar ridge, teeth, lips | Shapes resonances of the air column and forms constrictions/closures for consonants |

### Scientific Correction: How Speech Respiration Really Works
Quiet breathing uses passive elastic recoil of the lungs and rib cage for exhalation. **Speech exhalation is actively regulated**:
- During **inhalation**, the diaphragm contracts downward and external intercostals expand the rib cage, lowering lung pressure below atmospheric pressure.
- At the start of a long utterance, **passive elastic recoil** of the expanded lungs/thorax actually creates *too much* pressure, so inspiratory muscles briefly *check* (brake) the recoil to keep subglottal pressure steady.
- As lung volume falls below resting level, **internal intercostals and abdominal muscles** actively contract to sustain steady subglottal pressure ($P_{\text{sub}} \approx 5\text{–}10\text{ cm H}_2\text{O}$ for conversational speech).

Let us draw a clean anatomical schematic of the vocal tract and the three-subsystem block diagram.
"""))

    cells.append(code(r"""
# Anatomical & Functional Diagrams: Sagittal Vocal Apparatus + Three Subsystems
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

# --- Left: Simplified Mid-Sagittal Vocal Apparatus Schematic ---
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.axis("off")
ax1.set_title("Mid-Sagittal Schematic of the Human Vocal Apparatus", fontsize=12, fontweight="bold")

# Nasal cavity
nasal = patches.Polygon([[2.5, 6.8], [5.8, 7.2], [7.2, 6.2], [6.8, 5.5], [3.0, 5.5]],
                        closed=True, fc="#dceefb", ec="#2b6cb0", lw=1.8)
ax1.add_patch(nasal)
ax1.text(4.7, 6.35, "Nasal Cavity", ha="center", va="center", fontsize=9.5, color="#1a365d", fontweight="bold")

# Oral cavity & Hard palate
oral = patches.Polygon([[2.2, 4.9], [6.6, 4.9], [6.6, 3.6], [2.4, 3.6]],
                       closed=True, fc="#fefcbf", ec="#b7791f", lw=1.6)
ax1.add_patch(oral)
ax1.plot([3.0, 5.8], [5.0, 5.0], color="#744210", lw=3)
ax1.text(4.4, 5.22, "Hard Palate", ha="center", fontsize=8.5, color="#744210")

# Velum (soft palate) - shown lowered/raised dashed
ax1.plot([5.8, 6.8], [5.0, 4.5], color="#c53030", lw=3, label="Velum (raised = oral)")
ax1.plot([5.8, 6.5], [5.0, 4.0], color="#c53030", lw=2, ls="--", label="Velum (lowered = nasal)")
ax1.text(6.65, 5.05, "Velum", fontsize=8.5, color="#9b2c2c", fontweight="bold")

# Tongue
tongue = patches.Ellipse((4.2, 3.95), 3.0, 1.05, fc="#feb2b2", ec="#9b2c2c", lw=1.6)
ax1.add_patch(tongue)
ax1.text(4.2, 3.95, "Tongue (Tip / Blade / Body)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#742a2a")

# Lips & Teeth
ax1.add_patch(patches.Rectangle((2.05, 4.55), 0.25, 0.5, fc="#fc8181", ec="#742a2a"))
ax1.add_patch(patches.Rectangle((2.05, 3.45), 0.25, 0.5, fc="#fc8181", ec="#742a2a"))
ax1.text(1.5, 4.25, "Lips &\nTeeth", ha="right", va="center", fontsize=8.5)
ax1.annotate("", xy=(1.0, 4.25), xytext=(2.0, 4.25), arrowprops=dict(arrowstyle="->", lw=2, color="#2b6cb0"))
ax1.annotate("", xy=(1.2, 6.2), xytext=(2.4, 6.2), arrowprops=dict(arrowstyle="->", lw=1.8, ls="--", color="#2b6cb0"))
ax1.text(0.85, 6.2, "Nasal\nradiation", ha="right", va="center", fontsize=8, color="#2b6cb0")
ax1.text(0.85, 4.25, "Oral\nradiation", ha="right", va="center", fontsize=8, color="#2b6cb0")

# Pharynx
pharynx = patches.Rectangle((6.6, 2.2), 1.0, 3.3, fc="#e9d8fd", ec="#553c9a", lw=1.6)
ax1.add_patch(pharynx)
ax1.text(7.1, 3.85, "Pharynx", rotation=90, ha="center", va="center", fontsize=9, color="#44337a", fontweight="bold")

# Larynx & Vocal Folds
larynx = patches.Rectangle((6.45, 1.35), 1.3, 0.85, fc="#fed7d7", ec="#c53030", lw=2)
ax1.add_patch(larynx)
ax1.plot([6.55, 7.65], [1.78, 1.78], color="#742a2a", lw=2.5)
ax1.text(7.1, 1.55, "Vocal Folds", ha="center", va="center", fontsize=8, fontweight="bold", color="#742a2a")
ax1.text(8.0, 1.78, "Larynx\n(Glottis)", va="center", fontsize=8.5, color="#9b2c2c")

# Trachea & Lungs
trachea = patches.Rectangle((6.7, 0.5), 0.8, 0.85, fc="#edf2f7", ec="#4a5568", lw=1.5)
ax1.add_patch(trachea)
ax1.text(7.1, 0.92, "Trachea", ha="center", va="center", fontsize=8)
ax1.annotate("", xy=(7.1, 1.3), xytext=(7.1, 0.2), arrowprops=dict(arrowstyle="->", lw=2.2, color="#2f855a"))
ax1.text(8.0, 0.45, "Airflow from Lungs\n(Subglottal Pressure)", va="center", fontsize=8.5, color="#276749")
ax1.legend(loc="lower left", fontsize=8, frameon=True)

# --- Right: Three-Subsystem Block Diagram ---
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 10)
ax2.axis("off")
ax2.set_title("Three-Subsystem Speech Production Model", fontsize=12, fontweight="bold")

boxes = [
    (1.2, 1.0, 7.6, 1.8, "#c6f6d5", "#276749", "1. RESPIRATORY SYSTEM (Power Supply)\nLungs, Diaphragm, Intercostals\nGenerates steady subglottal pressure P_sub"),
    (1.2, 4.0, 7.6, 1.8, "#fed7d7", "#9b2c2c", "2. PHONATORY SYSTEM (Laryngeal Source)\nVocal Folds & Glottis\nConverts DC airflow -> pulses E(f) or noise"),
    (1.2, 7.0, 7.6, 1.9, "#bee3f8", "#2b6cb0", "3. ARTICULATORY SYSTEM (Filter + Secondary Sources)\nPharynx, Velum, Tongue, Lips\nShapes resonances H(f) + bursts/fricatives"),
]
for x, y, w, h, fc, ec, label in boxes:
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", fc=fc, ec=ec, lw=2)
    ax2.add_patch(box)
    ax2.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1a202c")

ax2.annotate("", xy=(5.0, 3.9), xytext=(5.0, 2.95), arrowprops=dict(arrowstyle="->", lw=2.5, color="#2d3748"))
ax2.annotate("", xy=(5.0, 6.9), xytext=(5.0, 5.95), arrowprops=dict(arrowstyle="->", lw=2.5, color="#2d3748"))
ax2.annotate("", xy=(5.0, 9.85), xytext=(5.0, 9.05), arrowprops=dict(arrowstyle="->", lw=2.5, color="#2b6cb0"))
ax2.text(5.25, 9.45, "Radiated Speech S(f)", va="center", fontsize=9, fontweight="bold", color="#2b6cb0")

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 04: PHONATION & MYOELASTIC-AERODYNAMIC THEORY + ANIMATION
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 04 — Phonation: Myoelastic–Aerodynamic Theory & Vocal Fold Oscillation

Inside the larynx lie the **vocal folds** (two multi-layered bands of muscle, ligament, and soft mucosal cover). The space between them is the **glottis**.

- **Quiet breathing / voiceless `/s, f, k/`:** Arytenoid cartilages rotate outward (**abduction**), opening the glottis wide so air passes freely without oscillation.
- **Voiced speech `/a, z, m/`:** Arytenoid cartilages bring the vocal folds close together (**adduction**). Note carefully: **glottal closure is variable and often incomplete** (for example, in breathy phonation or a posterior glottal chink), not a rigid binary switch.

### How Self-Sustained Oscillation Works (Myoelastic–Aerodynamic Theory)
Vocal fold vibration is **not** driven by rapid nerve impulses twitching at 120–250 Hz! Instead, steady lung pressure drives a **passive aero-elastic cycle**:
1. **Pressure buildup:** With the folds approximated, subglottal pressure $P_{\text{sub}}$ builds beneath them.
2. **Bottom-to-top opening (vertical phase difference):** $P_{\text{sub}}$ pushes the **lower edge** of the vocal folds apart first, followed slightly later by the **upper edge**.
3. **Airflow pulse & mucosal wave:** Air accelerates through the opening glottis; a rippling **mucosal wave** travels upward along the pliable vocal fold cover.
4. **Closing phase & asymmetric pressure:** Because of the **vertical phase difference**, the glottis forms a *convergent* channel while opening (higher intraglottal pressure pushing folds outward) and a *divergent* channel while closing (lower intraglottal pressure). Combined with elastic restoring forces of the vocal fold tissue (and a secondary aerodynamic Bernoulli contribution in the narrowest constriction), the lower edge snaps back first, followed by the upper edge, shutting off airflow cleanly and repeating the cycle.

> **Important Scientific Caveat:** Older textbooks sometimes attribute glottal closing almost entirely to the Bernoulli effect. Modern laryngeal physics shows that **vertical phase difference, tissue elasticity, and asymmetric opening/closing pressure profiles** are essential—without a vertical phase difference, a purely symmetric Bernoulli force cannot sustain net energy transfer into oscillation!

Let us visualize **breathing vs. phonation** and **animate the vocal-fold oscillation cycle** with vertical phase difference.
"""))

    cells.append(code(r"""
# Static Comparison (Breathing vs Phonation) + Animated Vocal Fold Oscillation Cycle
fig_glottis, (ax_b, ax_p) = plt.subplots(1, 2, figsize=(9.5, 3.6))
for ax, title, gap in [(ax_b, "Abducted Glottis (Breathing / Voiceless)", 0.38),
                       (ax_p, "Adducted Glottis (Voiced Phonation)", 0.04)]:
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ring = patches.Circle((0, 0), 1.0, fc="#edf2f7", ec="#4a5568", lw=2)
    ax.add_patch(ring)
    left_fold = patches.Polygon([[-0.85, 0.25], [-gap, 0.75], [-gap, -0.75], [-0.85, -0.25]],
                                fc="#feb2b2", ec="#9b2c2c", lw=1.8)
    right_fold = patches.Polygon([[0.85, 0.25], [gap, 0.75], [gap, -0.75], [0.85, -0.25]],
                                 fc="#feb2b2", ec="#9b2c2c", lw=1.8)
    ax.add_patch(left_fold)
    ax.add_patch(right_fold)
    glottis = patches.Polygon([[-gap, 0.75], [gap, 0.75], [gap, -0.75], [-gap, -0.75]],
                              fc="#1a202c", ec="none")
    ax.add_patch(glottis)
    ax.text(0, -1.08, "Anterior (Thyroid)" if gap > 0.1 else "Narrowed Glottis + Mucosal Wave",
            ha="center", fontsize=8.5, color="#2d3748")

plt.tight_layout()
plt.show()

# Coronal Cross-Section Animation of Vocal Folds (Vertical Phase Difference)
fig_anim, (ax_cor, ax_flow) = plt.subplots(1, 2, figsize=(10.5, 3.8))
phases = np.linspace(0, 2 * np.pi, 36, endpoint=False)

# Precompute simplified glottal area & airflow pulse
def glottal_edges(phi):
    # Lower edge leads upper edge by ~60 deg (vertical phase difference)
    low = max(0.0, np.sin(phi)) * 0.28
    up = max(0.0, np.sin(phi - np.pi / 3.0)) * 0.28
    return low, up

flow_vals = [0.5 * (glottal_edges(p)[0] + glottal_edges(p)[1]) for p in phases]

def update_frame(i):
    phi = phases[i]
    low, up = glottal_edges(phi)
    ax_cor.clear()
    ax_cor.set_xlim(-1.2, 1.2)
    ax_cor.set_ylim(-0.2, 1.4)
    ax_cor.axis("off")
    ax_cor.set_title("Coronal View: Vertical Phase Difference", fontsize=10.5, fontweight="bold")

    # Left & Right vocal folds
    lf = patches.Polygon([[-1.1, 0.2], [-low, 0.25], [-up, 0.85], [-1.1, 0.9]],
                         fc="#feb2b2", ec="#9b2c2c", lw=2)
    rf = patches.Polygon([[1.1, 0.2], [low, 0.25], [up, 0.85], [1.1, 0.9]],
                         fc="#feb2b2", ec="#9b2c2c", lw=2)
    ax_cor.add_patch(lf)
    ax_cor.add_patch(rf)
    ax_cor.text(0, 0.03, f"P_sub pushes lower edge first  |  phase={np.degrees(phi):3.0f} deg",
                ha="center", fontsize=8.5, color="#276749", fontweight="bold")
    if low + up > 0.06:
        ax_cor.annotate("", xy=(0, 1.25), xytext=(0, 0.15),
                        arrowprops=dict(arrowstyle="->", lw=2.2, color="#2b6cb0"))
        ax_cor.text(0.08, 1.15, "Airflow pulse", fontsize=8.5, color="#2b6cb0")

    ax_flow.clear()
    ax_flow.plot(np.degrees(phases), flow_vals, color="#cbd5e0", lw=2)
    ax_flow.plot(np.degrees(phases[:i+1]), flow_vals[:i+1], color="#2b6cb0", lw=2.5)
    ax_flow.scatter([np.degrees(phi)], [flow_vals[i]], color="#c53030", s=55, zorder=5)
    ax_flow.set_xlim(0, 360)
    ax_flow.set_ylim(-0.02, 0.32)
    ax_flow.set_xlabel("Glottal Cycle Phase (degrees)")
    ax_flow.set_ylabel("Glottal Volume Velocity (a.u.)")
    ax_flow.set_title("Resulting Periodic Glottal Pulse", fontsize=10.5, fontweight="bold")

ani = animation.FuncAnimation(fig_anim, update_frame, frames=len(phases), interval=90)
plt.close(fig_anim)
display(HTML(ani.to_jshtml()))
"""))

    # -------------------------------------------------------------------------
    # PART 05: FUNDAMENTAL FREQUENCY F0 = 1 / T0 & LISTENING
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 05 — Fundamental Period $T_0$, Fundamental Frequency $F_0$, and Pitch

Each complete opening-and-closing cycle of the vocal folds takes a **fundamental period** $T_0$ (in seconds). Its reciprocal is the **fundamental frequency**:

$$F_0 = \frac{1}{T_0} \quad (\text{Hz})$$

### What Controls $F_0$?
Unlike a simple uniform guitar string, vocal fold $F_0$ depends on an interplay of **muscular tension**, **vibrating length**, **effective tissue mass/thickness**, and **aerodynamic driving pressure** ($P_{\text{sub}}$):
- Stretching and thinning the folds (via the cricothyroid muscle) raises stiffness-to-mass ratio and increases $F_0$.
- Relaxing and thickening the folds lowers $F_0$.
- Typical conversational ranges: adult male $\approx 85\text{–}155\text{ Hz}$, adult female $\approx 165\text{–}255\text{ Hz}$, children $\approx 250\text{–}400+\text{ Hz}$.

Let us **see** $T_0$ and **hear** how changing $F_0$ changes perceived pitch while keeping the waveform shape similar.
"""))

    cells.append(code(r"""
# Visualizing T0 and F0 = 1/T0 + Listening Comparison
sr_demo = 16000
t_vis = np.linspace(0, 0.030, int(0.030 * sr_demo), endpoint=False)

def glottal_pulse_train(f0, duration_s=0.8, sr=16000):
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False)
    phase = (t * f0) % 1.0
    # Simplified asymmetric glottal-like pulse (open 60% of cycle, sharper closing)
    pulse = np.where(phase < 0.45, np.sin(np.pi * phase / 0.45) ** 1.3,
                     np.where(phase < 0.60, np.cos(np.pi * (phase - 0.45) / 0.30), 0.0))
    pulse = np.maximum(pulse, 0.0)
    # Short raised-cosine fade to prevent clicks
    fade_n = int(0.015 * sr)
    win = np.ones_like(pulse)
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(fade_n) / fade_n))
    win[:fade_n] = ramp
    win[-fade_n:] = ramp[::-1]
    return t, 0.35 * pulse * win

fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True)
for ax, f0, col in [(axes[0], 110.0, "#2b6cb0"), (axes[1], 220.0, "#c53030")]:
    _, y = glottal_pulse_train(f0, duration_s=0.04, sr=sr_demo)
    n_show = len(t_vis)
    ax.plot(t_vis * 1000, y[:n_show], color=col, lw=2)
    T0_ms = 1000.0 / f0
    ax.annotate("", xy=(T0_ms, 0.31), xytext=(0.0, 0.31),
                arrowprops=dict(arrowstyle="<->", lw=1.8, color="#1a202c"))
    ax.text(T0_ms / 2, 0.33, f"T0 = {T0_ms:.2f} ms -> F0 = {f0:.0f} Hz", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(-0.04, 0.41)
    ax.set_ylabel("Amplitude")
axes[1].set_xlabel("Time (ms)")
fig.suptitle("Glottal Pulse Train: Shorter Period T0 -> Higher Fundamental Frequency F0", fontweight="bold")
plt.tight_layout()
plt.show()

for f0_val, label in [(110, "Low F0 (110 Hz)"), (165, "Mid F0 (165 Hz)"), (240, "High F0 (240 Hz)")]:
    _, sig = glottal_pulse_train(f0_val, duration_s=0.9, sr=sr_demo)
    print(f"{label} — raw simplified glottal pulse train (buzzy, no vocal tract filter yet):")
    display(Audio(sig, rate=sr_demo, normalize=False))
"""))

    # -------------------------------------------------------------------------
    # PART 06: THREE EXCITATION MECHANISMS + KASHMIRI AUDIO
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 06 — Excitation Mechanisms: Periodic, Turbulent, Transient, and Combinations

Speech sounds do not rely on vocal fold vibration alone. Human speech uses **three basic acoustic excitation mechanisms**, plus their combinations:

1. **Periodic (Voiced) Excitation:** Quasi-periodic glottal pulses from vibrating vocal folds (e.g., vowels, nasals `/m, n/`, approximants).
2. **Turbulent (Fricative / Aspiration) Excitation:** Continuous random pressure fluctuations when air is forced at high speed through a narrow constriction:
   - Oral constriction: `/s, ʃ, f, x/`
   - **Glottal constriction (`/h/`):** Turbulence is generated right at the glottis and then **shaped by the vocal tract posture of the surrounding vowel** (so `/h/` before `/i/` sounds quite different from `/h/` before `/u/`!).
3. **Transient (Plosive Burst) Excitation:** Pressure builds behind a complete closure (lips, alveolar ridge, or velum) and releases abruptly as a short impulse burst (e.g., `/p, t, k/`).
4. **Combined Excitations:** Real speech frequently combines sources—for instance, **voiced fricatives** (`/z, v/`: periodic glottal source + oral turbulence), **affricates** (`/tʃ, dʒ/`: transient burst + frication), or **aspirated stops** (`/pʰ, tʰ, kʰ/`: closure + burst + glottal turbulence + delayed voicing onset).

Let us inspect **real Kashmiri speech** from our verified teaching manifest (`kashmiri_teaching_samples.jsonl`) to see and hear high-energy voiced regions versus low-energy / turbulent-like regions in natural speech!
"""))

    cells.append(code(r"""
# Inspect a real Kashmiri utterance from kashmiri_teaching_samples.jsonl
with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    teaching_samples = [json.loads(line) for line in f if line.strip()]

sample = teaching_samples[0]  # EDU-001
audio_path = REPO_ROOT / sample["audio_path"]
y_ks, sr_ks = sf.read(audio_path, dtype="float32")
if y_ks.ndim > 1:
    y_ks = y_ks.mean(axis=1)

print(f"Sample ID : {sample['sample_id']} | Source: {sample['source']} | Duration: {len(y_ks)/sr_ks:.2f} s | SR: {sr_ks} Hz")
print(f"Transcript: {sample['transcript']}")
display(Audio(y_ks, rate=sr_ks))

# Compute short-time RMS energy & Zero-Crossing Rate (ZCR) to locate active speech frames
frame_len = int(0.025 * sr_ks)
hop_len = int(0.010 * sr_ks)
n_frames = 1 + (len(y_ks) - frame_len) // hop_len
rms = np.zeros(n_frames)
zcr = np.zeros(n_frames)
for idx in range(n_frames):
    seg = y_ks[idx * hop_len : idx * hop_len + frame_len]
    rms[idx] = np.sqrt(np.mean(seg ** 2) + 1e-12)
    zcr[idx] = np.mean(np.abs(np.diff(np.signbit(seg))))

# Automatically select one high-energy low-ZCR frame (likely voiced) and one high-ZCR frame (likely turbulent/unvoiced)
voiced_candidates = np.where((rms > np.percentile(rms, 75)) & (zcr < np.percentile(zcr, 40)))[0]
fric_candidates = np.where((rms > np.percentile(rms, 35)) & (zcr > np.percentile(zcr, 88)))[0]
v_frame = int(voiced_candidates[len(voiced_candidates)//2]) if len(voiced_candidates) else int(np.argmax(rms))
f_frame = int(fric_candidates[len(fric_candidates)//2]) if len(fric_candidates) else int(np.argmax(zcr))

v_t0 = v_frame * hop_len / sr_ks
f_t0 = f_frame * hop_len / sr_ks

fig, axes = plt.subplots(3, 1, figsize=(11, 6.2))
t_full = np.arange(len(y_ks)) / sr_ks
axes[0].plot(t_full, y_ks, lw=0.7, color="#2d3748")
axes[0].axvspan(v_t0, v_t0 + 0.04, color="#3182ce", alpha=0.35, label=f"Low-ZCR high-energy window ({v_t0:.2f}s)")
axes[0].axvspan(f_t0, f_t0 + 0.04, color="#e53e3e", alpha=0.35, label=f"High-ZCR window ({f_t0:.2f}s)")
axes[0].set_title(f"Real Kashmiri Utterance ({sample['sample_id']}): Waveform & Automatically Detected Regions", fontweight="bold")
axes[0].set_ylabel("Amplitude")
axes[0].legend(loc="upper right", fontsize=8.5)

w_len = int(0.035 * sr_ks)
v_seg = y_ks[int(v_t0 * sr_ks) : int(v_t0 * sr_ks) + w_len]
f_seg = y_ks[int(f_t0 * sr_ks) : int(f_t0 * sr_ks) + w_len]
t_win = np.arange(len(v_seg)) / sr_ks * 1000

axes[1].plot(t_win, v_seg, color="#2b6cb0", lw=1.4)
axes[1].set_title(f"Zoomed 35 ms Window at {v_t0:.2f} s — Quasi-Periodic Structure (ZCR={zcr[v_frame]:.3f})", fontsize=10)
axes[1].set_ylabel("Amplitude")

axes[2].plot(t_win[:len(f_seg)], f_seg, color="#c53030", lw=1.2)
axes[2].set_title(f"Zoomed 35 ms Window at {f_t0:.2f} s — Irregular / High-ZCR Structure (ZCR={zcr[f_frame]:.3f})", fontsize=10)
axes[2].set_xlabel("Local Time (ms)")
axes[2].set_ylabel("Amplitude")

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 07–09: SOURCE-FILTER THEORY & CONSOLIDATED SYNTHESIZER (EXPERIMENTS 1–4)
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 07 & 08 — Linear Source–Filter Theory: $S(f) = E(f)\,H(f)\,R(f)$

Now we arrive at the central acoustic model of speech science, formulated by Gunnar Fant (1960): **Linear Source–Filter Theory**.

Under the linear independence assumption, speech output is the product (in the frequency domain) of three stages:

$$S(f) = E(f)\,H(f)\,R(f)$$

- **$E(f)$ — Source Spectrum:** Either a harmonic line spectrum with spacing $F_0$ (voiced) or a continuous broadband spectrum (turbulent noise).
- **$H(f)$ — Vocal Tract Transfer Function (Filter):** Determined by the geometry of pharynx, oral cavity, and nasal coupling. It introduces **resonant peaks called formants** ($F_1, F_2, F_3, \dots$).
- **$R(f)$ — Lip Radiation Characteristic:** Converting volume velocity inside the mouth into radiated pressure outside the lips boosts higher frequencies.

### Important Scientific Nuances
1. **Spectral Tilt:** A typical modal glottal source rolls off at roughly **$-12\text{ dB/octave}$**, while simplified lip radiation adds roughly **$+6\text{ dB/octave}$**, leaving a net **$\approx -6\text{ dB/octave}$** slope under simplified linear assumptions. Real voices deviate from this depending on phonation type (breathy vs. pressed) and vocal effort.
2. **Source–Filter Independence is an Approximation:** Weak nonlinear coupling exists when a formant frequency sits very close to $F_0$ or a low harmonic, though the linear model explains the vast majority of vowel perception and formant behavior.
3. **Resonant Modes $\neq$ Glottal Harmonics:** $F_1, F_2, F_3$ are properties of the **filter** $H(f)$ (your vocal tract shape). Even when you whisper (no $F_0$!), $H(f)$ still has the same $F_1, F_2, F_3$ peaks.

---

## Part 09 — Hands-On Source–Filter Laboratory (Experiments 1–4)

Below is **one clean, reusable Source–Filter teaching synthesizer** with:
- Input validation ($F_0 > 0$, $0 < f_k < f_s/2$, $\text{BW}_k > 0$),
- A **simplified harmonic excitation** (explicitly a teaching sum of harmonics, not a physical glottal pulse model) or **simplified whisper-like noise excitation**,
- Cascaded second-order formant resonators,
- Optional simplified first-difference radiation approximation $R(f)$,
- Raised-cosine onset/offset fades (12 ms) to avoid playback clicks, and safe peak headroom (`0.4`) with `Audio(..., normalize=False)` so you can compare relative levels honestly. *(Note: browser/player `normalize=True` rescales every clip to full volume, which hides real loudness differences!)*

We will run **all four experiments**:
1. **Experiment 1:** Fixed $F_0 = 130\text{ Hz}$, varying formant targets (`/i/-like`, `/a/-like`, `/u/-like`, central `/ə/-like`).
2. **Experiment 2:** Fixed `/a/-like` filter, varying $F_0 \in \{100, 150, 200, 250\}\text{ Hz}$.
3. **Experiment 3:** Same filter with **periodic voiced** vs. **whisper-like noise** excitation.
4. **Experiment 4:** **Interactive `ipywidgets` lab** where you adjust $F_0, F_1, F_2, F_3$, excitation, and radiation live.
"""))

    cells.append(code(r"""
# Conceptual Source -> Filter -> Output Schematic
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
freqs = np.linspace(50, 4000, 800)

# Conceptual E(f): harmonic comb with -12 dB/oct roll-off
harm_f = np.arange(130, 3900, 130)
harm_db = -12 * np.log2(harm_f / 130.0)
axes[0].vlines(harm_f, -65, harm_db, color="#c53030", lw=1.6)
axes[0].set_ylim(-65, 5)
axes[0].set_title("1. Source E(f)\nHarmonics at k*F0 (-12 dB/oct)", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("Magnitude (dB)")

# Conceptual H(f): 3 formant resonances
def lorentz_db(f, f_res, bw):
    return -10 * np.log10(1.0 + ((f - f_res) / (bw / 2.0)) ** 2)

h_db = lorentz_db(freqs, 730, 80) + lorentz_db(freqs, 1090, 110) + lorentz_db(freqs, 2440, 150) + 25
axes[1].plot(freqs, h_db, color="#2b6cb0", lw=2.2)
for f_pk, lbl in [(730, "F1"), (1090, "F2"), (2440, "F3")]:
    axes[1].axvline(f_pk, ls="--", color="#718096", lw=1)
    axes[1].text(f_pk + 40, -5, lbl, color="#2b6cb0", fontweight="bold")
axes[1].set_title("2. Filter H(f)\nVocal Tract Formants (F1, F2, F3)", fontsize=10, fontweight="bold")
axes[1].set_xlabel("Frequency (Hz)")

# Output S(f) = E(f) * H(f) * R(f)
r_db = 6 * np.log2(harm_f / 130.0)
h_at_harm = lorentz_db(harm_f, 730, 80) + lorentz_db(harm_f, 1090, 110) + lorentz_db(harm_f, 2440, 150) + 25
s_db = harm_db + h_at_harm + r_db
axes[2].vlines(harm_f, -65, s_db, color="#2f855a", lw=1.6)
axes[2].plot(freqs, h_db - 6 * np.log2(freqs / 130.0), color="#2b6cb0", ls=":", lw=1.5, label="Spectral envelope")
axes[2].set_ylim(-65, 25)
axes[2].set_title("3. Output S(f) = E(f)H(f)R(f)\nFormant-Shaped Harmonics", fontsize=10, fontweight="bold")
axes[2].set_xlabel("Frequency (Hz)")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()
"""))

    cells.append(code(r"""
# Consolidated, Validated Source-Filter Teaching Synthesizer
def synthesize_source_filter(
    formants_hz=(730.0, 1090.0, 2440.0),
    bandwidths_hz=(70.0, 100.0, 140.0),
    f0_hz=130.0,
    duration_s=0.75,
    sr=16000,
    excitation="periodic",
    radiation=True,
    seed=42,
):
    # Parameter validation
    if f0_hz <= 0:
        raise ValueError(f"f0_hz must be positive, got {f0_hz}")
    if duration_s <= 0.04:
        raise ValueError(f"duration_s must be > 0.04 s, got {duration_s}")
    if len(formants_hz) != len(bandwidths_hz):
        raise ValueError("formants_hz and bandwidths_hz must have equal length.")
    for f_k, bw_k in zip(formants_hz, bandwidths_hz):
        if not (0 < f_k < sr / 2.0):
            raise ValueError(f"Formant {f_k} Hz must lie strictly in (0, {sr/2.0}).")
        if bw_k <= 0:
            raise ValueError(f"Bandwidth {bw_k} Hz must be positive.")

    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples) / sr

    if excitation == "periodic":
        # Simplified harmonic excitation with ~-12 dB/oct roll-off (teaching approximation)
        src = np.zeros(n_samples, dtype=np.float64)
        max_harm = int((sr * 0.45) // f0_hz)
        for k in range(1, max_harm + 1):
            amp = 1.0 / (k ** 2)  # -12 dB/octave amplitude roll-off
            src += amp * np.sin(2.0 * np.pi * k * f0_hz * t)
    elif excitation == "whisper":
        # Simplified turbulent noise excitation
        rng = np.random.default_rng(seed)
        src = rng.standard_normal(n_samples)
    else:
        raise ValueError("excitation must be 'periodic' or 'whisper'")

    # Cascade of second-order all-pole resonators: H_k(z) = (1 - 2r cos(w) + r^2) / (1 - 2r cos(w) z^-1 + r^2 z^-2)
    y = src.copy()
    for f_k, bw_k in zip(formants_hz, bandwidths_hz):
        r = np.exp(-np.pi * bw_k / sr)
        w = 2.0 * np.pi * f_k / sr
        a = np.array([1.0, -2.0 * r * np.cos(w), r ** 2])
        b = np.array([1.0 - 2.0 * r * np.cos(w) + r ** 2])
        y = signal.lfilter(b, a, y)

    # Optional simplified first-difference radiation (~+6 dB/oct)
    if radiation:
        y = np.diff(y, prepend=y[0])

    # Smooth 12 ms raised-cosine onset/offset fade to prevent clicks
    fade_n = int(0.012 * sr)
    win = np.ones(n_samples)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
    win[:fade_n] = ramp
    win[-fade_n:] = ramp[::-1]
    y = y * win

    # Scale to safe headroom (0.4 peak)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = 0.40 * (y / peak)
    return t, y


def plot_spectrum_comparison(signals_dict, sr=16000, title="Magnitude Spectra"):
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for label, sig in signals_dict.items():
        n_fft = 4096
        seg = sig[int(0.1 * sr) : int(0.1 * sr) + min(n_fft, len(sig) - int(0.1 * sr))]
        w = np.hanning(len(seg))
        spec = np.fft.rfft(seg * w, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        db = 20.0 * np.log10(np.abs(spec) + 1e-8)
        ax.plot(freqs, db - np.max(db), lw=1.5, label=label, alpha=0.88)
    ax.set_xlim(0, 4000)
    ax.set_ylim(-55, 3)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Magnitude (dB)")
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.show()


# --- EXPERIMENT 1: Fixed F0 = 130 Hz, 4 Illustrative Vowel Configurations ---
vowel_presets = {
    "/i/-like (high front)": (270, 2290, 3010),
    "/a/-like (low back/central)": (730, 1090, 2440),
    "/u/-like (high back rounded)": (300, 870, 2240),
    "central /ə/-like (neutral tube)": (500, 1500, 2500),
}
print("=== EXPERIMENT 1: Fixed F0 = 130 Hz, Varying Vocal Tract Formants ===")
exp1_sigs = {}
for name, fmts in vowel_presets.items():
    _, sig = synthesize_source_filter(formants_hz=fmts, f0_hz=130.0)
    exp1_sigs[name] = sig
    print(f"  {name} | F1={fmts[0]}, F2={fmts[1]}, F3={fmts[2]} Hz")
    display(Audio(sig, rate=16000, normalize=False))
plot_spectrum_comparison(exp1_sigs, title="Experiment 1: Same F0 (130 Hz), Different Formant Filters H(f)")

# --- EXPERIMENT 2: Fixed /a/-like Filter, Varying F0 ---
print("=== EXPERIMENT 2: Fixed /a/-like Filter (730, 1090, 2440 Hz), Varying F0 ===")
exp2_sigs = {}
for f0 in [100, 150, 200, 250]:
    _, sig = synthesize_source_filter(formants_hz=(730, 1090, 2440), f0_hz=f0)
    exp2_sigs[f"F0 = {f0} Hz"] = sig
    print(f"  F0 = {f0} Hz (notice vowel quality stays /a/-like while pitch rises!)")
    display(Audio(sig, rate=16000, normalize=False))
plot_spectrum_comparison(exp2_sigs, title="Experiment 2: Fixed Formants, Varying F0 (Harmonic Spacing Changes)")

# --- EXPERIMENT 3: Periodic vs. Whisper-Like Noise Excitation ---
print("=== EXPERIMENT 3: Same /i/-like Filter, Periodic vs. Whisper Excitation ===")
_, sig_voiced = synthesize_source_filter(formants_hz=(270, 2290, 3010), f0_hz=130.0, excitation="periodic")
_, sig_whisper = synthesize_source_filter(formants_hz=(270, 2290, 3010), f0_hz=130.0, excitation="whisper")
print("  Periodic voiced /i/-like:")
display(Audio(sig_voiced, rate=16000, normalize=False))
print("  Whisper-like turbulent /i/-like (no F0, yet F1/F2/F3 still identify the vowel!):")
display(Audio(sig_whisper, rate=16000, normalize=False))
plot_spectrum_comparison(
    {"Periodic Voiced /i/": sig_voiced, "Whisper /i/ (Noise Source)": sig_whisper},
    title="Experiment 3: Periodic vs. Turbulent Source Through the Same /i/ Filter",
)
"""))

    cells.append(code(r"""
# --- EXPERIMENT 4: Interactive Source-Filter Explorer ---
def interactive_sf(f0=130, f1=730, f2=1090, f3=2440, excitation="periodic", radiation=True):
    _, sig = synthesize_source_filter(
        formants_hz=(f1, f2, f3),
        f0_hz=f0,
        duration_s=0.70,
        excitation=excitation,
        radiation=radiation,
    )
    plot_spectrum_comparison({f"{excitation} | F0={f0}, F=({f1},{f2},{f3})": sig},
                             title="Interactive Source-Filter Spectrum")
    display(Audio(sig, rate=16000, normalize=False))

widgets.interact(
    interactive_sf,
    f0=widgets.IntSlider(value=130, min=80, max=320, step=10, description="F0 (Hz)"),
    f1=widgets.IntSlider(value=730, min=220, max=950, step=10, description="F1 (Hz)"),
    f2=widgets.IntSlider(value=1090, min=650, max=2600, step=20, description="F2 (Hz)"),
    f3=widgets.IntSlider(value=2440, min=1800, max=3500, step=20, description="F3 (Hz)"),
    excitation=widgets.Dropdown(options=["periodic", "whisper"], value="periodic", description="Source"),
    radiation=widgets.Checkbox(value=True, description="Radiation R(f)"),
);
"""))

    # -------------------------------------------------------------------------
    # PART 10 & 11: QUARTER-WAVE TUBE RESONATOR DERIVATION + INTERACTIVE SLIDER
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 10 & 11 — Uniform Closed–Open Tube Model of the Vocal Tract

Why do vocal tract resonances appear around $500\text{ Hz}, 1500\text{ Hz}, 2500\text{ Hz}$ for a neutral vowel?  
We can derive this directly from **standing waves** (introduced in Lecture 04) using an idealized uniform cylindrical tube of length $L$:

- **Closed end ($x = 0$, the glottis):** Air particles cannot move longitudinally through the closed/high-impedance glottis $\implies$ **velocity node** (pressure antinode).
- **Open end ($x = L$, the lips):** Air pressure matches outside atmospheric pressure $\implies$ **pressure node** (velocity antinode).

For a standing wave to satisfy both boundary conditions, the tube length $L$ must fit an **odd number of quarter-wavelengths**:

$$L = (2n - 1)\frac{\lambda_n}{4}, \qquad n = 1, 2, 3, \dots$$

Using $c = \lambda_n F_n$ (speed of sound in warm, humid vocal tract air $c \approx 350\text{ m/s}$):

$$F_n = \frac{(2n - 1)c}{4L}, \qquad n = 1, 2, 3, \dots$$

For a typical adult male tract length $L = 0.175\text{ m}$ ($17.5\text{ cm}$):
- $F_1 = \frac{1 \times 350}{4 \times 0.175} = 500\text{ Hz}$
- $F_2 = 3 F_1 = 1500\text{ Hz}$
- $F_3 = 5 F_1 = 2500\text{ Hz}$

> **Scientific Distinction:** A glass bottle blown across the top acts primarily as a **Helmholtz resonator** (neck air mass oscillating against cavity volume), whereas an **open–closed cylindrical pipe** demonstrates quarter-wave standing-wave modes $F_n = \frac{(2n-1)c}{4L}$.

### Speaker-Dependent Tract Length Variation
Because $F_n \propto 1/L$, a child ($L \approx 10\text{ cm}$) or adult female ($L \approx 14.5\text{ cm}$) has **much higher absolute formant frequencies** than an adult male ($L \approx 17.5\text{ cm}$) for the exact same vowel! Thus, ASR systems cannot rely on fixed absolute $F_1, F_2$ thresholds—they must normalize across speakers.

Use the interactive slider below to see the standing-wave modes and hear how changing vocal tract length $L$ shifts $F_1, F_2, F_3$.
"""))

    cells.append(code(r"""
# Interactive Closed-Open Tube Standing Wave & Formant Length Explorer
def explore_tube_length(L_cm=17.5):
    c = 350.0  # m/s in warm vocal tract
    L = L_cm / 100.0
    x = np.linspace(0, L_cm, 300)
    f_modes = [(2 * n - 1) * c / (4.0 * L) for n in (1, 2, 3)]

    fig, (ax_wave, ax_bar) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.4, 1.0]})
    colors = ["#2b6cb0", "#2f855a", "#c53030"]
    for n, col in zip((1, 2, 3), colors):
        # Pressure standing wave: cos((2n-1)*pi*x / (2*L)) -> antinode at glottis (x=0), node at lips (x=L)
        p_wave = np.cos((2 * n - 1) * np.pi * (x / L_cm) / 2.0)
        ax_wave.plot(x, p_wave + 2.5 * (3 - n), color=col, lw=2.2, label=f"n={n}: F{n} = {f_modes[n-1]:.0f} Hz")
        ax_wave.axhline(2.5 * (3 - n), color="#cbd5e0", lw=0.8)

    ax_wave.axvline(0, color="#1a202c", lw=3)
    ax_wave.axvline(L_cm, color="#718096", lw=2, ls="--")
    ax_wave.set_xlim(-0.5, 21.0)
    ax_wave.set_yticks([])
    ax_wave.set_xlabel("Position along Vocal Tract: Glottis (0 cm) -> Lips (L cm)")
    ax_wave.set_title(f"Quarter-Wave Pressure Standing Waves (L = {L_cm:.1f} cm)", fontweight="bold")
    ax_wave.legend(loc="upper right", fontsize=8.5)

    ax_bar.bar(["F1", "F2", "F3"], f_modes, color=colors, width=0.5)
    for idx, val in enumerate(f_modes):
        ax_bar.text(idx, val + 80, f"{val:.0f} Hz", ha="center", fontweight="bold", fontsize=9)
    ax_bar.set_ylim(0, 5200)
    ax_bar.set_ylabel("Resonant Frequency (Hz)")
    ax_bar.set_title("Neutral Tube Formants vs. Tract Length", fontweight="bold")

    plt.tight_layout()
    plt.show()

    if f_modes[2] < 7800:
        _, sig = synthesize_source_filter(formants_hz=tuple(f_modes), f0_hz=150.0, duration_s=0.65)
        display(Audio(sig, rate=16000, normalize=False))

widgets.interact(
    explore_tube_length,
    L_cm=widgets.FloatSlider(value=17.5, min=10.0, max=20.0, step=0.5, description="Tract L (cm)"),
);
"""))

    # -------------------------------------------------------------------------
    # PART 12–14: VOWELS, CONSONANTS, NASALS, PALATALIZATION, ASPIRATION, COARTICULATION
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 12–14 — Articulation: Vowels, Consonants, Nasalization, Palatalization, and Coarticulation

### 1. How Tongue & Lip Articulation Shape $F_1$ and $F_2$
- **$F_1$ (First Formant)** tracks **tongue height / jaw openness** inversely: high vowels (`/i, u/`) have low $F_1$ ($\approx 250\text{–}350\text{ Hz}$); open low vowels (`/a, ɑ/`) have high $F_1$ ($\approx 700\text{–}850\text{ Hz}$).
- **$F_2$ (Second Formant)** tracks **tongue frontness and lip rounding**: front unrounded `/i/` has very high $F_2$ ($\approx 2200+\text{ Hz}$); back rounded `/u/` has low $F_2$ ($\approx 800\text{–}950\text{ Hz}$).
- **Dynamic cues matter:** Vowels are not merely static points—they also differ in **duration** and **time-varying formant trajectories** (diphthongs and coarticulatory transitions).

### 2. Consonant Articulation, Aspiration, Nasalization, and Palatalization
- **Place & Manner of Articulation:** Consonants are classified by *where* the constriction occurs (bilabial, dental/alveolar, retroflex, palatal, velar, glottal) and *how* airflow is modified (stop/plosive, fricative, affricate, nasal, approximant).
- **Aspiration (Crucial in Kashmiri & South Asian Languages):** Aspiration is not just "extra breath." It is a **coordinated articulatory–laryngeal gesture**: stop closure $\rightarrow$ transient release burst $\rightarrow$ open/spread glottis producing turbulent aspiration noise $\rightarrow$ **delayed Voice Onset Time (VOT)** before periodic vocal fold vibration begins.
- **Nasalization (Velopharyngeal Coupling):** Lowering the **velum** couples the nasal cavity as a side-branch resonator, adding nasal resonances and acoustic zeros (anti-formants) that damp oral formant peaks.
- **Palatalization (Key Feature of Kashmiri):** Raising the **tongue body toward the hard palate** simultaneously with a primary consonant constriction (e.g., palatalized consonants in Kashmiri) raises $F_2$ in the adjacent vowel transition—creating a clear acoustic fingerprint!
- **Coarticulation:** Articulators move continuously and overlap in time; phonemes are **never** isolated beads on a string.

Let us visualize the **vowel formant space**, **oral vs. nasal airflow**, and **palatalization / coarticulation** in one clear multi-panel figure.
"""))

    cells.append(code(r"""
# Articulatory Visualizations: Vowel Space, Oral vs Nasal Coupling, Coarticulation & Palatalization
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

# Panel 1: Classic Illustrative Vowel Space (Inverted axes: F2 right-to-left, F1 top-to-bottom)
vowels = {"/i/": (270, 2290), "/e/": (400, 2000), "/ə/": (500, 1500),
          "/a/": (730, 1090), "/o/": (450, 900), "/u/": (300, 870)}
for lbl, (f1, f2) in vowels.items():
    axes[0].scatter(f2, f1, s=110, color="#2b6cb0")
    axes[0].text(f2 + 55, f1 + 15, lbl, fontsize=11, fontweight="bold", color="#1a365d")
axes[0].set_xlim(2550, 650)
axes[0].set_ylim(850, 200)
axes[0].set_xlabel("F2 (Hz) — Back <--- ---> Front")
axes[0].set_ylabel("F1 (Hz) — Low <--- ---> High")
axes[0].set_title("Illustrative Vowel Space (F1 vs F2)", fontsize=10.5, fontweight="bold")
axes[0].grid(alpha=0.25)

# Panel 2: Oral vs Nasal Coupling Schematic
axes[1].set_xlim(0, 10)
axes[1].set_ylim(0, 10)
axes[1].axis("off")
axes[1].set_title("Velum Position: Oral vs. Nasalized", fontsize=10.5, fontweight="bold")
axes[1].add_patch(patches.FancyBboxPatch((0.6, 5.6), 8.8, 3.3, boxstyle="round,pad=0.2", fc="#bee3f8", ec="#2b6cb0", lw=1.6))
axes[1].text(5.0, 7.25, "VELUM RAISED (Oral Sounds: /b, d, a/)\nNasal port sealed -> Single oral-pharyngeal path\nClean oral formants F1, F2, F3",
             ha="center", va="center", fontsize=8.8, fontweight="bold")
axes[1].add_patch(patches.FancyBboxPatch((0.6, 1.0), 8.8, 3.5, boxstyle="round,pad=0.2", fc="#fefcbf", ec="#b7791f", lw=1.6))
axes[1].text(5.0, 2.75, "VELUM LOWERED (Nasals /m, n/ & Nasalized Vowels)\nSide-branch nasal cavity coupled\nAdds nasal murmurs + anti-formants (zeros)",
             ha="center", va="center", fontsize=8.8, fontweight="bold")

# Panel 3: Coarticulation & Palatalization Formant Transition Schematic
t_c = np.linspace(0, 120, 120)
f2_plain = 1150 + 350 * (1 - np.exp(-t_c / 30.0))
f2_pal = 2050 - 550 * (1 - np.exp(-t_c / 30.0))
axes[2].plot(t_c, f2_plain, color="#4a5568", lw=2.3, label="Plain consonant -> /a/ (low F2 onset)")
axes[2].plot(t_c, f2_pal, color="#c53030", lw=2.5, label="Palatalized C^j -> /a/ (high F2 onset)")
axes[2].set_xlabel("Time into Vowel (ms)")
axes[2].set_ylabel("F2 Trajectory (Hz)")
axes[2].set_title("Coarticulation & Palatalization Cues", fontsize=10.5, fontweight="bold")
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 15 & 16: REAL KASHMIRI SPEECH PRODUCTION LABORATORY + RESEARCH ACTIVITY 05
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 15 & 16 — Real Kashmiri Speech Production Laboratory & Research Activity 05

Why does human speech biology matter directly for **Kashmiri Automatic Speech Recognition (ASR)**?  
In Module 01, we saw that Kashmiri ASR errors often involve **vowel quality shifts**, **aspiration/voicing confusions**, **nasalization**, and **palatalized consonants**. Every one of these acoustic contrasts originates in **sub-100 ms articulatory and laryngeal gestures**!

Let us listen to **multiple verified Kashmiri teaching utterances** (`EDU-001` through `EDU-004`) from `teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl`, compare their durations, energy envelopes, and zero-crossing rates, and inspect a verified ASR development-set prediction artifact (`dev_c_clean_e2201_temp108_predictions.jsonl`) to connect physical production to real ASR hypotheses.
"""))

    cells.append(code(r"""
# Real Kashmiri Speech Production Inspection + Verified ASR Dev Artifact Check
print(f"Loaded {len(teaching_samples)} verified Kashmiri teaching samples:\n")
fig, axes = plt.subplots(3, 1, figsize=(11, 6.4))

for idx, s in enumerate(teaching_samples[:3]):
    p = REPO_ROOT / s["audio_path"]
    y_s, sr_s = sf.read(p, dtype="float32")
    if y_s.ndim > 1:
        y_s = y_s.mean(axis=1)
    t_s = np.arange(len(y_s)) / sr_s
    axes[idx].plot(t_s, y_s, lw=0.7, color=["#2b6cb0", "#2f855a", "#805ad5"][idx])
    axes[idx].set_title(f"{s['sample_id']} ({s['source']}, {len(y_s)/sr_s:.2f}s) | Speaker: {s['speaker_id']}", fontsize=9.8, fontweight="bold")
    axes[idx].set_ylabel("Amp")
    print(f"[{s['sample_id']}] {s['transcript']}")
    display(Audio(y_s, rate=sr_s))

axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.show()

# Inspect verified dev predictions from stage23 evaluation artifact (read-only)
if PRED_PATH.exists():
    with open(PRED_PATH, "r", encoding="utf-8") as f:
        dev_preds = [json.loads(line) for line in f if line.strip()][:3]
    print("\n=== Verified Dev-Set ASR Predictions (stage23_acoustic_lm_interaction) ===")
    for rec in dev_preds:
        ref = rec.get("reference") or rec.get("text") or rec.get("ref", "")
        hyp = rec.get("prediction") or rec.get("hypothesis") or rec.get("hyp", "")
        utt_id = rec.get("id") or rec.get("utt_id", "unknown")
        print(f"- Utterance {utt_id}:")
        print(f"    REF: {ref}")
        print(f"    HYP: {hyp}")
"""))

    cells.append(md(r"""
### Research Activity 05 — Structured Speech Production Observation Table

In your lab notebook (or manuscript notes), pick **one** Kashmiri sample above (`EDU-001`–`EDU-004`) and complete all **12 fields** below based on what you directly observed and heard:

| # | Observation Field | Your Recorded Finding |
|---|---|---|
| 1 | Sample ID & Source | |
| 2 | Duration & Sampling Rate | |
| 3 | Reference Transcript | |
| 4 | Strongest Voiced / Periodic Regions (timestamps) | |
| 5 | Prominent Turbulent / Fricative or Aspirated Regions (timestamps) | |
| 6 | Noticeable Silence / Plosive Closure Gaps (timestamps) | |
| 7 | Perceived Pitch ($F_0$) Trend Across Utterance (rising / falling / flat) | |
| 8 | Estimated Speaker Type & Possible Tract-Length Effect on Formants | |
| 9 | Suspected Nasal or Palatalized Coarticulation Moments | |
| 10 | Physical Cause Hypothesis (respiratory, phonatory, or articulatory) | |
| 11 | Why an ASR System Might Confuse a Contrast Here | |
| 12 | Follow-up Question for Module 03 (Spectrograms) or Module 04 (Phonetics) | |
"""))

    # -------------------------------------------------------------------------
    # PART 17: SUMMARY & TRANSITION TO LECTURE 06
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Part 17 — Summary and Transition to Lecture 06

### Core Takeaways
1. **Three Subsystems:** Speech is powered by the **respiratory system** (active speech exhalation control), excited by the **laryngeal/phonatory system** (myoelastic–aerodynamic oscillation with vertical phase difference and mucosal wave) and secondary constrictions (turbulence, transient bursts), and shaped by the **articulatory vocal tract**.
2. **Source–Filter Theory:** $S(f) = E(f)\,H(f)\,R(f)$ separates source periodicity ($F_0 = 1/T_0$) from vocal tract resonances ($F_1, F_2, F_3$).
3. **Tube Physics & Speaker Variation:** The quarter-wave closed–open tube approximation $F_n = \frac{(2n-1)c}{4L}$ explains why shorter vocal tracts produce higher absolute formants.
4. **Kashmiri Relevance:** Aspiration (delayed VOT + glottal turbulence), nasalization (velar coupling), and palatalization (raised tongue body $\rightarrow$ elevated $F_2$ transition) are physical, measurable gestures.

**Next Up — Lecture 06:** How do we capture continuous acoustic pressure waves from the air, convert them into discrete digital numbers ($x[n]$) without losing vital speech cues like high-frequency fricatives, and avoid aliasing?
"""))

    # -------------------------------------------------------------------------
    # EXERCISES, QUIZ & COLLAPSIBLE SOLUTIONS
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## Exercises & Concept Check Quiz

### Analytical & Experimental Exercises
1. **Period and Fundamental Frequency:** A speaker's vocal folds complete one cycle every $T_0 = 6.25\text{ ms}$. What is $F_0$? Would you expect this $F_0$ more typically from an adult male or an adult female?
2. **Quarter-Wave Formants:** Compute $F_1, F_2, F_3$ for a child with vocal tract length $L = 11.0\text{ cm}$ ($c = 350\text{ m/s}$). Compare them to an adult male with $L = 17.5\text{ cm}$.
3. **Source vs. Filter Lab:** Using `synthesize_source_filter`, hold $(F_1, F_2, F_3) = (300, 870, 2240)\text{ Hz}$ fixed and test `excitation="whisper"` vs. `f0_hz=110` and `f0_hz=220`. Can you still recognize the `/u/`-like vowel quality across all three? Why?
4. **Physical Articulation Check:** Explain why whispering `/s/` vs. `/z/` makes them harder to distinguish, whereas `/f/` vs. `/s/` remains distinct even when whispered.

### Concept Check Quiz
1. Which mechanism is essential (alongside elasticity and aerodynamics) for net energy transfer during vocal fold self-oscillation?  
   A) Direct 200 Hz neural motor commands  B) Vertical phase difference and mucosal wave  C) Velopharyngeal closure  D) Lip radiation
2. In $S(f) = E(f)H(f)R(f)$, changing from `/i/` to `/a/` at constant pitch primarily changes:  
   A) $E(f)$  B) $H(f)$  C) $F_0$  D) Subglottal pressure only
3. What distinguishes `/h/` from pure white noise?  
   A) `/h/` is generated at the lips  B) `/h/` is glottal turbulence shaped by the vocal tract filter of adjacent vowels  C) `/h/` is purely periodic  D) `/h/` uses a Helmholtz bottle resonance
4. Palatalization of a consonant primarily involves:  
   A) Lowering the velum  B) Raising the tongue body toward the hard palate  C) Closing the glottis tightly  D) Rounding both lips only

<details>
<summary><strong>Click to reveal Worked Solutions &amp; Quiz Key</strong></summary>

- **Ex. 1:** $F_0 = 1 / 0.00625\text{ s} = 160\text{ Hz}$ (borderline high adult male / low adult female conversational range).
- **Ex. 2:** For $L = 0.11\text{ m}$: $F_1 = 350 / (4 \times 0.11) \approx 795\text{ Hz}$, $F_2 = 3 F_1 \approx 2386\text{ Hz}$, $F_3 = 5 F_1 \approx 3977\text{ Hz}$ — roughly $1.59\times$ higher than $L = 0.175\text{ m}$ ($500, 1500, 2500\text{ Hz}$).
- **Ex. 3:** Yes — vowel identity depends primarily on the formant peaks of $H(f)$, which remain at $(300, 870, 2240)\text{ Hz}$ regardless of whether $E(f)$ has $F_0 = 110\text{ Hz}$, $220\text{ Hz}$, or broadband whisper noise.
- **Ex. 4:** `/s/` vs. `/z/` differ primarily in **glottal voicing** (absent in whisper), whereas `/f/` (labiodental) vs. `/s/` (alveolar) differ in **place of constriction** and turbulent filter shape, which remain intact in whisper.
- **Quiz Key:** 1: **B**, 2: **B**, 3: **B**, 4: **B**.

</details>
"""))

    # -------------------------------------------------------------------------
    # REFERENCES & INSTRUCTOR DELIVERY GUIDE
    # -------------------------------------------------------------------------
    cells.append(md(r"""
## References

### Primary Speech Science References
- Fant, G. (1960). *Acoustic Theory of Speech Production*. Mouton, The Hague.
- Titze, I. R. (1994 / 2000). *Principles of Voice Production*. Prentice Hall / National Center for Voice and Speech.
- Stevens, K. N. (1998). *Acoustic Phonetics*. MIT Press.
- Ladefoged, P., & Johnson, K. (2014). *A Course in Phonetics* (7th ed.). Cengage Learning.

### Course & Kashmiri Research Artifacts
- [Module 02 / Lecture 04: Physics of Sound and Acoustic Waves](../lecture_04_physics_of_sound_and_waves/lecture_04.ipynb)
- Teaching Manifest: `teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl` (`EDU-001`–`EDU-005` from `val_standard_v3.jsonl`)
- Verified Dev Evaluation Predictions: `kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl`

---

<details>
<summary><strong>Instructor Delivery Guide (90-Minute Live Session Plan)</strong></summary>

1. **00–10 min (Part 01):** Run the 4 bodily self-experiments live with the class (`/z/` vs `/s/`, `/pɑ/` vs `/pʰɑ/`, `/m/` with pinched nose, `/i/ -> /u/ -> /a/`).
2. **10–25 min (Parts 02–04):** Walk through the sagittal anatomy + 3 subsystems, then play the vocal-fold vertical-phase-difference animation. Emphasize incomplete closure and why Bernoulli alone is insufficient.
3. **25–40 min (Parts 05–06):** Play the 110/165/240 Hz pulse trains, then run the Kashmiri `EDU-001` audio + automatically detected low-ZCR vs high-ZCR windows.
4. **40–65 min (Parts 07–11):** Derive $S(f) = E(f)H(f)R(f)$ and $F_n = \frac{(2n-1)c}{4L}$, then run Experiments 1–4 and the tube-length slider live.
5. **65–85 min (Parts 12–16):** Cover vowel space, aspiration (VOT + turbulence), nasalization, and palatalization; have students listen to `EDU-001..003` and begin Research Activity 05.
6. **85–90 min (Part 17 & Quiz):** Recap and preview Lecture 06 (Sampling & Digitization).

</details>
"""))

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
        },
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
