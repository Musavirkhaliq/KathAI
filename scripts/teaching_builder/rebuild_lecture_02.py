#!/usr/bin/env python3
"""
Rebuilds Lecture 02 (`lecture_02.ipynb`) into an interactive, visually rich,
listening-first, scientifically precise, book-ready and live-teaching-ready
Jupyter Notebook following the 15-part revised blueprint.
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
NB_PATH = BASE_DIR / "teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/lecture_02.ipynb"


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
    md(r"""# Lecture 02: Automatic Speech Recognition — Challenges and Mathematical Formulation

**Course**: *Speech Science and Automatic Speech Recognition: From First Principles to Research*  
**Module 01**: Understanding Speech and Our Research Problem  
**Central Question**: *Given an uncertain acoustic signal, how can a machine determine what was spoken?*

---

### Learning Objectives
By the end of this lecture, you will be able to:
1. Formulate Automatic Speech Recognition as a **variable-length sequence transduction problem under uncertainty** ($X \longrightarrow W$).
2. Distinguish **deterministic computation**, **probabilistic modelling**, and **decision-making**—understanding why ASR is an inference problem under uncertainty.
3. Apply **Bayes' Theorem** to derive **Maximum A Posteriori (MAP)** decoding, compute normalized posterior probabilities $P(W \mid X)$, and analyze when linguistic priors help or hurt.
4. Prove via a worked example why MAP decoding (optimal under zero-one sequence loss) does **not** necessarily minimize **expected Word Error Rate (WER)**.
5. Trace the overlapping historical evolution of ASR approaches through the scientific questions each addressed, and map the conceptual **8-stage ASR pipeline** on a Kashmiri utterance.
6. Compute **WER** and **CER** visually, distinguish corpus-level vs. mean-utterance WER, handle empty-reference conventions, and conduct preliminary Kashmiri error analysis.

> **Prerequisite Boundary**: Module 01 (Lecture 01), basic probability, and introductory Python. No wave equations, Fourier transforms, neural network math, HMM/CTC derivations, beam-search algorithms, or Levenshtein DP are developed here.

### Environment & Reusable Setup
Minimal dependencies: `numpy`, `soundfile`, `matplotlib`, `ipython`, `ipywidgets`. Run Cell 1 once to initialize portable repository paths and load `kashmiri_teaching_samples.jsonl`."""),

    code(r"""import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from IPython.display import Audio, display

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False
    print("[WARN] `soundfile` not installed (`pip install soundfile`).")

try:
    import ipywidgets as widgets
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False
    print("[INFO] `ipywidgets` not installed; static fallback plots will run instead.")

REPO_ROOT = Path.cwd().resolve()
while not (
    (REPO_ROOT / "src").exists()
    and (REPO_ROOT / "teaching").exists()
    and (REPO_ROOT / "kashmiri_dataset").exists()
) and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

if (REPO_ROOT / "src").exists() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import calculate_wer_and_cer, levenshtein_distance
from src.normalization.normalizer import normalize_for_wer_evaluation

MANIFEST_PATH = REPO_ROOT / "teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl"
TEACHING_SAMPLES = {}
if MANIFEST_PATH.exists():
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                TEACHING_SAMPLES[row["sample_id"]] = row

def load_teaching_audio(sample_id: str, downmix_mono: bool = True):
    # Loads a verified teaching sample safely without modifying sealed data.
    if not HAS_SOUNDFILE or sample_id not in TEACHING_SAMPLES:
        return None, None, None
    meta = TEACHING_SAMPLES[sample_id]
    wav_path = REPO_ROOT / meta["audio_path"]
    if not wav_path.exists():
        print(f"[MISSING AUDIO] {wav_path}")
        return None, None, meta
    raw, sr = sf.read(str(wav_path))
    if downmix_mono and raw.ndim > 1:
        audio = np.mean(raw, axis=1)
    else:
        audio = raw
    return audio, sr, meta

print(f"Repository root : {REPO_ROOT}")
print(f"Teaching samples: {len(TEACHING_SAMPLES)} verified entries loaded")"""),

    # -----------------------------------------------------------------------
    # PART 01 — OPENING RECOGNITION EXPERIMENT
    # -----------------------------------------------------------------------
    md(r"""---

## Part 01 — Opening Recognition Experiment (Listen First!)

Before writing any equations, **listen to three real Kashmiri recordings** from our teaching manifest:
1. `EDU-001`: Clear read Kashmiri speech (relatively unambiguous).
2. `EDU-003`: Broadcast/archival speech (`Gaash_Bolbosh`).
3. `EDU-004`: Conversational/spontaneous speech (`indicvoices_r`).

**Activity**: Listen to each clip and write down what you hear **before** checking the reference transcripts below. Compare your transcription with your classmates'!

> **Question**: *Why did everyone receive the exact same acoustic recording, yet produce different interpretations or uncertainties?*"""),

    code(r"""# Play three contrasting Kashmiri recordings for independent student transcription
for sid in ["EDU-001", "EDU-003", "EDU-004"]:
    audio, sr, meta = load_teaching_audio(sid)
    if audio is not None:
        print(f"{sid} | {meta['recording_category']} | Duration: {len(audio)/sr:.2f}s")
        display(Audio(audio, rate=sr))"""),

    md(r"""<details>
<summary><b>Click after listening to inspect the verified reference transcripts</b></summary>

- `EDU-001`: `نن بچہٕ ییٚمس ونان چھ أسۍ`
- `EDU-003`: `شمالس منٛز چھ یہٕ کیشٹوار کؠو پہاڑو سٟتؠ گیرتھ`
- `EDU-004`: `دوٚیم ٲسۍ یہ کتھ کہ وۄنۍ انیٚے مےٚ سہ اورٕ یور کرتھ تہٕ وۄنۍ یتھے سہ ووت مےٚ گرٕ تہٕ`

</details>"""),

    # -----------------------------------------------------------------------
    # PART 02 & 03 — COMPUTATIONAL PROBLEM & VARIABLE-LENGTH TRANSDUCTION
    # -----------------------------------------------------------------------
    md(r"""---

## Part 02 & 03 — ASR as Variable-Length Sequence Transduction Under Uncertainty `[THEORY]`

In Lecture 01, we saw that digital audio consists of numerical measurements produced by a recording system (not necessarily calibrated physical pressure). Our computational goal is to transform an acoustic sequence into a word sequence:

$$X \longrightarrow W$$

- $X = (x_0, x_1, \dots, x_{N-1})$: Observed acoustic sequence.
- $W = (w_1, w_2, \dots, w_K)$: Corresponding sequence of words (or characters/tokens).

### Why This Is Not Standard Fixed Classification
1. **Variable and unaligned lengths**: A 3.24-second Kashmiri clip (`EDU-001`) has $N = 51,840$ samples and only $K = 6$ words—with no explicit boundary markers in $X$.
2. **Combinatorially large output space**: $W$ is chosen from vast sequences of words, not 10 fixed classes.
3. **Many-to-one acoustic realizations**: Different speakers, speaking rates, and channels produce different waveforms for the exact same $W$.
4. **One-to-many ambiguity**: An uncertain or noisy signal $X$ can plausibly match multiple candidate transcriptions.

Let's visualize this length & alignment mismatch on a real Kashmiri sample (`EDU-001`)."""),

    code(r"""# Visual Illustration 1: Variable-Length Sequence Transduction (N samples -> K words)
a1, sr1, m1 = load_teaching_audio("EDU-001")
if a1 is not None:
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    t = np.arange(len(a1)) / sr1
    ax.plot(t, a1, linewidth=0.5, color="#2B5B84")
    words = m1["transcript"].split()
    ax.set_title(f"Figure 1: Variable-Length Transduction — {len(a1):,} Audio Samples ({len(a1)/sr1:.2f}s) -> {len(words)} Words",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s) — Continuous sequence X with no explicit word boundaries")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 04 & 05 — UNCERTAINTY, DETERMINISTIC COMPUTATION & CONDITIONAL PROBABILITY
    # -----------------------------------------------------------------------
    md(r"""---

## Part 04 & 05 — Uncertainty, Deterministic Computation, and Conditional Probability `[THEORY]`

Human listeners are generally robust to speech variability, though we can also misrecognize unfamiliar words or noisy speech. Why? Because the mapping from $X$ to $W$ is **inference under uncertainty**.

It is crucial not to confuse **probabilistic modelling** with **non-deterministic code**:

| Concept | Meaning |
| :--- | :--- |
| **Deterministic computation** | Identical input and conditions always produce identical output |
| **Probabilistic modelling** | Represents uncertainty over competing hypotheses using probabilities |
| **Decision-making** | Selects a final prediction from evidence according to a chosen objective |

> **Core Principle**: *Speech recognition is an inference problem under uncertainty. Probabilistic models provide a mathematical framework for representing this uncertainty, while decision rules determine which transcription should be selected.* (Note: probabilistic modelling is a powerful framework, though not the only possible formulation.)

Even a completely deterministic Python function `predict(probabilities)` can operate on probability distributions:
```python
def predict(probabilities):
    return max(probabilities, key=probabilities.get)  # Deterministic decision rule!
```

When two phrases sound similar (like *"recognize speech"* vs. *"wreck a nice beach"*), we represent our uncertainty with **conditional probability**:

$$P(W \mid X)$$

—the probability that word sequence $W$ was spoken given the observed acoustic signal $X$."""),

    # -----------------------------------------------------------------------
    # PART 06 & 07 — BAYES' THEOREM, MAP DECODING & INTERACTIVE EXPLORATION
    # -----------------------------------------------------------------------
    md(r"""---

## Part 06 & 07 — Bayes' Theorem, MAP Decoding & Likelihood vs. Prior `[THEORY]` / `[DEDUCTION]`

To choose the single most probable transcription $\hat{W}$ given $X$, **Maximum A Posteriori (MAP)** decoding selects:

$$\hat{W} = \arg\max_W P(W \mid X)$$

Applying **Bayes' Theorem**:

$$P(W \mid X) = \frac{P(X \mid W)\, P(W)}{P(X)}$$

> **Mathematical Note on Continuous Signals**: For continuous-valued acoustic observations, $P(X \mid W)$ is more precisely understood as a **probability density** rather than the probability of one exact waveform. Conventional ASR notation writes $P(X \mid W)$ for simplicity.

Since $X$ is fixed while comparing candidate transcriptions, the marginal evidence $P(X)$ is identical for every candidate and does not affect the $\arg\max$:

$$\boxed{\hat{W} = \arg\max_W P(X \mid W)\, P(W)}$$

| Component | Name | Fundamental Question |
| :--- | :--- | :--- |
| $P(X \mid W)$ | **Acoustic likelihood** | *How compatible is the observed speech $X$ with transcription $W$?* |
| $P(W)$ | **Linguistic prior** | *How plausible is word sequence $W$ in the language?* |
| $P(W \mid X)$ | **Posterior probability** | *How plausible is transcription $W$ given observed speech $X$?* |

*(Caveat: Not every modern End-to-End ASR architecture explicitly implements this Bayesian factorization.)*

### Four Progressive Bayesian Experiments *(Hypothetical Educational Numbers)*
1. **Experiment 1 (Acoustic evidence alone)**: Candidate A (`0.70`), B (`0.50`), C (`0.20`) $\implies$ A looks strongest acoustically.
2. **Experiment 2 (Adding linguistic prior)**: Priors A (`0.10`), B (`0.40`), C (`0.50`) $\implies$ Joint scores `0.07`, `0.20`, `0.10` $\implies$ **B wins!**
3. **Experiment 3 (Normalized Posterior)**: Assuming $\{A, B, C\}$ is the full toy hypothesis space, $P(X) = 0.07 + 0.20 + 0.10 = 0.37$, so:
   $$P(A \mid X) = \frac{0.07}{0.37} \approx 0.189, \qquad P(B \mid X) = \frac{0.20}{0.37} \approx 0.541, \qquad P(C \mid X) = \frac{0.10}{0.37} \approx 0.270$$
4. **Experiment 4 (Interactive Sliders)**: Adjust acoustic likelihoods and normalized priors below to see how posterior rankings shift!"""),

    code(r"""# Interactive Bayesian Exploration: Acoustic Evidence, Normalized Language Prior & Posterior
def plot_bayesian_bars(ax_l, p_a, p_b, p_c, l_a, l_b, l_c):
    # Normalize priors to sum to 1.0
    prior_sum = max(p_a + p_b + p_c, 1e-12)
    priors = np.array([p_a, p_b, p_c]) / prior_sum
    likelihoods = np.array([l_a, l_b, l_c])
    joints = likelihoods * priors
    p_x = max(float(np.sum(joints)), 1e-12)
    posteriors = joints / p_x

    labels = ["Candidate A", "Candidate B", "Candidate C"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
    titles = ["Acoustic Likelihood P(X|W)", "Normalized Prior P(W)", f"Posterior P(W|X)  [P(X)={p_x:.3f}]"]
    colors = ["#2E86C1", "#D68910", "#239B56"]

    for ax, vals, title, col in zip(axes, [likelihoods, priors, posteriors], titles, colors):
        bars = ax.barh(labels[::-1], vals[::-1], color=col, alpha=0.85)
        ax.set_xlim(0, 1.0)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        for bar, v in zip(bars, vals[::-1]):
            ax.text(min(v + 0.02, 0.85), bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=9)

    winner = labels[int(np.argmax(posteriors))]
    plt.suptitle(f"Figure 2: Bayesian Decision Making -> MAP Winner: {winner}", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.show()

# Static educational baseline (Experiments 1-3)
plot_bayesian_bars(None, 0.10, 0.40, 0.50, 0.70, 0.50, 0.20)

# Interactive sliders when ipywidgets is available
if HAS_WIDGETS:
    widgets.interact(
        lambda l_a, l_b, l_c, p_a, p_b, p_c: plot_bayesian_bars(None, p_a, p_b, p_c, l_a, l_b, l_c),
        l_a=widgets.FloatSlider(value=0.70, min=0.05, max=1.0, step=0.05, description="P(X|A)"),
        l_b=widgets.FloatSlider(value=0.50, min=0.05, max=1.0, step=0.05, description="P(X|B)"),
        l_c=widgets.FloatSlider(value=0.20, min=0.05, max=1.0, step=0.05, description="P(X|C)"),
        p_a=widgets.FloatSlider(value=0.10, min=0.01, max=1.0, step=0.05, description="Prior A"),
        p_b=widgets.FloatSlider(value=0.40, min=0.01, max=1.0, step=0.05, description="Prior B"),
        p_c=widgets.FloatSlider(value=0.50, min=0.01, max=1.0, step=0.05, description="Prior C"),
    )"""),

    # -----------------------------------------------------------------------
    # PART 08 — WHEN LINGUISTIC KNOWLEDGE HELPS OR HURTS
    # -----------------------------------------------------------------------
    md(r"""---

## Part 08 — When Linguistic Knowledge Helps—and When It Can Hurt `[THEORY]`

Adding a strong linguistic prior $P(W)$ is not automatically beneficial:

| Situation | Potential Outcome |
| :--- | :--- |
| **Weak acoustic evidence, useful linguistic context** | Improved recognition (disambiguates noisy speech) |
| **Strong acoustic evidence, inappropriate language prior** | Incorrect replacement of valid spoken words |
| **Rare Kashmiri personal names or villages** | Overridden by common dictionary words |
| **Code-switched speech** | Replaced by dominant-language words |
| **Domain mismatch** (e.g., news prior applied to religious WAAZ speech) | Linguistically fluent but contextually wrong output |

This raises a central research question we will investigate quantitatively in **Module 09**:
> *How much linguistic information should influence an acoustic recognition decision?*"""),

    # -----------------------------------------------------------------------
    # PART 09 — MAP VS. EXPECTED RECOGNITION ERROR (WER)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 09 — Why MAP Decoding Does Not Minimize Expected WER `[THEORY]` / `[DEDUCTION]`

Mathematically, MAP decoding $\arg\max_W P(W \mid X)$ minimizes **zero-one sequence loss** ($\mathcal{L}_{0-1}(\hat{W}, W^*) = 1$ if $\hat{W} \neq W^*$, else $0$), giving expected risk $R(\hat{W} \mid X) = 1 - P(\hat{W} \mid X)$.

However, **the most probable complete sentence does not necessarily have the lowest expected Word Error Rate!**

Consider a 3-sentence hypothesis space with posterior probabilities:
- `"The cat sat"`: $0.40$ (**MAP winner**)
- `"A dog ran"`: $0.35$
- `"A dog sat"`: $0.25$

Let's compute the expected WER of each candidate in Python:
- $R_{\text{WER}}(\text{"The cat sat"}) = 0.40(0) + 0.35(1) + 0.25\left(\frac{2}{3}\right) \approx \mathbf{0.5167}$
- $R_{\text{WER}}(\text{"A dog sat"}) = 0.40\left(\frac{2}{3}\right) + 0.35\left(\frac{1}{3}\right) + 0.25(0) \approx \mathbf{0.3833}$

**Scientific Insight**: *The best prediction depends on how we define an error.* This directly motivates Minimum Bayes Risk and MWER research later in the course."""),

    code(r"""# Worked Verification: MAP Winner vs. Minimum Expected WER Winner
hyps = [
    ("The cat sat", 0.40),
    ("A dog ran",   0.35),
    ("A dog sat",   0.25),
]

print(f"{'Candidate':15s} | {'Posterior P(W|X)':>16s} | {'Expected WER':>12s}")
print("-" * 50)
for cand, _ in hyps:
    exp_wer = 0.0
    c_words = cand.split()
    for true_w, p_true in hyps:
        t_words = true_w.split()
        wer = levenshtein_distance(t_words, c_words) / len(t_words)
        exp_wer += p_true * wer
    print(f"{cand:15s} | {dict(hyps)[cand]:16.2f} | {exp_wer:12.4f}")"""),

    # -----------------------------------------------------------------------
    # PART 10 — HISTORICAL EVOLUTION OF ASR
    # -----------------------------------------------------------------------
    md(r"""---

## Part 10 — Historical Evolution of ASR (Overlapping Scientific Questions) `[THEORY]`

Historical ASR paradigms did **not** simply replace one another in strict isolation—they represent **overlapping, coexisting scientific developments**, each addressing a concrete bottleneck:

| Approach | Scientific Question It Addressed |
| :--- | :--- |
| **Template matching** | Can we recognize speech by directly comparing recorded examples? |
| **Dynamic time warping (DTW)** | Can we compare speech spoken at different speeds? |
| **Statistical modelling** | Can we represent acoustic and linguistic uncertainty mathematically? |
| **Hidden Markov Models (HMMs)** | Can we model hidden temporal state sequences inside speech? |
| **Hybrid neural systems** | Can neural networks learn better acoustic representations within structured models? |
| **End-to-end systems** | Can we learn direct speech-to-token mappings without separately engineering every component? |
| **Self-supervised foundation models** | *Pretraining & adaptation strategies* supporting end-to-end and other architectures when labeled data is scarce |

Let's visualize **two recordings of Kashmiri speech (`EDU-001` vs. `EDU-002`)** to see why direct template comparison fails across speakers and speeds (motivating DTW and statistical models in Module 06)."""),

    code(r"""# Visual Motivation for DTW & Statistical Modelling: Speaker & Speed Differences
a1, sr1, m1 = load_teaching_audio("EDU-001")
a2, sr2, m2 = load_teaching_audio("EDU-002")
if a1 is not None and a2 is not None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8))
    axes[0].plot(np.arange(len(a1))/sr1, a1, linewidth=0.5, color="#1F618D")
    axes[0].set_title(f"{m1['sample_id']} ({len(a1)/sr1:.2f}s)")
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(np.arange(len(a2))/sr2, a2, linewidth=0.5, color="#B9770E")
    axes[1].set_title(f"{m2['sample_id']} ({len(a2)/sr2:.2f}s)")
    axes[1].set_xlabel("Time (s)"); axes[1].grid(True, alpha=0.3)

    plt.suptitle("Figure 3: Why One Fixed Waveform Template Cannot Represent Different Speakers/Speeds",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 11 — ANATOMY OF AN ASR SYSTEM (VISUAL PIPELINE)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 11 — Anatomy of an ASR System `[THEORY]`

Below is a **conceptual 8-stage ASR pipeline** illustrated with one real Kashmiri utterance (`EDU-001`). Real systems often combine, omit, or reorganize stages. Also note that **model output normalization**, **evaluation normalization**, and **user-facing text formatting** serve distinct purposes and should not be treated as interchangeable.

| Component | Illustrative Input | Illustrative Output |
| :--- | :--- | :--- |
| **1. Audio acquisition** | Physical Kashmiri speech | Digital `.wav` audio (`EDU-001`) |
| **2. Preprocessing** | Raw waveform | Conditioned 16 kHz mono waveform |
| **3. Acoustic representation** | Audio samples | Structured frame-level features |
| **4. Acoustic modelling** | Acoustic features | Candidate speech-unit scores |
| **5. Sequence prediction** | Many frame scores | Candidate character/token sequences |
| **6. Decoding** | Candidate sequences + LM | Ranked transcriptions |
| **7. Text normalization** | Raw predicted characters | Standardized orthography |
| **8. Final output** | Processed prediction | User-facing transcript (`نن بچہٕ ییٚمس ونان چھ أسۍ`) |"""),

    code(r"""# Visual Illustration 4: Conceptual 8-Stage ASR Pipeline
fig, ax = plt.subplots(figsize=(11.5, 2.8))
ax.axis("off")
steps = ["1. Audio\nAcquisition", "2. Pre-\nprocessing", "3. Acoustic\nRepr.", "4. Acoustic\nModelling",
         "5. Sequence\nPrediction", "6. Decoding\n+ LM", "7. Text\nNorm.", "8. Final\nTranscript"]
cols = ["#EAECEE", "#D6EAF8", "#D1F2EB", "#FCF3CF", "#FDEBD0", "#E8DAEF", "#FADBD8", "#D5F5E3"]
xs = np.linspace(0.06, 0.94, len(steps))
for i, (lbl, col, x) in enumerate(zip(steps, cols, xs)):
    box = mpatches.FancyBboxPatch((x - 0.052, 0.32), 0.104, 0.42, boxstyle="round,pad=0.012",
                                  facecolor=col, edgecolor="#333333", linewidth=1.2)
    ax.add_patch(box)
    ax.text(x, 0.53, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold")
    if i < len(steps) - 1:
        ax.annotate("", xy=(xs[i+1] - 0.055, 0.53), xytext=(x + 0.055, 0.53),
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
ax.set_title("Figure 4: Conceptual 8-Stage ASR Pipeline (Architectures May Merge or Omit Blocks)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 12 — WER AND CER (VISUAL ALIGNMENT & CONVENTIONS)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 12 — Measuring Recognition Errors: WER and CER `[THEORY]`

We compare a hypothesis $H$ against a reference $R$ (of $N$ words) by counting minimum-edit operations:
- **Substitution ($S$)**: A reference word is replaced by a different word.
- **Deletion ($D$)**: A reference word is omitted.
- **Insertion ($I$)**: A word appears in the hypothesis without a corresponding reference word under the selected edit alignment *(note: an insertion error is **not** automatically a hallucination)*.

$$\mathrm{WER} = \frac{S + D + I}{N} \times 100\%$$

**CER** uses the exact same formula at the character level *(noting that Unicode codepoints and visual grapheme clusters can differ in Perso-Arabic scripts!)*.

### Key Evaluation Concepts
- **WER Can Exceed 100%**: Because $I$ is unbounded while $N$ is fixed, $S+D+I > N \implies \mathrm{WER} > 100\%$.
- **Corpus-Level WER vs. Mean Utterance WER**: $\frac{\sum (S_i + D_i + I_i)}{\sum N_i}$ weights utterances by length; averaging per-utterance WERs treats 1-word and 30-word sentences equally and gives a different number!
- **Empty References ($N = 0$)**: Mathematically undefined ($0$ in denominator). Any non-zero score (such as `100%` when $H$ is non-empty in `src/evaluation/metrics.py`) is an **engineering convention**, not a mathematical law.
- **Comparable Protocols**: Fair comparisons require comparable evaluation protocols and documented normalization policies (legitimate model-specific preprocessing may differ).
- **Consistent Units**: We report all WER/CER values consistently as **percentages (`%`)**. *(Levenshtein DP is deferred to Module 10.)*

Let's visualize a word-by-word alignment (**Green** = Match, **Orange** = Substitution, **Red** = Deletion, **Blue** = Insertion)!"""),

    code(r"""# Visual Illustration 5: Color-Coded Word Alignment (S=1, D=1, I=0, N=5 -> WER = 40.0%)
ref_words = ["I", "want", "to", "learn", "speech"]
hyp_words = ["I", "need", "—", "learn", "speech"]
ops       = ["Match", "S", "D", "Match", "Match"]
op_colors = {"Match": "#D5F5E3", "S": "#FDEBD0", "D": "#FADBD8", "I": "#D6EAF8"}

fig, ax = plt.subplots(figsize=(9.5, 2.5))
ax.axis("off")
col_xs = np.linspace(0.18, 0.90, len(ref_words))
ax.text(0.04, 0.72, "Reference", fontweight="bold", fontsize=10, va="center")
ax.text(0.04, 0.45, "Hypothesis", fontweight="bold", fontsize=10, va="center")
ax.text(0.04, 0.18, "Operation", fontweight="bold", fontsize=10, va="center")

for x, rw, hw, op in zip(col_xs, ref_words, hyp_words, ops):
    ax.text(x, 0.72, rw, ha="center", va="center", fontsize=10.5)
    ax.text(x, 0.45, hw, ha="center", va="center", fontsize=10.5)
    badge = mpatches.FancyBboxPatch((x - 0.06, 0.08), 0.12, 0.20, boxstyle="round,pad=0.01",
                                    facecolor=op_colors[op], edgecolor="#555555")
    ax.add_patch(badge)
    ax.text(x, 0.18, op, ha="center", va="center", fontsize=9.5, fontweight="bold")

ax.set_title("Figure 5: Word Alignment Example (S=1, D=1, I=0, N=5 -> WER = 40.0%)", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 13 — EVALUATING OUR KASHMIRI ASR PREDICTIONS (VERIFIED EXAMPLES)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 13 — Evaluating Our Kashmiri ASR Predictions (Practical Lab 02) `[OBSERVED]`

Now let's run `calculate_wer_and_cer()` from `src/evaluation/metrics.py` (converting its fractional output to `%` consistently) on three real, verified pairs from `dev_c_clean_e2201_temp108_predictions.jsonl`:
1. `kac_001637`: Exact match (`0.00%` WER).
2. `waaz_759ca717`: `REF` has **5** whitespace tokens (`تس اوس راوُن خوش کران`), while `HYP` has **7** whitespace tokens (`بنٛد تۄہہ سہ آس لون خۄش کران`), giving 6 edits ($6/5 = \mathbf{120.00\%}$ WER).
3. `waaz_b1838a9f`: `REF` writes numerals `1908` and `2006`, while `HYP` outputs spoken Kashmiri number words. *Caution: this demonstrates strong normalization sensitivity; full semantic equivalence requires independent verification by a Kashmiri speaker.*"""),

    code(r"""# Practical Lab 02: Evaluating Verified Kashmiri Reference/Hypothesis Pairs
samples = [
    ("kac_001637 (Exact Match)", "مطلب", "مطلب"),
    ("waaz_759ca717 (5 ref words, 7 hyp words -> >100% WER)", "تس اوس راوُن خوش کران", "بنٛد تۄہہ سہ آس لون خۄش کران"),
    ("waaz_b1838a9f (Numerals vs Spoken Words)", "دینا ناتھ اوس زامت 1908 مَنٛز تہِ مود 2006 مَنٛز", "دینہ ناتھ اوس زامت کنوہ شیتھ ٲٹھس منٛز تہٕ مود زٕ ساس شےٚ ہس منٛز"),
]

total_edits, total_words = 0, 0
utt_wers = []

for label, ref, hyp in samples:
    raw = calculate_wer_and_cer(ref, hyp, normalize=False)
    norm = calculate_wer_and_cer(ref, hyp, normalize=True)
    n_ref = len(ref.split())
    n_hyp = len(hyp.split())
    total_edits += norm["word_dist"]
    total_words += norm["ref_words"]
    utt_wers.append(norm["wer"] * 100.0)

    print(f"=== {label} ===")
    print(f"  Word counts: REF={n_ref}, HYP={n_hyp}")
    print(f"  Raw  WER: {raw['wer']*100:6.2f}% | Raw  CER: {raw['cer']*100:6.2f}%")
    print(f"  Norm WER: {norm['wer']*100:6.2f}% | Norm CER: {norm['cer']*100:6.2f}%\n")

print(f"Corpus-level Norm WER : {(total_edits / total_words) * 100:.2f}% ({total_edits}/{total_words})")
print(f"Mean Utterance WER    : {np.mean(utt_wers):.2f}%  <-- Notice the difference!")"""),

    # -----------------------------------------------------------------------
    # PART 14 & 15 — RESEARCH ACTIVITY, EXERCISES, QUIZ & CLOSING
    # -----------------------------------------------------------------------
    md(r"""---

## Part 14 — Collaborative Research Activity: What Constitutes a Recognition Error?

Using designated classroom/development predictions (never the sealed test set), annotate 5–8 Kashmiri reference-prediction pairs across these 10 dimensions and log them into `teaching/manuscript/RESEARCH_LOG.md`:
- `Acoustic uncertainty` (listening), `Substitution errors`, `Deletion errors`, `Insertion errors`, `Character errors`, `Orthographic variation`, `Numeric formatting`, `Semantic differences`, `Normalization sensitivity`, and `Open research questions` (`[HYPOTHESIS]`). *(Do not claim specific acoustic/linguistic causes before studying acoustics and model architecture.)*

---

## Part 15 — Summary & Transition to Lecture 03

Today we turned speech recognition into a formal inference problem under uncertainty ($X \to W$), derived Bayesian MAP decoding and normalized posteriors, saw why MAP differs from expected WER, traced the overlapping evolution of ASR, and examined WER/CER alignment and pitfalls.

**Closing Question**: *If these mathematical formulations and ASR approaches already exist, why does reliable speech recognition remain such a challenging research problem for Kashmiri?* That launches **Lecture 03**.

---

## Exercises
1. **Deterministic Computation vs. Probabilistic Modelling**: Explain why a deterministic Python `argmax` function over probabilities does *not* contradict probabilistic ASR modelling.
2. **Posterior Normalization**: Given $P(X \mid W_1)=0.60, P(W_1)=0.10$ and $P(X \mid W_2)=0.30, P(W_2)=0.40$ (covering the full toy space), compute $P(X)$ and both normalized posteriors $P(W_1 \mid X), P(W_2 \mid X)$.
3. **WER > 100% & Corpus vs. Utterance Average**: Compute corpus-level WER vs. mean-utterance WER for two utterances: Utterance 1 ($N_1=2$, $3$ edits) and Utterance 2 ($N_2=10$, $1$ edit).

<details>
<summary><b>Click to reveal Worked Solutions</b></summary>

1. Probabilistic modelling represents uncertainty about the hidden word sequence via probabilities; `argmax` is a deterministic decision rule applied to that distribution.
2. Joint scores: $0.06$ and $0.12$; $P(X) = 0.18$; $P(W_1 \mid X) = 1/3 \approx \mathbf{0.333}$, $P(W_2 \mid X) = 2/3 \approx \mathbf{0.667}$.
3. Corpus WER $= \frac{3+1}{2+10} \times 100\% = \mathbf{33.33\%}$; Mean utterance WER $= \frac{150\% + 10\%}{2} = \mathbf{80.00\%}$.

</details>

---

## Concept Check Quiz
1. Which statement accurately describes ASR?
   - A) ASR is an inference problem under uncertainty whose decoding implementation can be deterministic.
   - B) Deterministic algorithms cannot compute probability distributions.
2. Which decision rule minimizes expected zero-one sequence loss?
   - A) Choosing the highest acoustic likelihood $P(X \mid W)$ alone.
   - B) MAP decoding $\arg\max_W P(W \mid X)$.
3. Does the MAP winner always have the lowest expected WER?
   - A) Yes, always. | B) No—we showed a counterexample (`0.5167` vs. `0.3833`).
4. What is true about empty-reference ($N=0$) WER?
   - A) Mathematically undefined ($0$ in denominator); non-zero scores are engineering conventions.
   - B) Universally defined as $100\%$ by pure mathematics.

<details>
<summary><b>Click to reveal Quiz Answer Key</b></summary>

1. **A** | 2. **B** | 3. **B** | 4. **A**

</details>

---

## References
1. **Bahl, L. R., Jelinek, F., & Mercer, R. L.** (1983). *A maximum likelihood approach to continuous speech recognition*. IEEE TPAMI.
2. **Jurafsky, D., & Martin, J. H.** (2024). *Speech and Language Processing* (3rd ed. draft).
3. **EduCasheer Evaluation Artifacts**: `src/evaluation/metrics.py`, `kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl`."""),

    # INSTRUCTOR APPENDIX
    md(r"""---

<details>
<summary><b>Appendix: Instructor Delivery Guide (75-Minute Classroom Plan)</b></summary>

- **00:00 – 00:15 (Opening Listening Experiment)**: Play `EDU-001`, `EDU-003`, `EDU-004` before revealing transcripts; compare student guesses to motivate $P(W \mid X)$.
- **00:15 – 00:35 (Bayes, Sliders & MAP vs. WER)**: Walk through Experiments 1–4 with live `ipywidgets` sliders; demonstrate how strong priors can override rare Kashmiri names; run the `0.5167` vs. `0.3833` MAP-vs-WER cell.
- **00:35 – 00:55 (Evolution & 8-Stage Pipeline)**: Show `EDU-001` vs. `EDU-002` waveforms to motivate DTW/statistical models; trace Figure 4 pipeline.
- **00:55 – 01:15 (WER Alignment, Pitfalls & Lab 02)**: Walk through Figure 5 color-coded alignment, corpus vs. utterance WER, and the 3 real Kashmiri pairs; assign the 10-field preliminary error-analysis activity.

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
