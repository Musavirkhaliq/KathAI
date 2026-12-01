#!/usr/bin/env python3
"""
Rebuilds Lecture 03 (`lecture_03.ipynb`) into an interactive, visually rich,
evidence-driven, book-ready and live-teaching-ready Jupyter Notebook following
the 15-part revised blueprint and all scientific verification requirements.
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
NB_PATH = BASE_DIR / "teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/lecture_03.ipynb"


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
    md(r"""# Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey

**Course**: *Speech Science and Automatic Speech Recognition: From First Principles to Research*  
**Module 01**: Understanding Speech and Our Research Problem  
**Central Question**: *Why did existing speech recognition technologies struggle with Kashmiri, and how are we approaching this research problem?*

---

### Learning Objectives
By the end of this lecture, you will be able to:
1. Explain **what makes a language low-resource** across eight computational, linguistic, and human dimensions—and why raw hours of audio do not equal supervised training data.
2. Articulate the **societal and scientific motivation** for Kashmiri speech technology without making premature novelty claims.
3. Trace our **question-driven research journey** (hypotheses, experiments, unexpected findings, corrections, and open problems) rather than memorizing stage numbers.
4. Separate incompatible benchmark conditions (historical external baselines, controlled `WS-9` external tests, development assessment, sealed test, and spontaneous `WAAZ`), and spot numerical inconsistencies requiring verification.
5. Audit an ASR claim using an **11-field evidence provenance checklist** and inspect real Kashmiri transcriptions with audio playback and alignments.
6. Understand how **Modules 02–12** systematically answer the scientific questions raised by our research.

> **Prerequisite Boundary**: Module 01 (Lectures 01–02), basic probability, and WER/CER definitions. Wave equations, Fourier/STFT, neural networks, HMMs/CTC, beam search, and statistical significance testing appear **only as future roadmap questions** for Modules 02–12.

### Environment & Reusable Setup
Run Cell 1 once to initialize portable repository paths and load our verified teaching manifest (`teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl`)."""),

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

REPO_ROOT = Path.cwd().resolve()
while not (
    (REPO_ROOT / "src").exists()
    and (REPO_ROOT / "teaching").exists()
    and (REPO_ROOT / "kashmiri_dataset").exists()
) and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

if (REPO_ROOT / "src").exists() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import calculate_wer_and_cer

MANIFEST_PATH = REPO_ROOT / "teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl"
TEACHING_SAMPLES = {}
if MANIFEST_PATH.exists():
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                TEACHING_SAMPLES[row["sample_id"]] = row

def load_teaching_audio(sample_id: str):
    if not HAS_SOUNDFILE or sample_id not in TEACHING_SAMPLES:
        return None, None, None
    meta = TEACHING_SAMPLES[sample_id]
    wav_path = REPO_ROOT / meta["audio_path"]
    if not wav_path.exists():
        print(f"[MISSING AUDIO] {wav_path}")
        return None, None, meta
    raw, sr = sf.read(str(wav_path))
    audio = np.mean(raw, axis=1) if raw.ndim > 1 else raw
    return audio, sr, meta

print(f"Repository root : {REPO_ROOT}")
print(f"Teaching samples: {len(TEACHING_SAMPLES)} verified entries loaded")"""),

    # -----------------------------------------------------------------------
    # PART 01 — CAN EXISTING AI RECOGNISE KASHMIRI? (OPENING DEMONSTRATION)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 01 — Opening Experiment: Can Existing AI Recognise Kashmiri?

Before discussing theories or timelines, **listen first** to a real Kashmiri utterance (`EDU-001`, clean read speech) and try to transcribe what you hear.

Then compare what **different systems** do when confronted with Kashmiri (`[OBSERVED]` from verified repository evaluations—never fabricated):
- **Human Kashmiri speaker** (verified reference): `نن بچہٕ ییٚمس ونان چھ أسۍ`
- **Historical zero-shot & external baselines (`STAGE-06` / `WS-9`)**:
  - `Whisper Large-v3` (historical `STAGE-06` `val.jsonl`): **84.12% WER**
  - `IndicConformer 600M` (historical `STAGE-06` vs. controlled `WS-9` `val_eligible_6728.jsonl`): **62.14%** (`STAGE-06`) / **27.54% CTC, 22.06% RNN-T** (`WS-9`)
  - Community XLS-R models (`WS-9` controlled audit): `Khushi v6` **80.33% pilot WER**; `Muzaffar786/wav2vec2-kashmiri-jhon-data-one` **100.0% empty outputs**
- **Our `E22-01` Kashmiri model** (optional live inference via `src/asr/transcribe.py` toggle below, or verified cached predictions in Part 09).

> **Question**: *These systems were trained on massive multilingual speech corpora. Why do they still struggle—or behave inconsistently—on a language spoken by millions of people?*"""),

    code(r"""# Opening Listening Demo + Optional Controlled Inference Hook (src/asr/transcribe.py)
audio_01, sr_01, meta_01 = load_teaching_audio("EDU-001")
if audio_01 is not None:
    print(f"Listen to {meta_01['sample_id']} ({meta_01['recording_category']}, {len(audio_01)/sr_01:.2f}s):")
    display(Audio(audio_01, rate=sr_01))
    print(f"Verified Human Reference: {meta_01['transcript']}")

# Set RUN_LIVE_INFERENCE = True only in a dedicated classroom GPU session (never on sealed test data)
RUN_LIVE_INFERENCE = False
if RUN_LIVE_INFERENCE and audio_01 is not None:
    from src.asr.transcribe import KashmiriASR
    engine = KashmiriASR()
    res = engine.transcribe(REPO_ROOT / meta_01["audio_path"], normalize=True, use_kenlm=True)
    print("Live E22-01 Prediction:", res.get("text", ""))
else:
    print("[INFO] Using verified cached predictions in Part 09 (toggle RUN_LIVE_INFERENCE=True to run live).")"""),

    # -----------------------------------------------------------------------
    # PART 02 & 03 — WHY SPEECH TECHNOLOGY MATTERS & LOW-RESOURCE REALITY
    # -----------------------------------------------------------------------
    md(r"""---

## Part 02 & 03 — Why Speech Technology Matters & What Makes a Language Low-Resource `[THEORY]`

### Why Speech Technology Matters for Underserved Languages
Developing reliable ASR for Kashmiri is not merely an academic benchmark exercise. Voice technology enables:
- Native-language access to digital interfaces for users who struggle with written keyboards.
- Preserving and indexing **oral histories, cultural recordings, and searchable audio archives**.
- Educational tools, accessibility technologies, and future speech translation / conversational AI.

We distinguish three ways of building ASR: (1) wrapping an existing API, (2) adapting an existing model (which can itself be rigorous science when properly controlled), and (3) **developing a reliable low-resource ASR research system**—our project's objective, building transparently atop open architectures like `XLS-R 300M` and `KenLM`.

### Low-Resource Status Is Multidimensional
Millions of people speak Kashmiri, yet it remains computationally low-resource across **eight dimensions** (established through dataset/literature audits rather than speaker count):

| Resource Dimension | Core Question |
| :--- | :--- |
| **Acoustic resources** | How much usable, uncorrupted speech is available? |
| **Labelled resources** | How much speech has accurate, verified transcriptions? |
| **Linguistic resources** | Are phonetic/grammatical analyses integrated with computational tools? |
| **Text resources** | Is clean machine-readable text available for language modelling? |
| **Orthographic resources** | Are spelling and diacritic conventions consistent? |
| **Computational resources** | Can researchers run controlled training and ablations? |
| **Evaluation resources** | Are speaker-disjoint, multi-domain benchmarks available? |
| **Human resources** | Are native speakers, annotators, and linguists available? |

Even **141.61 raw hours (`75,679` samples in `STAGE-01`)** does *not* equal 141 hours of clean supervised training data! Let's visualize the multidimensional resource gap and the raw-to-eligible data lifecycle."""),

    code(r"""# Visual Illustration 1 & 2: Multidimensional Low-Resource Reality & Raw-to-Eligible Data Funnel
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))

# Left: Conceptual Raw -> Eligible Data Funnel
funnel_steps = [
    "Raw Speech Recordings (e.g., 141.61h / 75,679)",
    "Language Verification (Exclude non-Kashmiri)",
    "Audio Quality & Sample-Rate Check",
    "Transcription Verification & Normalization",
    "Duplicate & Contamination Removal",
    "Speaker Identification & Disjoint Splitting",
    "Eligible Supervised Training / Eval Data"
]
ys = np.linspace(0.88, 0.12, len(funnel_steps))
widths = np.linspace(0.90, 0.48, len(funnel_steps))
for i, (lbl, y, w) in enumerate(zip(funnel_steps, ys, widths)):
    col = "#D6EAF8" if i < len(funnel_steps) - 1 else "#D5F5E3"
    box = mpatches.FancyBboxPatch((0.5 - w/2, y - 0.045), w, 0.09, boxstyle="round,pad=0.01",
                                  facecolor=col, edgecolor="#2C3E50", linewidth=1.1)
    ax1.add_patch(box)
    ax1.text(0.5, y, lbl, ha="center", va="center", fontsize=8.2, fontweight="bold")
    if i < len(funnel_steps) - 1:
        ax1.annotate("", xy=(0.5, ys[i+1] + 0.05), xytext=(0.5, y - 0.05),
                     arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))
ax1.axis("off")
ax1.set_title("Figure 1: Why Raw Audio Hours != Eligible Training Data", fontsize=10.5, fontweight="bold")

# Right: 8 Dimensions of Low-Resource Status
dims = ["Acoustic", "Labelled", "Linguistic", "Text", "Orthographic", "Compute", "Benchmarks", "Human Experts"]
ax2.axis("off")
for idx, d in enumerate(dims):
    row, col = divmod(idx, 2)
    x = 0.06 + col * 0.48
    y = 0.78 - row * 0.21
    b = mpatches.FancyBboxPatch((x, y), 0.40, 0.14, boxstyle="round,pad=0.015",
                                facecolor="#FCF3CF", edgecolor="#B7950B", linewidth=1.2)
    ax2.add_patch(b)
    ax2.text(x + 0.20, y + 0.07, d + " Resources", ha="center", va="center", fontsize=9, fontweight="bold")
ax2.set_title("Figure 2: Eight Dimensions of Low-Resource Status", fontsize=10.5, fontweight="bold")

plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 04, 05 & 06 — WHY KASHMIRI IS HARD + QUESTION-DRIVEN JOURNEY
    # -----------------------------------------------------------------------
    md(r"""---

## Part 04, 05 & 06 — Kashmiri Speech Variability & Our Question-Driven Journey

Let's listen to two contrasting Kashmiri domains (`EDU-003` Bolbosh broadcast vs. `EDU-005` Kashmiri–English code-switched) to appreciate why real-world Kashmiri speech is challenging before touching models.

### Eight Driving Research Questions (Not Stage Memorization!)
1. **Is there sufficient Kashmiri speech data?** $\to$ Corpus collection & consolidation (`STAGE-01`)
2. **Can existing ASR models recognise Kashmiri?** $\to$ External baseline evaluations (`STAGE-06`, `WS-9`)
3. **Can knowledge transfer from neighbouring languages?** $\to$ Cross-lingual experiments (`STAGE-06`)
4. **Can pretrained speech models be adapted?** $\to$ `XLS-R 300M` fine-tuning (`B-01`)
5. **Can we improve acoustic recognition?** $\to$ Data scaling & training ablations (`B-02C`, `E22-01`)
6. **Can linguistic knowledge improve predictions?** $\to$ Kashmiri `KenLM` & calibration
7. **Are our evaluation results reliable?** $\to$ Forensic audits (speaker leakage, 22.05 kHz defect, exact slicing)
8. **What problems remain?** $\to$ Spontaneous speech (`WAAZ`), dialects, code-switching, acoustic confusions

Notice that **research is iterative, not linear**—unexpected findings forced us to revise hypotheses and re-audit earlier assumptions!"""),

    code(r"""# Multi-domain Kashmiri listening + Visual Research Journey & Iterative Hypothesis Cycle
for sid in ["EDU-003", "EDU-005"]:
    a, sr, m = load_teaching_audio(sid)
    if a is not None:
        print(f"{sid}: {m['recording_category']} ({len(a)/sr:.2f}s)")
        display(Audio(a, rate=sr))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.3, 1.0]})
ax1.axis("off")
journey = [
    ("1. Research Question: Can existing AI recognise Kashmiri?", "#D6EAF8"),
    ("2. Initial Baselines & Observation: High error rates", "#FADBD8"),
    ("3. New Questions: Data, language, acoustics, or evaluation?", "#FCF3CF"),
    ("4. Investigations: Corpus, XLS-R, scaling, KenLM", "#D1F2EB"),
    ("5. Unexpected Findings: Leakage, 22.05 kHz defect, inconsistencies", "#F5B7B1"),
    ("6. Corrections -> Current System (Improved but Imperfect)", "#D5F5E3"),
    ("7. Open Research: Spontaneous WAAZ, dialects, code-switching", "#E8DAEF"),
]
ys = np.linspace(0.90, 0.10, len(journey))
for i, (txt, col) in enumerate(journey):
    y = ys[i]
    b = mpatches.FancyBboxPatch((0.04, y - 0.045), 0.92, 0.09, boxstyle="round,pad=0.01",
                                facecolor=col, edgecolor="#333333", linewidth=1.1)
    ax1.add_patch(b)
    ax1.text(0.50, y, txt, ha="center", va="center", fontsize=8.3, fontweight="bold")
    if i < len(journey) - 1:
        ax1.annotate("", xy=(0.50, ys[i+1] + 0.05), xytext=(0.50, y - 0.05),
                     arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))
ax1.set_title("Figure 3: Question-Driven Research Journey", fontsize=10.5, fontweight="bold")

# Right: Iterative Hypothesis Cycle
ax2.axis("off")
nodes = [(0.50, 0.80, "Hypothesis", "#D6EAF8"), (0.82, 0.50, "Experiment", "#FCF3CF"),
         (0.50, 0.20, "Unexpected\nResult", "#FADBD8"), (0.18, 0.50, "Forensic\nInvestigation", "#D5F5E3")]
for x, y, lbl, col in nodes:
    b = mpatches.FancyBboxPatch((x - 0.16, y - 0.10), 0.32, 0.20, boxstyle="round,pad=0.02",
                                facecolor=col, edgecolor="#333333", linewidth=1.3)
    ax2.add_patch(b)
    ax2.text(x, y, lbl, ha="center", va="center", fontsize=9, fontweight="bold")
arrows = [((0.66, 0.74), (0.78, 0.61)), ((0.78, 0.39), (0.66, 0.26)),
          ((0.34, 0.26), (0.22, 0.39)), ((0.22, 0.61), (0.34, 0.74))]
for start, end in arrows:
    ax2.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.8, color="#2C3E50"))
ax2.set_title("Figure 4: Non-Linear Scientific Discovery Cycle", fontsize=10.5, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 07 & 08 — EVIDENCE AUDIT & WHY RESULTS REQUIRE VERIFICATION
    # -----------------------------------------------------------------------
    md(r"""---

## Part 07 & 08 — Research Evidence & Why Results Require Verification `[OBSERVED]`

**Core Scientific Rule**: *A WER value without its experimental context is not a complete scientific result.*  
Never merge results across different datasets, checkpoints, decoder heads, or normalization policies into a single misleading leaderboard! We separate our evidence into **three distinct groups**:

### Group A — Historical Baseline Observations (`STAGE-06`, early `val.jsonl`)
- `Whisper Large-v3`: **84.12% WER** (note: characterizing outputs as "hallucination loops" requires inspecting actual repetitive predictions and defining an operational threshold).
- `IndicConformer 600M`: **62.14% WER**.
- Community XLS-R models: **49.80%–52.40% WER**.

### Group B — Controlled External Audit (`WS-9`, `val_eligible_6728.jsonl`, $N=6,728$)
Re-evaluating public models under standardized normalization yielded dramatically different numbers:
- `IndicConformer-600M` scored **27.54% CTC WER** and **22.06% RNN-T WER** (scoring `15.05%` on `IndicVoices` vs. `66.58%–68.14%` on `openslr_slr122`; note that **shared dataset source $\neq$ confirmed evaluation leakage** without sample-level checks!).
- `Khushi v6` scored **80.33% pilot WER**, while `Muzaffar786/wav2vec2-kashmiri-jhon-data-one` emitted **100.0% empty predictions** *(candidate explanations include head/tokenizer/decoding incompatibility or collapse—requiring verification before asserting a single cause)*.

### Group C — Internal Certified Partitions (`FINAL_MODEL_COMPARISON.md` & `METRIC_RECONCILIATION.md`)
- **Clean Diagnostic Dev (`dev_assessment.jsonl`, `1,001` utts / `16,845` words)**: `E22-01` = **24.12% WER** (calibrated KenLM).
- **Sealed Final Test (`stage22b_final_test`, `5,923` utts / `120,816` words)**: `E22-01` = **28.99% WER** (standard KenLM).
- **Spontaneous Conversational (`dev_b_waaz_val.jsonl`, `127` utts / `1,262` words)**: `B-02C` = **51.80% WER** vs. `E22-01` = **46.12% WER** ($\Delta = -5.68\text{ pp}$, $\approx 11\%$ relative reduction—yet nearly half the words are still wrong!).

### Numerical Discrepancy Check (`51.80%` on `1,262` words)
Let's check in Python whether `51.80%` can come from an exact integer error count over `1,262` reference words, and plot the three benchmark groups **strictly as separate panels**!"""),

    code(r"""# Verifying Numerical Consistency & Plotting Strictly Separate Benchmark Panels
N_waaz = 1262
for e in [582, 653, 654]:
    print(f"Errors = {e} / {N_waaz} -> WER = {(e / N_waaz) * 100:.2f}%")
print("Notice: Neither 653 (51.74%) nor 654 (51.82%) equals 51.80%!")
print("-> Flagged as an unresolved reporting/normalization/denominator discrepancy for Module 10 audit.\n")

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))

# Panel A: Historical Stage-06
m_a = ["Whisper\nLarge-v3", "IndicConf.\n(Stage 06)", "Community\nXLS-R (hist)"]
v_a = [84.12, 62.14, 51.10]  # midpoint of 49.80-52.40 shown as range note
axes[0].bar(m_a, v_a, color="#E6B0AA", edgecolor="#78281F")
axes[0].set_ylim(0, 100); axes[0].set_ylabel("Reported WER (%)")
axes[0].set_title("Panel A: Historical STAGE-06\n(Early val.jsonl)", fontsize=9.5, fontweight="bold")
axes[0].grid(axis="y", alpha=0.3)

# Panel B: Controlled WS-9 (N=6,728)
m_b = ["IndicConf.\nRNN-T", "Educasheer\nB-02A+LM", "IndicConf.\nCTC"]
v_b = [22.06, 26.30, 27.54]
axes[1].bar(m_b, v_b, color="#AED6F1", edgecolor="#1B4F72")
axes[1].set_ylim(0, 100)
axes[1].set_title("Panel B: Controlled WS-9\n(val_eligible_6728, N=6,728)", fontsize=9.5, fontweight="bold")
axes[1].grid(axis="y", alpha=0.3)

# Panel C: Internal Partitions (Separated!)
m_c = ["E22-01\nDev Assess", "E22-01\nSealed Test", "E22-01\nWAAZ Val", "B-02C\nWAAZ Val*"]
v_c = [24.12, 28.99, 46.12, 51.80]
axes[2].bar(m_c, v_c, color=["#ABEBC6", "#82E0AA", "#F9E79F", "#FAD7A0"], edgecolor="#333333")
axes[2].set_ylim(0, 100)
axes[2].set_title("Panel C: Internal Partitions\n(*51.80% flagged for audit)", fontsize=9.5, fontweight="bold")
axes[2].grid(axis="y", alpha=0.3)

plt.suptitle("Figure 5: Strictly Separated Benchmark Panels (Never Merge Incompatible Evaluations)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 09 & 10 — WHAT OUR MODELS CAN AND CANNOT DO (REAL TRANSCRIPTIONS)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 09 & 10 — What Our Current Models Can and Cannot Do (Practical Lab) `[OBSERVED]`

Below we inspect **six explicitly selected, verified predictions** from `dev_c_clean_e2201_temp108_predictions.jsonl` (`model = E22-01_Temp1.08`), spanning clean matches, orthographic variants, missing repetitions, insertions, spontaneous WAAZ failures, and loanword/code-switching artifacts.

> **Epistemic Discipline**: Observe the error patterns first, then propose candidate explanations strictly as `[HYPOTHESIS]`—never as proven causes! *(We also verify every claim using an 11-field Evidence Provenance Audit: Model, Checkpoint, Partition, Ref Words, Errors, Normalizer, Audio Proc, Decoder, Artifact, Eval Code, Reproducibility.)*"""),

    code(r"""# Practical Lab 03: Inspecting Explicitly Selected Verified Predictions & Audio Playback
target_ids = [
    ("kac_001318", "Clean match (note raw diacritic difference)"),
    ("waaz_46c62a52-fe65-4484-9a51-9786cec4d104", "Similar-sounding / LM confusion?"),
    ("xkaab_002687", "Orthographic variant / unintelligible tag artifact"),
    ("xkaab_000329", "Missing repetitions & English loanword ('tension')"),
    ("waaz_759ca717-a9a4-4dfc-b515-6cd9221b82eb", "Inserted words (>100% WER)"),
    ("waaz_8db2da24-ab6b-4d82-9e0e-ebb43dba8a87", "Spontaneous speech failure"),
]

pred_file = REPO_ROOT / "kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl"
lookup = {}
if pred_file.exists():
    with pred_file.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            lookup[d.get("sample_id")] = d

for sid, note in target_ids:
    if sid not in lookup:
        print(f"[MISSING] {sid}")
        continue
    d = lookup[sid]
    m = calculate_wer_and_cer(d["ref_text"], d["kenlm_text"], normalize=True)
    print(f"=== {sid} | {d['source']} | {note} ===")
    print(f"  Model/Artifact: {d['model']} (dev_c_clean_e2201_temp108_predictions.jsonl)")
    print(f"  REF (raw)     : {d['ref_text']}")
    print(f"  HYP (KenLM)   : {d['kenlm_text']}")
    print(f"  Norm WER      : {m['wer']*100:.1f}% | Norm CER: {m['cer']*100:.1f}%\n")

# Audio playback for classroom listening on our verified teaching manifest samples
print("--- Verified Classroom Audio Clips (from kashmiri_teaching_samples.jsonl) ---")
for sid in ["EDU-001", "EDU-004"]:
    a, sr, meta = load_teaching_audio(sid)
    if a is not None:
        print(f"{sid}: {meta['transcript']}")
        display(Audio(a, rate=sr))"""),

    # -----------------------------------------------------------------------
    # PART 11, 12, 13, 14, 15 — ROADMAP, REPO, RESEARCH ACTIVITY & SUMMARY
    # -----------------------------------------------------------------------
    md(r"""---

## Part 11 — How the Entire Course Helps Solve These Problems

| Research Question Arising From Kashmiri ASR | Module Where We Investigate It |
| :--- | :--- |
| How is speech physically produced and perceived? | **Module 02** — Science of Human Speech |
| How do computers represent, filter, and resample speech? | **Module 03** — Digital Speech and Signal Processing |
| How do we represent Kashmiri script and normalize text? | **Module 04** — Linguistics & Language Representation |
| How do we collect, audit, and split datasets without leakage? | **Module 05** — Speech Datasets & Data Engineering |
| Why did classical ASR struggle and how did E2E emerge? | **Module 06** — Evolution of Speech Recognition |
| How do neural encoders and XLS-R represent speech? | **Module 07** — Neural Networks & Foundation Models |
| How do we train CTC acoustic models and scale data? | **Module 08** — Sequence Alignment & ASR Training |
| How do we decode and integrate Kashmiri language models? | **Module 09** — Decoding & Language Modelling |
| How do we benchmark, test significance, and audit results? | **Module 10** — Evaluating Speech Recognition Scientifically |
| How can we solve remaining open weaknesses? | **Module 11** — Collaborative Original Research |
| How do we publish reproducible scientific findings? | **Module 12** — Scientific Paper Writing |

---

## Part 12 — Our Research Repository (Evidence Traceability)

```
Kashmiri ASR Research
├── src/              → Modular production pipeline (audio, normalizer, model, decoder, metrics)
├── configs/          → Experiment & vocabulary configurations
├── stages/           → Historical stage records (Stages 01–27)
├── kashmiri_dataset/ → Audio, manifests, benchmarks, and saved predictions
├── docs/research/    → Reconciled audits (STAGE_REGISTRY, FINAL_MODEL_COMPARISON, METRIC_RECONCILIATION)
└── teaching/         → Course notebooks, verified teaching manifests & manuscript/
```

---

## Part 13 & 14 — Collaborative Research Activity & Manuscript Workflow

### Three Focused Investigations (Module 01)
- **Investigation A (Literature)**: Read **one** assigned foundational speech paper using our 8-field Guided Reading Template (*Problem, Motivation, Limitations, Approach, Dataset, Evaluation, Findings, Open Questions*).
- **Investigation B (Error Observation)**: Inspect 5–8 classroom/development predictions (never the sealed test set), log error patterns, and separate `[OBSERVED]` patterns from `[HYPOTHESIS]` causes.
- **Investigation C (Provisional Research Questions)**: Contribute to our shared registry (`RQ-01` Acoustic challenges, `RQ-02` Dataset quality, `RQ-03` Multilingual transfer, `RQ-04` Linguistic decoding, `RQ-05` Reliable evaluation, `RQ-06` Spontaneous & code-switched speech).

### Manuscript Section 1 (Provisional Draft Only — No Premature Novelty Claims!)
Draft `1.1–1.6` in `teaching/manuscript/PAPER_OUTLINE.md`, leaving `1.7 Scientific Contributions` `[To Be Finalized Later]`.

---

## Part 15 — Summary & Transition to Module 02

We now know what makes Kashmiri ASR a genuine scientific problem, what evidence exists, and why every result requires strict provenance. **Before understanding how a neural network recognises speech, we must understand what speech physically is.** That launches **Module 02: Science of Human Speech**.

---

## Exercises & Quiz
1. Explain why `141.61` raw hours (`STAGE-01`) does not equal `141.61` hours of clean supervised training data.
2. Why is *"shared dataset source"* not automatically *"confirmed evaluation leakage"*?
3. What 11 pieces of provenance information are needed to verify a claim like *"`E22-01` achieved `24.12%` WER"*?
4. **Quiz**: Why should `Whisper (84.12%)`, `IndicConformer (22.06% WS-9)`, and `E22-01 (28.99% sealed test)` never be merged into one unannotated bar chart?
   - A) Different partitions, decoder heads, normalization policies, and data conditions make direct ranking invalid.
   - B) Because WER percentages cannot be plotted on bar charts.

<details>
<summary><b>Click to reveal Solutions & Quiz Key</b></summary>

1. Raw audio must pass language verification, audio quality/sample-rate checks, transcript verification, duplicate removal, and speaker-disjoint partitioning before becoming eligible training data.
2. Shared source names only show datasets come from the same collection family; actual leakage requires verifying whether identical utterances or speakers cross train/eval boundaries.
3. Model, checkpoint hash/ID, manifest, ref word count, edit counts, normalizer, audio preprocessing, decoder config, prediction artifact, eval code, and reproducibility status.
4. **Quiz**: **A**.

</details>

---

## References
- `stages/stage_01/README.md`, `docs/research/STAGE_REGISTRY.md`, `docs/research/FINAL_MODEL_COMPARISON.md`, `docs/research/METRIC_RECONCILIATION.md`, `kashmiri_dataset/experiments/external_asr_benchmark/external_asr_benchmark_final_report.md`
- Baevski et al. (2020) *wav2vec 2.0*; Babu et al. (2021) *XLS-R*; Radford et al. (2023) *Whisper*."""),

    # INSTRUCTOR APPENDIX
    md(r"""---

<details>
<summary><b>Appendix: Instructor Delivery Guide (75-Minute Lecture + 90-Minute Lab)</b></summary>

- **00:00 – 00:25 (Opening Experiment & Low-Resource Reality)**: Play `EDU-001` before showing transcripts; contrast human guesses with historical/external outcomes; walk through the 8-dimension low-resource diagram and raw-to-eligible funnel.
- **00:25 – 00:50 (Question-Driven Journey & Evidence Audit)**: Walk through Figure 3 & Figure 4; show the 3 strictly separated benchmark panels (Figure 5) and the `B-02C` `51.80%` numerical discrepancy check.
- **00:50 – 01:15 (Real Transcriptions, Roadmap & Repository)**: Run the 6-sample prediction inspection cell; connect open problems to Modules 02–12; launch **Investigations A, B, C**.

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
