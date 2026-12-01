#!/usr/bin/env python3
"""
Builder Script for Module 01, Lecture 03:
"Low-Resource Speech Recognition and Our Kashmiri Research Journey"
AND Module 01 README update.

Generates all 11 standard documents in:
teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/
and updates:
teaching/modules/module_01_introduction/README.md
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MOD_DIR = BASE_DIR / "teaching/modules/module_01_introduction"
LECTURE_DIR = MOD_DIR / "lecture_03_low_resource_and_kashmiri_journey"

# ---------------------------------------------------------------------------
# Module 01 README.md
# ---------------------------------------------------------------------------
MODULE_README_CONTENT = r"""# Module 01: Understanding Speech and Our Research Problem

**Central Question**: *How do humans communicate through speech, why is speech recognition difficult for machines, and how can we scientifically approach this problem for Kashmiri?*  
**Paper Contribution**: **Section 1 — Introduction & Problem Statement** (Provisional) in [`teaching/manuscript/PAPER_OUTLINE.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/PAPER_OUTLINE.md)

---

## Teaching Progression & Prerequisite Boundary

```
Human Communication ──► Understanding Speech ──► Complexity of Speech ──► Speech as a Computational Problem
        │
        ▼
Automatic Speech Recognition ──► Low-Resource Challenges ──► Our Kashmiri ASR Research ──► Unsolved Problems
```

**Prerequisite Boundary**: Students are expected to know elementary mathematics, basic probability, and introductory Python. Wave equations, Fourier/STFT math, neural networks, HMMs/CTC, beam search, and statistical significance testing are **explicitly deferred** to Modules 02–10.

---

## Recommended Teaching Schedule

| Session | Theory & Intuition | Demonstration | Research Discussion | Total |
| :--- | :---: | :---: | :---: | :---: |
| **L01 — Understanding Human Speech** | 40 min | 20 min | 15 min | **75 min** |
| **L02 — ASR Challenges & Formulation** | 40 min | 20 min | 15 min | **75 min** |
| **L03 — Kashmiri Research Journey** | 25 min | 25 min | 25 min | **75 min** |
| **Collaborative Research Lab** | 15 min | 45 min | 30 min | **90 min** |
| **Module 01 Total** | **120 min** | **110 min** | **85 min** | **5h 15m** |

---

## Lectures in Module 01

| Lecture | Title | Central Question |
| :---: | :--- | :--- |
| **L01** | [Understanding Human Speech, Language and Communication](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/README.md) | *What happens when one human speaks and another human understands?* |
| **L02** | [Automatic Speech Recognition: Challenges and Mathematical Formulation](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/README.md) | *Given an uncertain acoustic signal, how can a machine determine what was spoken?* |
| **L03** | [Low-Resource Speech Recognition and Our Kashmiri Research Journey](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/README.md) | *Why did existing speech recognition technologies struggle with Kashmiri, and how are we approaching this research problem?* |

---

## End-of-Module Collaborative Research Activity (Research Activity 01)

Students complete **Research Activity 01** (detailed in Lecture 03's [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/research_connections.md)):
- Learn to read a speech research paper using the **Guided Paper-Reading Template**.
- Inspect verified baseline evidence and categorize successful vs. failed Kashmiri transcriptions as `[HYPOTHESIS]` entries.
- Establish four provisional overarching research questions (`RQ-01` through `RQ-04`).
- Draft a **provisional Section 1 (Introduction)** in `teaching/manuscript/` without premature novelty claims.
"""

# ---------------------------------------------------------------------------
# 1. Lecture 03 README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey

**Module**: 01 — Understanding Speech and Our Research Problem  
**Central Question**: *Why did existing speech recognition technologies struggle with Kashmiri, and how are we approaching this research problem?*  
**Prerequisite Boundary**: Introductory probability, basic Python, and WER/CER definitions from Lecture 02. Deep signal processing, neural architectures, CTC, and decoding math are introduced only as a **course roadmap** to Modules 02–12.

---

## Lecture Overview

This is the flagship introductory research lecture of the course. We examine what makes a language **low-resource** computationally, why we initiated a dedicated Kashmiri ASR research project (beyond merely wrapping an off-the-shelf API), and how our investigation unfolded around concrete scientific questions rather than chronological stage labels.

We carefully audit project-reported metrics—separating development, sealed test, domain-specific WAAZ, and external benchmark conditions—inspect real successful and failed Kashmiri transcriptions, map every open question to **Modules 02–12**, and introduce our research repository (`src/`, `configs/`, `stages/`, `kashmiri_dataset/`, `docs/research/`, `teaching/`).

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/lecture_notes.md) | Complete chapter covering Parts 1–7, verified metric caveats, real transcription examples, and the Module 02–12 roadmap. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/instructor_script.md) | 75-minute lecture + 90-minute collaborative research lab delivery plan. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/mathematical_foundations.md) | Elementary quantitative accounting: corpus hours vs. eligible splits, error-rate comparability rules, and epistemic distinction between observation and causation. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/code_walkthrough.md) | Purposeful repository orientation and tracing claims back to manifests, checkpoints, and logs. |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/practical_lab.md) | **Practical Lab 03**: Running controlled inference on a small classroom subset (never the sealed test set) and logging observations. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/exercises.md) | Exercises on low-resource bottlenecks, benchmark comparability, error categorization, and paper reading. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/solutions.md) | Worked solutions and scientific reasoning notes. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/quiz.md) | 5 concept-check MCQs on low-resource ASR, metric comparability, and epistemic discipline. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/research_connections.md) | **Research Activity 01**: Guided Paper-Reading Template, `RQ-01`–`RQ-04`, and provisional Manuscript Section 1 outline. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/references.md) | Verified repository reports and foundational low-resource ASR literature. |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey

**Central Question**: *Why did existing speech recognition technologies struggle with Kashmiri, and how are we approaching this research problem?*

---

## Part 1 — What Makes a Language Low-Resource?

A common misconception is that a "low-resource" language simply has few human speakers. In reality, Kashmiri (*Koshur*) is spoken by millions of people, yet remains **low-resource** for speech technology. Low-resource status is determined by the availability and suitability of **computational and linguistic resources** `[THEORY]`:

| Resource | Why It Matters for ASR | Kashmiri Reality `[OBSERVED]` |
| :--- | :--- | :--- |
| **Transcribed speech** | Supervised acoustic model training | Historically fragmented across small recordings without unified manifests |
| **Unlabelled speech** | Self-supervised representation learning | Under-represented in large global pretraining corpora |
| **Text corpora** | Language modelling ($P(W)$) | Limited clean digital Kashmiri text compared to Urdu/Hindi/English |
| **Pronunciation dictionaries** | Phonetic and classical hybrid modelling | No standardized machine-readable Kashmiri phonetic lexicon |
| **Linguistic documentation** | Language-specific acoustic & error analysis | Phonological descriptions exist, but rarely integrated with ASR pipelines |
| **Writing conventions** | Consistent transcription targets | Perso-Arabic script variation, homoglyphs, and optional diacritic omission |
| **Evaluation benchmarks** | Reliable scientific comparison | Lack of standardized, speaker-disjoint, multi-domain test suites |
| **Computational resources** | Training, ablations, and reproducibility | Requires disciplined experiment design on available GPU hardware |

---

## Part 2 — Why We Started Kashmiri ASR

Building speech technology for an under-served language can take three very different forms:
1. **Building an application** by wrapping an existing commercial or open-source model API.
2. **Adapting an existing model** lightly to a new language without auditing data quality, evaluation leakage, or domain generalization.
3. **Developing a reliable low-resource ASR research system**—investigating speech physics, dataset hygiene, linguistic normalization, acoustic adaptation, decoding, and rigorous reproducibility.

**Our project belongs to the third category `[DECISION]`**. At the same time, scientific honesty requires transparency: we build atop existing open architectures and tools (such as multilingual `wav2vec2-xls-r-300m` and `KenLM`), rather than inventing every neural building block from scratch. Our contribution lies in understanding *how and why* speech pipelines succeed or fail on Kashmiri, auditing every stage rigorously, and establishing reproducible baselines.

---

## Part 3 — How We Approached the Research Problem

Rather than memorizing chronological stage labels, we organize our Kashmiri ASR journey around **eight driving research questions** `[OBSERVED]`:

| Research Question | Our Investigation | Supporting Stage Reference |
| :--- | :--- | :--- |
| **1. Is there sufficient Kashmiri speech data?** | Multi-source corpus collection and consolidation (`141.61` raw hours / `75,679` samples harvested initially; later audited for eligibility) | `STAGE-01` |
| **2. Can existing ASR models recognise Kashmiri?** | External baseline evaluation (Whisper, IndicConformer, community XLS-R models) | `STAGE-06`, `WS-9` |
| **3. Can knowledge transfer from neighbouring languages?** | Zero-shot and cross-lingual experiments with Hindi/Urdu/multilingual models | `STAGE-06` |
| **4. Can pretrained speech models be adapted?** | Fine-tuning multilingual `XLS-R 300M` with a Kashmiri character vocabulary | `STAGE-07`–`09` (`B-01`) |
| **5. Can we improve acoustic recognition?** | Data scaling (`B-02A/B/C`, `E22-01`), robustness augmentation, and training ablations | `STAGE-09`, `11`–`15`, `22` |
| **6. Can linguistic knowledge improve predictions?** | Integrating Kashmiri $n$-gram language models (`KenLM`) and decoding calibration | `STAGE-07`, `22B`, `23` |
| **7. Are our evaluation results reliable?** | Forensic audits uncovering speaker leakage, the 22.05 kHz resampling defect, and heuristic frame-slicing errors | `STAGE-04`, `20R/20S`, `22C`, `27` |
| **8. What problems remain?** | Spontaneous discourse (`WAAZ`), dialect variation, and Kashmiri–Urdu–English code-switching | Open Research (Module 11) |

---

## Part 4 — Our Research Evidence (And Why Comparability Matters)

When reading reported ASR numbers, **never merge numbers from different partitions, models, or decoder settings into a single misleading leaderboard**. Below are key project-reported numbers from our repository, separated strictly by **evaluation partition and conditions** `[OBSERVED]`:

### 4.1 External Baseline Results (Historical `STAGE-06` vs. Controlled `WS-9` Audit)
- Early `STAGE-06` summary (`docs/research/STAGE_REGISTRY.md`, `EXPERIMENT_RESULTS.md`, evaluated on early `val.jsonl`):
  - **Whisper Large-v3**: **84.12% WER** (with severe repetition/hallucination loops).
  - **IndicConformer 600M**: **62.14% WER**.
  - **Community XLS-R models** (`Muzaffar786`, `Khushi v6`): **49.80%–52.40% WER** reported in early summaries.
- **Important Verification Caveat `[OBSERVED]`**: When the later controlled external benchmark (`WS-9`, `external_asr_benchmark_final_report.md`) re-tested public checkpoints under standardized normalization on `val_eligible_6728.jsonl` (`6,728` utterances) and a 150-utterance pilot, **`IndicConformer-600M` achieved 27.54% CTC WER (22.06% RNN-T WER)** (aided heavily by in-domain `IndicVoices` overlap at `15.05%`, while scoring `66.58%–68.14%` on literary `openslr_slr122`), **`Khushi v6` scored 80.33% pilot WER**, and **`Muzaffar786/wav2vec2-kashmiri-jhon-data-one` emitted 100.0% empty predictions** due to `[PAD]` head collapse. *This proves why checking exact manifests, checkpoint commits, and decoder heads is mandatory before citing any baseline!*

### 4.2 Internal Certified System Results (`FINAL_MODEL_COMPARISON.md` & `METRIC_RECONCILIATION.md`)
All evaluated with 16 kHz Kaiser resampling and exact frame slicing (`S22C`), clearly separated by domain/partition:

| Partition & Domain | Utterances / Ref Words | Model | Decoding Config | Reported WER |
| :--- | :---: | :--- | :--- | :---: |
| **`dev_assessment.jsonl`** (Clean diagnostic dev) | 1,001 / 16,845 | **`E22-01`** | Calibrated KenLM ($\alpha=0.50, \beta=1.50, T=1.08$, beam=100) | **24.12%** |
| **`stage22b_final_test`** (Sealed independent test) | 5,923 / 120,816 | **`E22-01`** | KenLM ($\alpha=0.30, \beta=-1.00, T=1.00$, beam=64) | **28.99%** |
| **`dev_b_waaz_val.jsonl`** (Spontaneous WAAZ) | 127 / 1,262 | **`B-02C`** | KenLM ($\alpha=0.30, \beta=-1.00, T=1.00$, beam=64) | **51.80%** |
| **`dev_b_waaz_val.jsonl`** (Spontaneous WAAZ) | 127 / 1,262 | **`E22-01`** | KenLM ($\alpha=0.30, \beta=-1.00, T=1.00$, beam=64) | **46.12%** |

### 4.3 Observation vs. Error Pattern vs. Causal Proof `[THEORY]`
A disciplined researcher separates three distinct levels of evidence:
1. **Observing poor recognition performance**: e.g., *"Model X scored 84.12% WER."*
2. **Observing particular error patterns**: e.g., *"Predicted transcripts show repeated phrases or missing vowel diacritics."*
3. **Establishing scientific causes**: e.g., *"Proving through controlled phoneme/ablation evidence that specific phonetic features or training mismatches caused those errors."* Poor performance from an Urdu model alone does **not** prove central vowels were the primary cause until verified systematically.

---

## Part 5 — Successful and Unsuccessful Transcriptions

Inspecting actual predictions (`dev_c_clean_e2201_temp108_predictions.jsonl`, `E22-01`) reveals both genuine progress and remaining challenges `[OBSERVED]`:

| Example Type | Real Repository Example (`REF` vs. `HYP`) | What Students Investigate (`[HYPOTHESIS]`) |
| :--- | :--- | :--- |
| **1. Clean transcription** | `kac_001318`: REF `مطلب اگر أسِہ چھ` $\to$ HYP `مطلب اگر أسہ چھ` (`0.0%` norm WER) | Words recovered cleanly; note subtle raw diacritic difference handled by normalization. |
| **2. Similar-sounding confusion** | `waaz_46c62a52`: REF `سوچَکھ` $\to$ HYP `سونٛچن` | Acoustic similarity vs. language-model preference? |
| **3. Incorrect character / variant** | `xkaab_002687`: REF `وۄنۍ` $\to$ HYP `وۅنۍ` | Orthographic variant (`ۄ` vs `ۅ`)—linguistic/Unicode policy or acoustic error? |
| **4. Missing words** | `xkaab_000329`: REF `سنٛگتر سنٛگتر سنٛگتر` $\to$ HYP `ژندر` (drops repetitions) | Fast repetition, background noise, or beam truncation? |
| **5. Inserted words** | `waaz_759ca717`: REF `تس اوس راوُن خوش کران` $\to$ HYP `بنٛد تۄہہ سہ آس لون خۄش کران` (`120%` WER) | Why did the decoder emit extra words (`بنٛد تۄہہ`)? |
| **6. Spontaneous failure** | `waaz_8db2da24`: Completely divergent hypothesis (`100%` WER) | Speaking rate, room acoustics, out-of-domain vocabulary? |
| **7. Code-switching / loanwords** | `xkaab_000329` (`ٹیٚنٛشیٚن` "tension") / `xkaab_002687` (`intliie` artifact) | How do English/Urdu words inside Kashmiri speech affect a Kashmiri character model? |

---

## Part 6 — The Entire Course as Our Research Roadmap

Every question arising from Module 01 maps directly to a dedicated module ahead:

| Question Arising From Our Research | Where We Investigate It |
| :--- | :--- |
| How is speech physically produced? | **Module 02** — Science of Human Speech |
| How do computers represent and preprocess speech? | **Module 03** — Digital Speech and Signal Processing |
| How do we represent Kashmiri language and orthography? | **Module 04** — Linguistics and Computational Language Representation |
| How do we build reliable, leak-free datasets? | **Module 05** — Speech Datasets and Low-Resource Data Engineering |
| Why did earlier recognition methods struggle? | **Module 06** — The Evolution of Speech Recognition |
| How do foundation models understand speech representations? | **Module 07** — Neural Networks and Speech Foundation Models |
| How do we train an ASR model? | **Module 08** — Sequence Alignment, Acoustic Modelling and Training |
| How do we generate coherent transcriptions? | **Module 09** — Decoding and Language Modelling |
| How do we establish scientific reliability? | **Module 10** — Evaluating Speech Recognition Scientifically |
| How can we improve existing research? | **Module 11** — Collaborative Research: Solving What Remains Unsolved |
| How do we communicate our findings? | **Module 12** — Scientific Paper Writing & Reproducible Publication |

---

## Part 7 — Introduction to Our Research Repository

Our repository separates code, configurations, historical stages, data, research audits, and teaching materials cleanly:

```
Kashmiri ASR Research
├── src/              → What we implemented (modular inference, audio, normalization, metrics)
├── configs/          → How experiments and vocabularies were configured
├── stages/           → How the research evolved (Stages 01–27 summaries & manifests)
├── kashmiri_dataset/ → What data, manifests, and checkpoints we used
├── docs/research/    → What we investigated, reconciled, and verified
└── teaching/         → What we learn and contribute together (including manuscript/)
```

Key evidence anchors: [`docs/research/STAGE_REGISTRY.md`](file:///home/musa/Kashmiri%20Project/docs/research/STAGE_REGISTRY.md), [`docs/research/FINAL_MODEL_COMPARISON.md`](file:///home/musa/Kashmiri%20Project/docs/research/FINAL_MODEL_COMPARISON.md), [`docs/research/METRIC_RECONCILIATION.md`](file:///home/musa/Kashmiri%20Project/docs/research/METRIC_RECONCILIATION.md), and [`teaching/manuscript/RESEARCH_LOG.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/RESEARCH_LOG.md).

---

## Closing Question (Bridge to Module 02)

We now know *what* we are trying to solve and *why* it matters scientifically. **But before understanding how a neural network recognises speech, we must understand what speech physically is.**

This launches **Module 02: Science of Human Speech**.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 03 & Collaborative Research Lab

## Schedule Overview
- **Lecture 03**: 75 minutes (25 min Theory/Intuition, 25 min Demonstration, 25 min Research Discussion)
- **Collaborative Research Lab (Research Activity 01)**: 90 minutes (15 min Paper-Reading Guide, 45 min Lab/Inspection, 30 min Drafting Research Questions & Intro Outline)

---

## Lecture 03 Delivery Plan (75 Minutes)

### 00:00 - 00:25 | Parts 1–3: Low-Resource Reality & Question-Driven Journey
- Ask: *"Kashmiri has millions of speakers—so why is it 'low-resource'?"* Build the 8-row resource table on the board.
- Contrast **building an app** vs. **adapting a model** vs. **building a reliable research system**.
- Walk through the **8 research questions** (not stage numbers!) that drove the Kashmiri project.

### 00:25 - 00:50 | Parts 4–5: Evidence Audit & Real Transcriptions (Live Demo)
- Show the verified numbers carefully separated by partition (`dev_assessment` `24.12%`, sealed `stage22b_final_test` `28.99%`, `dev_b_waaz_val` `51.80%` `B-02C` / `46.12%` `E22-01`).
- Highlight the **WS-9 vs. Stage 06 discrepancy** (`IndicConformer` `62.14%` vs. `27.54%/22.06%`, `Muzaffar786` `49.80%` vs. `100% empty`) to teach healthy scientific skepticism!
- Display 4–5 real `REF` vs. `HYP` Kashmiri transcriptions and ask students to label each error pattern as a `[HYPOTHESIS]`.

### 00:50 - 01:15 | Parts 6–7: Course Roadmap & Repository Orientation
- Map every open question directly to **Modules 02–12**.
- Briefly show the 6 top-level directories (`src/`, `configs/`, `stages/`, `kashmiri_dataset/`, `docs/research/`, `teaching/`).
- Close with the bridge to **Module 02 (Science of Human Speech)**.
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Quantitative & Methodological Foundations: Lecture 03

**Scope Note**: Focuses on elementary dataset accounting, corpus-level WER aggregation, and scientific comparability rules—no advanced statistical tests yet (deferred to Module 10).

---

## 1. Corpus-Level WER vs. Utterance-Average WER `[THEORY]`

When evaluating a benchmark with $M$ utterances, where utterance $i$ has $N_i$ reference words and $E_i = S_i + D_i + I_i$ word errors, **corpus-level WER** weights each utterance by its word count:

$$\mathrm{WER}_{\text{corpus}} = \frac{\sum_{i=1}^M (S_i + D_i + I_i)}{\sum_{i=1}^M N_i} \times 100\%$$

By contrast, a naive unweighted average $\frac{1}{M} \sum_{i=1}^M \frac{E_i}{N_i}$ gives a 1-word utterance the same weight as a 30-word utterance.

---

## 2. Raw Ingestion Counts vs. Certified Partition Counts `[OBSERVED]`

In `STAGE-01`, raw ingestion harvested `141.61` hours (`75,679` samples). Subsequent auditing separated raw files from clean, eligible, quarantined, and held-out splits (for example, `dev_assessment.jsonl`: `1,001` utterances / `16,845` words; `stage22b_final_test`: `5,923` utterances / `120,816` words; `dev_b_waaz_val.jsonl`: `127` utterances / `1,262` words).

**Rule**: Always report exact utterance count $M$, reference word count $\sum N_i$, and manifest identity alongside any WER figure.

---

## 3. Epistemic Hierarchy: Observation vs. Pattern vs. Cause `[THEORY]`

1. **Observation**: $\mathrm{WER}(\text{Model A}, \mathcal{D}_1) = 84.12\%$.
2. **Error Pattern**: $60\%$ of errors in $\mathcal{D}_1$ occur on spontaneous/short segments or repeated tokens.
3. **Causal Claim**: Requires a controlled intervention $\mathcal{T}$ holding all else equal (dataset, normalization, decoder) to test whether factor $F$ *causes* the change $\Delta \mathrm{WER}$.
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Tracing Research Claims to Evidence

Keep this walkthrough short and purposeful: learn how to trace any claim in our research reports back to its manifest, checkpoint, and prediction artifact.

---

## 1. Repository Structure at a Glance

- [`src/`](file:///home/musa/Kashmiri%20Project/src/): Modular production code (`asr/`, `data_processing/`, `normalization/`, `decoding/`, `evaluation/`).
- [`configs/`](file:///home/musa/Kashmiri%20Project/configs/): Experiment and system configurations.
- [`stages/`](file:///home/musa/Kashmiri%20Project/stages/): Historical stage records (`stage_01/` through `stage_27/`).
- [`kashmiri_dataset/`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/): Processed audio, manifests, and experiment outputs.
- [`docs/research/`](file:///home/musa/Kashmiri%20Project/docs/research/): Reconciled evidence reports (`STAGE_REGISTRY.md`, `FINAL_MODEL_COMPARISON.md`, `METRIC_RECONCILIATION.md`).
- [`teaching/`](file:///home/musa/Kashmiri%20Project/teaching/): Course modules and collaborative [`manuscript/`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/README.md).

---

## 2. Tracing a Single Claim End-to-End

Suppose you read: *"`E22-01` achieved `24.12%` WER on `dev_assessment.jsonl`."*
To verify it in the repository:
1. Check [`docs/research/METRIC_RECONCILIATION.md`](file:///home/musa/Kashmiri%20Project/docs/research/METRIC_RECONCILIATION.md) for the exact row (`1,001` utterances, `16,845` reference words, $\alpha=0.50, \beta=1.50, T=1.08$, beam=100, exact CTC slicing `S22C`).
2. Inspect the inference entry point [`src/asr/transcribe.py`](file:///home/musa/Kashmiri%20Project/src/asr/transcribe.py) to see how `KashmiriASR.transcribe()` connects audio loading, model inference, slicing, KenLM decoding, and normalization.
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab 03: Investigating Our First Research Results

## Strict Experimental Hygiene Rule
**NEVER use the sealed final test set (`stage22b_final_test`) for repeated classroom demonstrations, debugging, or parameter tuning.** Use only a small, designated classroom subset (e.g., 5–10 samples from a development partition).

---

## Objectives
1. Inspect a few real predictions from [`dev_c_clean_e2201_temp108_predictions.jsonl`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl).
2. Run controlled inference (or load saved predictions) on 5 classroom utterances, compute WER/CER, and compare greedy vs. KenLM outputs.
3. Record structured observations and `[HYPOTHESIS]` notes in [`RESEARCH_LOG.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/RESEARCH_LOG.md).

---

## Classroom Inspection Script

```python
#!/usr/bin/env python3
# Practical Lab 03: Inspecting Classroom Subset Predictions & Error Patterns
import json
from pathlib import Path
import sys
sys.path.insert(0, ".")
from src.evaluation.metrics import calculate_wer_and_cer

pred_file = Path("kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl")

rows = []
with pred_file.open("r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("ref_text") and d["ref_text"] != "<unintelligible>":
            rows.append(d)
        if len(rows) >= 8:
            break

for r in rows:
    metrics = calculate_wer_and_cer(r["ref_text"], r["kenlm_text"], normalize=True)
    print(f"ID: {r['sample_id']} | Source: {r['source']} | Dur: {r['duration']}s")
    print(f"  REF   : {r['ref_text']}")
    print(f"  GREEDY: {r['greedy_text']}")
    print(f"  KENLM : {r['kenlm_text']}")
    print(f"  Norm WER: {metrics['wer']*100:.1f}% | Norm CER: {metrics['cer']*100:.1f}%\n")
```
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 03

## Problem 1: Low-Resource Status
Why is Kashmiri considered a low-resource language for speech recognition even though millions of people speak it? Identify four specific resource bottlenecks from Part 1.

## Problem 2: Benchmark Comparability
A student compares `Whisper Large-v3 (84.12% WER)` from early `STAGE-06`, `IndicConformer RNN-T (22.06% WER)` on `val_eligible_6728.jsonl`, and `E22-01 (28.99% WER)` on `stage22b_final_test` in a single bar chart and claims one model is universally better. Identify three scientific flaws in that comparison.

## Problem 3: Observation vs. Causal Proof
Suppose an Urdu-trained ASR model achieves `>80%` WER on Kashmiri speech. Why is it scientifically invalid to immediately claim *"central vowels caused the model to fail"* without further evidence? What evidence would be needed?

## Problem 4: Paper-Reading Practice
Pick one speech recognition paper (e.g., Baevski et al., 2020 `wav2vec 2.0` or Radford et al., 2023 `Whisper`) and complete the 8-field **Guided Paper-Reading Template** from `research_connections.md` without worrying about the deep math yet.
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions: Lecture 03

## Solution to Problem 1
Low-resource status reflects computational/linguistic infrastructure, not speaker population: (1) limited cleanly transcribed multi-domain speech, (2) absence of a standardized machine-readable pronunciation dictionary, (3) non-standardized Perso-Arabic orthography/diacritic omission, and (4) scarce clean Kashmiri text corpora and standardized disjoint benchmarks.

## Solution to Problem 2
1. **Different test partitions**: Early `val.jsonl`, `val_eligible_6728.jsonl` (`6,728` utterances), and sealed `stage22b_final_test` (`5,923` utterances) contain different utterances and domains.
2. **In-domain data overlap**: `IndicConformer` included `IndicVoices` in pretraining/fine-tuning, giving an in-domain advantage on `IndicVoices` subsets (`15.05%`) while scoring `66.58%` on literary `openslr_slr122`.
3. **Different architectures & normalization**: Comparing RNN-T, AED, and CTC+KenLM across inconsistent normalization settings violates controlled comparison.

## Solution to Problem 3
High overall WER only establishes **poor overall performance**, not the **specific cause**. Many factors could contribute (unseen vocabulary, script mismatch, acoustic domain shift, speaking rate, or missing phonemes). Establishing central vowels as a primary cause requires phoneme/character-level confusion analysis isolating central-vowel words vs. non-central-vowel words under controlled conditions.

## Solution to Problem 4
*(Evaluated via completion of all 8 template fields: Research Problem, Motivation, Existing Limitations, Proposed Approach, Dataset, Evaluation Methodology, Main Findings, Remaining Questions.)*
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Concept Check Quiz: Lecture 03

## Question 1: Low-Resource Definition
What primarily determines whether a language is "low-resource" for ASR?
- [ ] A) Whether the language has fewer than 10,000 speakers.
- [ ] B) The availability and suitability of transcribed/unlabelled speech, text corpora, lexicons, consistent orthography, benchmarks, and compute.
- [ ] C) Whether the language uses a right-to-left script.
- [ ] D) Whether the language has vowels.

## Question 2: Comparing Reported WERs
Why should `E22-01` (`24.12%` on `dev_assessment`), `E22-01` (`28.99%` on `stage22b_final_test`), and `B-02C` (`51.80%` on `dev_b_waaz_val`) never be merged as if measured on identical conditions?
- [ ] A) They use different evaluation partitions, domains (clean vs. sealed vs. spontaneous WAAZ), and in `24.12%` a different calibrated decoder setting.
- [ ] B) Because WER cannot be computed on development sets.
- [ ] C) Because `28.99%` is a CER score, not WER.
- [ ] D) Because `E22-01` is a text-to-speech model.

## Question 3: Epistemic Rigor
Which statement properly distinguishes observation from causal proof?
- [ ] A) "The model scored 84% WER, therefore central vowels caused every error."
- [ ] B) "The model scored 84% WER and exhibited repetitive outputs; isolating the cause requires controlled error analysis."
- [ ] C) "Any model scoring over 50% WER must have a broken audio loader."
- [ ] D) "Because Stage 01 had 141.61 raw hours, all 141.61 hours are clean training data."

## Question 4: Evaluation Hygiene
Why must we **never** use the sealed final test set (`stage22b_final_test`) for repeated classroom demos and hyperparameter tuning?
- [ ] A) It would corrupt the `.wav` files on disk.
- [ ] B) Repeatedly inspecting or tuning on the sealed test set leaks test information and invalidates unbiased generalization measurement.
- [ ] C) Python cannot read files with 5,923 utterances.
- [ ] D) Test sets have no reference transcripts.

## Question 5: Project Positioning
How is the EduCasheer Kashmiri ASR project best categorized?
- [ ] A) Wrapping an existing commercial speech API.
- [ ] B) Blindly fine-tuning a model without auditing data or benchmarks.
- [ ] C) Developing a reliable, scientifically audited low-resource ASR research system atop transparent existing architectures.
- [ ] D) Building only a pronunciation dictionary without audio.

## Answer Key
1. **B** | 2. **A** | 3. **B** | 4. **B** | 5. **C**
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Activity 01 — Understanding and Formulating Our Research Problem

## 1. Student Deliverables (Module 01 Research Activity)

| Task | Student Deliverable |
| :--- | :--- |
| Understand low-resource ASR | Short scientific explanation of Kashmiri's resource bottlenecks |
| Read foundational papers | Completed Guided Paper-Reading Notes (2–3 papers) |
| Investigate Kashmiri challenges | Initial listening/corpus observations with cited linguistic background |
| Inspect existing ASR results | Verified baseline summary separating partitions and conditions |
| Compare successful & failed transcriptions | Preliminary error table marking hypotheses as `[HYPOTHESIS]` |
| Identify unresolved problems | Refinement notes on `RQ-01` through `RQ-04` |
| Communicate research motivation | Provisional **Section 1 (Introduction)** draft in `teaching/manuscript/` |

---

## 2. Guided Paper-Reading Template (For Your First Speech Papers)

Do not worry if you do not yet understand every equation in your first papers—you will revisit them in Modules 06–10. Fill out these 8 fields:
1. **Research Problem**: What exact task/gap are the authors addressing?
2. **Motivation**: Why does existing work fall short?
3. **Existing Limitations**: What assumptions or bottlenecks do prior methods have?
4. **Proposed Approach**: High-level idea of the authors' solution.
5. **Dataset**: What speech/text data and languages were used?
6. **Evaluation Methodology**: What metrics, splits, and baselines were compared?
7. **Main Findings**: Key quantitative and qualitative results.
8. **Remaining Questions**: What limitations or open problems remain?

---

## 3. Provisional Overarching Research Questions

- **RQ-01**: What linguistic, acoustic, and data-related challenges affect Kashmiri speech recognition?
- **RQ-02**: How effectively can multilingual pretrained speech models be adapted to Kashmiri?
- **RQ-03**: How do data engineering, acoustic modelling, and linguistic decoding influence Kashmiri ASR performance?
- **RQ-04**: How can we reliably evaluate Kashmiri ASR and improve recognition across diverse speech domains?

---

## 4. Provisional Manuscript Section 1 Outline (No Premature Novelty Claims!)

Draft **Section 1** in `teaching/manuscript/` following these subsections:
- `1.1` Speech Recognition and Language Accessibility
- `1.2` The Low-Resource ASR Problem
- `1.3` Kashmiri Language and Speech Technology
- `1.4` Motivation for Our Research
- `1.5` Research Questions (`RQ-01` to `RQ-04`)
- `1.6` Proposed Scope of Investigation
- `1.7` Scientific Contributions `[To Be Finalized Later]`

> **Guardrail**: Do **not** claim to be the first system, largest dataset, state-of-the-art, or a novel methodology until literature review and controlled experiments verify those claims.
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# References & Verified Evidence Sources: Lecture 03

1. **Verified Repository Reports**:
   - [`stages/stage_01/README.md`](file:///home/musa/Kashmiri%20Project/stages/stage_01/README.md) — Stage 01 raw ingestion (`141.61` hours, `75,679` samples).
   - [`docs/research/STAGE_REGISTRY.md`](file:///home/musa/Kashmiri%20Project/docs/research/STAGE_REGISTRY.md) — Chronological stage registry (`STAGE-01` through `STAGE-27`).
   - [`docs/research/FINAL_MODEL_COMPARISON.md`](file:///home/musa/Kashmiri%20Project/docs/research/FINAL_MODEL_COMPARISON.md) — Certified comparison (`E22-01`, `B-02C`, `E-03`) across `dev_assessment`, `dev_b_waaz_val`, and `stage22b_final_test`.
   - [`docs/research/METRIC_RECONCILIATION.md`](file:///home/musa/Kashmiri%20Project/docs/research/METRIC_RECONCILIATION.md) — Exact manifest, normalization, and decoder provenance.
   - [`kashmiri_dataset/experiments/external_asr_benchmark/external_asr_benchmark_final_report.md`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/experiments/external_asr_benchmark/external_asr_benchmark_final_report.md) — Controlled `WS-9` external model benchmark (`N=6,728`).
2. **Foundational Low-Resource & Multilingual SSL Reading**:
   - **Baevski, A., et al.** (2020). *wav2vec 2.0: A framework for self-supervised learning of speech representations*. NeurIPS.
   - **Babu, A., et al.** (2021). *XLS-R: Self-supervised cross-lingual speech representation learning at scale*. arXiv:2111.09296.
   - **Radford, A., et al.** (2023). *Robust speech recognition via large-scale weak supervision* (Whisper). ICML.
"""

FILES = {
    "README.md": README_CONTENT,
    "lecture_notes.md": LECTURE_NOTES_CONTENT,
    "instructor_script.md": INSTRUCTOR_SCRIPT_CONTENT,
    "mathematical_foundations.md": MATH_FOUNDATIONS_CONTENT,
    "code_walkthrough.md": CODE_WALKTHROUGH_CONTENT,
    "practical_lab.md": PRACTICAL_LAB_CONTENT,
    "exercises.md": EXERCISES_CONTENT,
    "solutions.md": SOLUTIONS_CONTENT,
    "quiz.md": QUIZ_CONTENT,
    "research_connections.md": RESEARCH_CONNECTIONS_CONTENT,
    "references.md": REFERENCES_CONTENT,
}


def main():
    print(f"Updating Module 01 README: {MOD_DIR / 'README.md'}")
    (MOD_DIR / "README.md").write_text(MODULE_README_CONTENT.strip() + "\n", encoding="utf-8")

    print(f"Building Module 01, Lecture 03 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        text = content.strip() + "\n"
        file_path.write_text(text, encoding="utf-8")
        lines = len(text.splitlines())
        total_lines += lines
        print(f"  [+] Wrote {filename:28s} ({lines:4d} lines)")
    print(f"\nCompleted Lecture 03! Total lines: {total_lines}")


if __name__ == "__main__":
    main()
