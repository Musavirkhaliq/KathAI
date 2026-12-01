# Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey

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
