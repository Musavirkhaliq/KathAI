# Collaborative Research Manuscript Workspace

## Overview

This workspace houses the **live collaborative research paper** developed progressively across all 12 modules of **Speech Science and Automatic Speech Recognition: From First Principles to Research**.

Rather than treating research communication as an afterthought at the end of the semester, every module in this course directly produces verified evidence, figures, error analyses, reproductions, or original experiments that populate a corresponding section of the manuscript.

---

## Epistemic Standards & Scientific Integrity

Every claim, number, and figure entered into this manuscript must be explicitly tagged by its epistemic status:

1. **Established Scientific Theory**: Universal physical, mathematical, or linguistic principles (e.g., Nyquist-Shannon sampling, Gunnar Fant's Source-Filter theory, CTC forward-backward marginalization).
2. **Mathematical Deduction**: Provable consequences of definitions or models (e.g., clock-mismatch formant scaling $F_{\text{perceived}} = F_{\text{true}} \cdot \frac{f_2}{f_1}$, brevity bias from $\log P_{\text{LM}} \le 0$).
3. **Observed Project Evidence**: Verifiable empirical outputs from the EduCasheer Kashmiri ASR repository (checkpoints, manifests, evaluation logs, statistical tests). Never extrapolated or fabricated.
4. **Engineering Decision**: Deliberate architectural or operational choices (e.g., character-level $|V|=47$ vs. BPE, `beta=8.5555` Kaiser resampling, blank-bias initialization) and their rationale.
5. **Research Hypothesis / Proposed Experiment**: Unproven claims, open problems, and controlled student investigations to be tested via reproducible ablations.

---

## Module-to-Manuscript Mapping

| Module | Course Focus | Manuscript Section | Concrete Deliverable |
| :---: | :--- | :--- | :--- |
| **01** | Introduction to Speech & Research | **Sec. 1: Introduction & Problem Statement** | Motivation, low-resource Kashmiri framing, Stage 01 baseline failure summary |
| **02** | Speech Science & Acoustics | **Sec. 3.1: Kashmiri Acoustic Background** | Formant/vowel visualizations ($F_1, F_2$, /əː, ɨ/, palatalization) from real recordings |
| **03** | Digital Speech & Signal Processing | **Sec. 5.1: Audio Preprocessing & Reliability** | 16 kHz Kaiser resampling spec + reproducible 22.05 kHz defect figure |
| **04** | Language & Linguistic Representation | **Sec. 3.2 & 5.2: Script & Normalization** | Orthography analysis, `Normalizer v3`, character (`|V|=47`) vs. BPE audit |
| **05** | Speech Data Engineering | **Sec. 4: Datasets & Benchmark Design** | Multi-source corpus table, speaker-disjoint split & leakage verification |
| **06** | Evolution of Speech Recognition | **Sec. 2: Related Work & Baseline Analysis** | Literature synthesis + Stage 01 Urdu Kaldi alignment failure autopsy |
| **07** | Neural Speech Representation | **Sec. 5.3: Model Architecture** | XLS-R 300M 7-layer Conv1d + 24-layer Transformer + SSL transfer analysis |
| **08** | Sequence Alignment & ASR Training | **Sec. 6.1: Training Methodology & Ablations** | CTC training setup, `B-01` $\to$ `B-02C` scaling, robustness & MWER ablations |
| **09** | Decoding & Language Modelling | **Sec. 6.2: Decoding & LM Calibration** | 5-gram KenLM, shallow fusion ($\alpha, \beta, T=1.08$), oracle WER & rescoring |
| **10** | Scientific Evaluation | **Sec. 7: Results, Statistics & Reproducibility** | Multi-domain tables, paired bootstrap CIs, Stage 20R/20S/22C/27 reconciliation |
| **11** | Open Research Problems | **Sec. 8: New Contributions & Error Frontiers** | Student-led controlled experiments on unresolved weaknesses (WAAZ, code-switching) |
| **12** | Scientific Paper Writing | **Complete Manuscript & Artifact Release** | Internal peer review, reproducibility checklist, camera-ready paper |

---

## Files in This Workspace

- [`PAPER_OUTLINE.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/PAPER_OUTLINE.md): Detailed section-by-section manuscript blueprint.
- [`RESEARCH_LOG.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/RESEARCH_LOG.md): Living log of hypotheses, controlled experiments, verified metrics, limitations, and contributor records.
