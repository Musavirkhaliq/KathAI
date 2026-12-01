# Speech Science and Automatic Speech Recognition: From First Principles to Research

**Course Code**: CS-892 / EE-892  
**Academic Level**: Graduate / Research Seminar  
**Pedagogical Model**: Bottom-Up Speech Science + Running Research Case Study (EduCasheer Kashmiri ASR) + Progressive Collaborative Manuscript  
**Manuscript Workspace**: [`teaching/manuscript/README.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/README.md)

---

## 1. Course Mission

This course teaches the universal scientific, mathematical, linguistic, and computational foundations of human speech and Automatic Speech Recognition (ASR) through the real-world research problem of building a rigorous ASR system for the **Kashmiri language** (*Koshur*).

Every module simultaneously serves three objectives:
1. **Scientific Mastery**: Establish universal speech science from first principles—strictly bottom-up, without introducing concepts before their prerequisites.
2. **Transparent Research Reconstruction**: Inspect the real EduCasheer Kashmiri ASR repository (code, manifests, checkpoints, logs, failures, and forensic audits) with strict epistemic honesty.
3. **Collaborative Paper Development**: Every module includes a structured research activity that directly populates a section of our collaborative research manuscript ([`PAPER_OUTLINE.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/PAPER_OUTLINE.md)).

---

## 2. The 11-Question Concept Framework

Every major concept across all 12 modules is taught through the following structured lens:
1. What is the underlying scientific phenomenon?
2. Why is it important for speech recognition?
3. What mathematics describes it?
4. How have researchers historically approached it?
5. Where did we encounter this problem in Kashmiri ASR?
6. What approaches did we implement?
7. Why did we make those decisions?
8. What evidence did we obtain?
9. What failed and why?
10. What limitations remain?
11. How can students investigate or improve the approach?

---

## 3. Complete 12-Module, 46-Lecture Curriculum Blueprint

### Module 01: Understanding Speech and Our Research Problem
*Central Question: What is speech, and why is building Kashmiri speech recognition a research problem?*  
*Paper Contribution*: **Section 1 — Introduction & Problem Statement**
- **L01**: Understanding Human Speech, Language and Communication
- **L02**: Automatic Speech Recognition: Challenges and Mathematical Formulation
- **L03**: Low-Resource Speech Recognition and Our Kashmiri Research Journey
- *End-of-Module Research Activity*: Identify initial research questions, review foundational low-resource ASR literature, and draft Section 1 motivation.

### Module 02: Science of Human Speech
*Central Question: How does the human body produce speech, and how is information encoded in sound?*  
*Paper Contribution*: **Section 3.1 — Kashmiri Acoustic Phonetics Background**
- **L04**: Physics of Sound and Acoustic Waves
- **L05**: Biology of Speech Production and Source-Filter Theory
- **L06**: Acoustic Phonetics: Pitch, Harmonics, Formants and Resonances
- *End-of-Module Research Activity*: Measure and visualize $F_0, F_1, F_2$ on real Kashmiri recordings (central vowels /əː, ɨ/, vowel length, palatalization).

### Module 03: Digital Speech and Signal Processing
*Central Question: How can computers capture, represent and analyse human speech?*  
*Paper Contribution*: **Section 5.1 — Audio Preprocessing & Methodological Reliability**
- **L07**: Digital Audio, Sampling and Quantization
- **L08**: Fourier Analysis and Frequency Representation
- **L09**: STFT, Windowing and Spectrograms
- **L10**: Mel Filterbanks, MFCCs and Acoustic Feature Representations
- **L11**: Audio Preprocessing, Filtering and Resampling *(including the 22.05 kHz Bolbosh defect)*
- *End-of-Module Research Activity*: Reproduce the 22.05 kHz sampling-rate distortion on Kashmiri speech, compute formant shifts, and generate reproducible figures.

### Module 04: Linguistics and Computational Language Representation
*Central Question: What exactly should a speech recognition system predict?*  
*Paper Contribution*: **Sections 3.2 & 5.2 — Script, Vocabulary & Normalization Methodology**
- **L12**: Phonetics, Phonology and Linguistics for ASR
- **L13**: Kashmiri Phonology, Orthography and Linguistic Challenges
- **L14**: Unicode, Tokenization, Vocabulary and Text Normalization
- *End-of-Module Research Activity*: Audit character coverage (`|V|=47` vs. BPE), Unicode homoglyphs, and normalization correctness on Kashmiri transcripts.

### Module 05: Speech Datasets and Low-Resource Data Engineering
*Central Question: How do we obtain reliable training and evaluation data for a language with limited digital resources?*  
*Paper Contribution*: **Section 4 — Datasets & Benchmark Design**
- **L15**: Speech Corpus Design, Collection and Transcription
- **L16**: Data Quality, Alignment, Cleaning and Augmentation *(signal-level generation)*
- **L17**: Dataset Partitioning, Speaker Leakage and Benchmark Design
- *End-of-Module Research Activity*: Audit dataset manifests, detect duplicates/leakage, and verify speaker-disjoint statistics.

### Module 06: The Evolution of Speech Recognition
*Central Question: How have scientists attempted to solve speech recognition over the decades?*  
*Paper Contribution*: **Section 2 — Related Work & Baseline Analysis**
- **L18**: Template Matching, Dynamic Time Warping and Statistical ASR
- **L19**: Gaussian Mixture Models, HMMs and Viterbi Decoding
- **L20**: Pronunciation Lexicons, WFSTs and Classical ASR *(explaining the Stage 01 Urdu Kaldi failure)*
- **L21**: The Transition to End-to-End Neural Speech Recognition
- *End-of-Module Research Activity*: Literature positioning and critical comparison of classical vs. E2E baselines for Kashmiri.

### Module 07: Neural Networks and Speech Foundation Models
*Central Question: How can neural networks learn representations of speech?*  
*Paper Contribution*: **Section 5.3 — Model Architecture & Pretrained Selection**
- **L22**: Neural Networks and Learned Acoustic Representations
- **L23**: Temporal Convolutions and Receptive Fields *(XLS-R 7-layer CNN geometry)*
- **L24**: Attention and Transformers for Speech
- **L25**: Self-Supervised Learning and wav2vec 2.0
- **L26**: Multilingual Speech Foundation Models and XLS-R
- *End-of-Module Research Activity*: Probe layer-wise XLS-R 300M representations and cross-lingual transfer behavior on Kashmiri phonemes.

### Module 08: Sequence Alignment, Acoustic Modelling and Training
*Central Question: How does a machine learn to associate a speech signal with its transcription?*  
*Paper Contribution*: **Section 6.1 — Training Methodology & Acoustic Experiments**
- **L27**: The Sequence Alignment Problem
- **L28**: Connectionist Temporal Classification: Theory and Mathematics
- **L29**: Building and Training a CTC Speech Recognition Model
- **L30**: Transfer Learning, Fine-Tuning and Optimization
- **L31**: Data Scaling, Robustness and Sequence-Level Training *(`B-01` $\to$ `B-02C`, `R-01/R-02`, MWER)*
- *End-of-Module Research Activity*: Reproduce small-scale CTC training/ablations and analyze training logs.

### Module 09: Decoding and Language Modelling
*Central Question: How does a machine convert uncertain acoustic predictions into coherent language?*  
*Paper Contribution*: **Section 6.2 — Decoding Methodology & Ablations**
- **L32**: Greedy Decoding and Beam Search
- **L33**: CTC Prefix Beam Search
- **L34**: Statistical Language Models and KenLM
- **L35**: Shallow Fusion, Calibration and Neural Rescoring *($\alpha, \beta, T=1.08$, oracle WER)*
- *End-of-Module Research Activity*: Run decoding hyperparameter sweeps, oracle WER checks, and LM error analysis.

### Module 10: Evaluating Speech Recognition Scientifically
*Central Question: How do we know whether an apparent improvement is actually a scientific improvement?*  
*Paper Contribution*: **Section 7 — Results, Statistical Analysis & Reproducibility**
- **L36**: Edit Distance, WER, CER and Linguistic Error Analysis
- **L37**: Benchmarking, Generalization and Experimental Design *(multi-domain & long-form chunking Method C2)*
- **L38**: Statistical Significance, Confidence Intervals and Bootstrap Testing
- **L39**: Reproducibility and the Forensic Audit of Our Kashmiri ASR Research *(S20R/S20S, MWER negative result, S22C, Stage 27 parity)*
- *End-of-Module Research Activity*: Independently reproduce benchmark tables, bootstrap CIs, and parity checks.

### Module 11: Collaborative Research — Solving What Remains Unsolved
*Central Question: What have we not solved yet, and how can we make a genuine contribution?*  
*Paper Contribution*: **Section 8 — New Research Contributions & Error Frontiers**
- **L40**: How to Identify and Formulate a Research Problem
- **L41**: Literature Review and Research Hypothesis Development
- **L42**: Designing Controlled ASR Experiments
- **L43**: Collaborative Research Progress and Critical Analysis
- *End-of-Module Research Activity*: Design, execute, and log original controlled experiments on unresolved Kashmiri ASR weaknesses (e.g., WAAZ spontaneous speech, code-switching, central vowel disambiguation).

### Module 12: Scientific Paper Writing & Reproducible Publication
*Central Question: How do we communicate, verify, and publish our scientific findings with full reproducibility?*  
*Paper Contribution*: **Complete Manuscript & Open-Source Artifact Release**
- **L44**: Structuring a Speech Research Paper & Positioning Novelty
- **L45**: Synthesizing Figures, Tables, Error Analyses and Limitations
- **L46**: Reproducibility Checklists, Internal Peer Review and Manuscript Finalization
- *End-of-Module Research Activity*: Complete internal peer review, finalize [`RESEARCH_LOG.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/RESEARCH_LOG.md), and assemble the camera-ready manuscript.
