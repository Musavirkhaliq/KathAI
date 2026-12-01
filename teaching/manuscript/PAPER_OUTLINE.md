# Collaborative Manuscript Outline: Kashmiri Automatic Speech Recognition

**Working Title**: *From Signal Defects to Certified End-to-End Speech Recognition for Low-Resource Kashmiri: A Reproducible Investigation*  
**Target Venue Style**: Interspeech / IEEE ICASSP / Speech Communication

---

## Abstract *(Finalized in Module 12)*
- Concise summary of the low-resource Kashmiri ASR problem, dataset construction, preprocessing/normalization findings, XLS-R + CTC + KenLM architecture, forensic discoveries (22.05 kHz defect, speaker leakage, MWER negative result), certified multi-domain WER results, and new student-led contributions.

---

## 1. Introduction & Problem Statement *(Populated in Module 01)*
- **1.1 Motivation**: Sociolinguistic importance of Kashmiri (*Koshur*, Dardic branch of Indo-Aryan) and the absence of reliable speech technology.
- **1.2 Why Low-Resource Kashmiri ASR Is Hard**: Acoustic variability, non-standardized Perso-Arabic orthography, central vowels, palatalization, and data scarcity.
- **1.3 Research Questions**:
  1. Why do cross-lingual classical pipelines (Urdu Kaldi) fail on Kashmiri?
  2. How do signal-processing, normalization, and split-hygiene defects confound low-resource ASR evaluation?
  3. How effectively do multilingual self-supervised speech models (`XLS-R 300M`) + character CTC + calibrated KenLM generalize across disjoint Kashmiri domains?
  4. What unresolved error modes remain in spontaneous and code-switched Kashmiri speech?

---

## 2. Related Work & Baseline Analysis *(Populated in Module 06)*
- **2.1 Classical Hybrid ASR**: HMM-GMM/DNN, pronunciation lexicons, WFST decoding ($H \circ C \circ L \circ G$).
- **2.2 Cross-Lingual Urdu Kaldi Baseline Failure**: Stage 01 alignment rejection (`38.2%`) and `88.40%` WER autopsy.
- **2.3 Modern End-to-End & Multilingual Foundation Models**: CTC, AED (`Whisper`), Transducers, `wav2vec 2.0`, `XLS-R`, `IndicConformer`.

---

## 3. Kashmiri Linguistic & Acoustic Background *(Populated in Modules 02 & 04)*
- **3.1 Acoustic Phonetics** *(Module 02)*: Central vowels (/ə, əː, ɨ, ɨː/), $F_1/F_2$ distributions, vowel length contrasts, and palatalization acoustics from real Kashmiri recordings.
- **3.2 Orthographic & Script Challenges** *(Module 04)*: Extended Perso-Arabic characters (`ٲ, ٳ, ۄ, ۆ, ؠ`), diacritic omission, Unicode homoglyphs, and ZWNJ behavior.

---

## 4. Datasets & Benchmark Design *(Populated in Module 05)*
- **4.1 Corpus Collection & Consolidation**: Bolbosh, IndicVoices, WAAZ, Quranic Kashmiri, community contributions.
- **4.2 Quality Auditing & Cleaning**: Duration distributions, physical audio scans, duplicate/corrupted sample filtering.
- **4.3 Speaker Leakage & Disjoint Partitioning**: Historical random-split leakage (`16.8%` vs. `34.2%` WER) vs. zero-speaker-overlap bipartite partitioning across multi-domain test sets.

---

## 5. Methodology *(Populated in Modules 03, 04 & 07)*
- **5.1 Audio Preprocessing & Methodological Reliability** *(Module 03)*: 16 kHz mono float32 conditioning, polyphase Kaiser-windowed sinc resampling (`beta=8.5555`, `rolloff=0.94`), and forensic analysis of the 22.05 kHz Bolbosh defect.
- **5.2 Text Normalization & Vocabulary Design** *(Module 04)*: Deterministic `Normalizer v3`, character-level (`|V|=47`) vs. subword BPE analysis.
- **5.3 Acoustic Model Architecture** *(Module 07)*: `XLS-R 300M` 7-layer temporal Conv1d feature extractor (`RF=400`, `stride=320`) + 24-layer Transformer + linear CTC projection head + exact CTC frame slicing (`S22C`).

---

## 6. Training & Decoding Methodology *(Populated in Modules 08 & 09)*
- **6.1 CTC Training & Ablations** *(Module 08)*: Blank-bias initialization, optimization, `B-01` $\to$ `B-02A/B/C` acoustic scaling, robustness augmentation (`R-01`, `R-02`), and MWER sequence-training investigation.
- **6.2 Decoding & Language Modelling** *(Module 09)*: CTC prefix beam search, Kashmiri 5-gram KenLM, shallow fusion ($\alpha, \beta$), acoustic temperature calibration ($T = 1.08$), and N-best rescoring/oracle analysis.

---

## 7. Experimental Results, Statistical Analysis & Reproducibility *(Populated in Module 10)*
- **7.1 Multi-Domain Disjoint Benchmark Results**: Performance across Clean, Bolbosh, IndicVoices, Quranic, WAAZ, and Noisy splits (`E22-01` vs. baselines and external models).
- **7.2 Statistical Significance**: 10,000-iteration paired bootstrap confidence intervals and Wilcoxon signed-rank tests.
- **7.3 Forensic Audit & Metric Reconciliation**: Resolving the 22.05 kHz recovery (`493` phantom errors), MWER negative result ($p = 0.963$), exact CTC slicing (`S22C`), and historical-vs-refactored inference parity (`Stage 27`).

---

## 8. Open Problems & New Research Contributions *(Populated in Module 11)*
- **8.1 Unresolved Error Modes**: Spontaneous WAAZ speech (`51.80%` WER), Kashmiri–Urdu–English code-switching, unseen dialectal variation, and diacritic/central-vowel confusions.
- **8.2 Student-Led Controlled Experiments**: Verified ablations, error analyses, and novel hypotheses tested during Module 11.

---

## 9. Conclusion & Reproducibility Statement *(Populated in Module 12)*
- Summary of scientific findings, limitations, open-source artifact checklist, and future directions.
