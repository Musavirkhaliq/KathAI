# Code Walkthrough: Tracing Research Claims to Evidence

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
