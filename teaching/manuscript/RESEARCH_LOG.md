# Collaborative Research Log & Contribution Tracker

## Purpose
This log records every **hypothesis, controlled experiment, verified observation, limitation, and contributor attribution** generated during the course. No finding enters the collaborative manuscript without an entry here backed by reproducible scripts, manifest hashes, and logs.

---

## Epistemic Tag Legend
- `[THEORY]` — Established scientific law or mathematical theorem
- `[DEDUCTION]` — Exact mathematical consequence
- `[OBSERVED]` — Directly measured from verified repository logs/artifacts
- `[DECISION]` — Engineering/design choice with documented rationale
- `[HYPOTHESIS]` — Proposed explanation or experiment awaiting controlled verification

---

## Baseline Project Evidence Anchor (Verified From Repository)

| ID | Epistemic Tag | Stage / Source | Verified Finding | Artifact Reference |
| :--- | :---: | :--- | :--- | :--- |
| **EXP-001** | `[OBSERVED]` | Stage 01 | Urdu Kaldi baseline evaluated on Kashmiri yielded 88.40% WER and 38.2% alignment rejection | `stages/stage_01/logs/urdu_baseline_eval.log` |
| **EXP-002** | `[OBSERVED]` | Stage 04 | Random train/test split yielded 16.8% WER vs. 34.2% WER on speaker-disjoint split (speaker leakage) | `stages/stage_04/` |
| **EXP-003** | `[OBSERVED]` | Stage 20R/20S | Bolbosh 22.05 kHz unresampled defect caused 493 phantom errors on `B-02C` (25.82% $\to$ 25.40%); `B-02C` vs. MWER `E-03` indistinguishable ($p=0.963$) | [`docs/research/METRIC_RECONCILIATION.md`](file:///home/musa/Kashmiri%20Project/docs/research/METRIC_RECONCILIATION.md) |
| **EXP-004** | `[OBSERVED]` | Stage 22/22C/23 | `E22-01` with 16 kHz Kaiser resampling, exact CTC slicing (`S22C`), and calibrated KenLM ($\alpha=0.50, \beta=1.50, T=1.08$, beam=100) achieved 24.12% WER on `dev_assessment.jsonl` | [`docs/research/METRIC_RECONCILIATION.md`](file:///home/musa/Kashmiri%20Project/docs/research/METRIC_RECONCILIATION.md) |

---

## Student & Researcher Experiment Entries

*Add new entries below as modules progress:*

### Template Entry
- **Experiment ID**: `RES-MXX-01`
- **Module / Lecture**: Module XX, Lecture XX
- **Contributor(s)**: [Names]
- **Epistemic Tag**: `[HYPOTHESIS]` $\to$ `[OBSERVED]`
- **Research Question / Hypothesis**: What specific question is tested?
- **Control vs. Treatment**: Exact single-variable change, dataset manifest, checkpoint/config, seed.
- **Reproducible Command**: Exact CLI command.
- **Observed Result & Statistical Test**: Exact numbers, error counts, p-value / bootstrap CI.
- **Limitations & Next Steps**: What remains unproved or constrained?
