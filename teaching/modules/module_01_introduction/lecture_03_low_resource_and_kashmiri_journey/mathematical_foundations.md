# Quantitative & Methodological Foundations: Lecture 03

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
