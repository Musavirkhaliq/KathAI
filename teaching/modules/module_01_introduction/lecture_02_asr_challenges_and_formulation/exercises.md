# Exercises: Lecture 02

## Problem 1: Sequence Transduction vs. Fixed Classification
Give three concrete reasons why converting speech $X$ to text $W$ cannot be solved as a standard fixed-input, fixed-class classification problem.

---

## Problem 2: Bayesian MAP Scoring
Suppose an ASR system hears an ambiguous utterance $X$ and evaluates three candidate transcriptions:
- Candidate 1: $P(X \mid W_1) = 0.60$, $P(W_1) = 0.05$
- Candidate 2: $P(X \mid W_2) = 0.45$, $P(W_2) = 0.30$
- Candidate 3: $P(X \mid W_3) = 0.15$, $P(W_3) = 0.65$

1. Compute the unnormalized posterior score $P(X \mid W) \cdot P(W)$ for each candidate. Which candidate does MAP decoding select?
2. Explain in one sentence why $P(X)$ does not need to be computed to compare these three candidates.

---

## Problem 3: WER Above 100%
Consider a 3-word reference transcript:
$$R = \text{"she is here"}$$
And a noisy model hypothesis containing hallucinations:
$$H = \text{"oh yes she actually is right over here"}$$
1. Identify $N$, $S$, $D$, and $I$.
2. Compute the Word Error Rate ($\mathrm{WER}$). Explain why it exceeds $100\%$.

---

## Problem 4: Limitations of WER
Explain two situations where a model's reported WER can look misleadingly high—or misleadingly low—relative to true user usefulness.
