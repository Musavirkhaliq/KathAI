# Instructor Delivery Script: Lecture 02 (ASR Challenges & Formulation)

## Pedagogical Goals & Boundaries

Today we bridge human intuition (Lecture 01) to computational problem formulation.
Keep the mathematics **crystal clear and probabilistic**—focus on $X \to W$, Bayes' theorem, the worked 3-candidate table, the generic 8-block pipeline, and WER/CER intuition + limitations.
**Do NOT** introduce HMMs/Kaldi math, Conv1d receptive fields, CTC $\mathcal{B}$, beam search pruning, or Levenshtein DP tables today.

**Duration**: 90 Minutes

---

## Master Timetable (90 Minutes)

```
00:00 - 00:15 | Part 1 & 2: X -> W Sequence Transduction & Why ASR Is Probabilistic
00:15 - 00:35 | Part 3: MAP Decoding, Bayes' Theorem & Worked Numerical Example
00:35 - 00:50 | Part 4: Conceptual Evolution of ASR Approaches
00:50 - 01:05 | Part 5: Generic 8-Stage ASR Pipeline Anatomy
01:05 - 01:25 | Part 6: Measuring ASR (WER, CER, >100% WER, & Real Kashmiri Examples)
01:25 - 01:30 | Lab 02 Briefing & Closing Question
```

---

## Minute-by-Minute Delivery Guide

### 00:00 - 00:15 | Parts 1 & 2: Computational Problem & Uncertainty
- Write $X \longrightarrow W$ in the center of the board.
- Ask: *"Why can't we just train a standard classifier like digit recognition?"* Elicit answers: variable lengths, no word boundaries, vast output space, acoustic ambiguity.
- Use the *"recognize speech"* vs. *"wreck a nice beach"* example to motivate $P(W \mid X)$.

### 00:15 - 00:35 | Part 3: Bayes' Theorem & Worked Example
- Write $\hat{W} = \arg\max_W P(W \mid X) = \arg\max_W P(X \mid W) P(W)$ and explain why $P(X)$ cancels when comparing candidates for the same audio.
- Walk through the 3-candidate educational table on the board (`Sentence A: 0.70*0.10=0.070`, `Sentence B: 0.50*0.40=0.200`, `Sentence C: 0.20*0.50=0.100`).
- Ask: *"Why did Sentence B beat Sentence A even though A sounded closer acoustically?"*
- Add the two caveats clearly: (1) MAP optimizes exact whole-sentence accuracy, not word-level WER; (2) modern neural networks don't all explicitly split $P(X \mid W)$ and $P(W)$.

### 00:35 - 00:50 | Part 4: Five Historical Approaches
- Present the 5 approaches conceptually (`Template matching` $\to$ `Statistical` $\to$ `Hybrid neural` $\to$ `End-to-end` $\to$ `Speech foundation models`), emphasizing the *problem* each solved rather than equations.

### 00:50 - 01:05 | Part 5: Generic 8-Stage Pipeline
- Draw the vertical 8-stage pipeline (`Audio Input` $\to$ `Final Transcription`).
- Emphasize that this is a *conceptual map* of Modules 03–10, and real systems often merge or skip stages.

### 01:05 - 01:25 | Part 6: WER, CER & Real Kashmiri Error Examples
- Write $\mathrm{WER} = \frac{S + D + I}{N} \times 100$.
- Show a quick >100% WER example on the board ($N=5$, $S+D+I=6 \implies 120\%$).
- Show the real Kashmiri digit-normalization example (`1908` vs. spoken Kashmiri words: 90% WER despite 100% preserved meaning!).

### 01:25 - 01:30 | Lab Briefing & Bridge
- Introduce **Practical Lab 02** (Bayesian disambiguation + manual & library WER/CER on Kashmiri transcripts).
- **Closing Question**: *"If ASR is so well-established, why do existing systems fail on languages like Kashmiri?"* $\to$ **Lecture 03**.
