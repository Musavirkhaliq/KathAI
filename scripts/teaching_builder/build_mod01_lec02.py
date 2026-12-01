#!/usr/bin/env python3
"""
Builder Script for Module 01, Lecture 02:
"Automatic Speech Recognition: Challenges and Mathematical Formulation"

Generates all 11 standard documents in:
teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/

Strictly adheres to the Module 01 Prerequisite Boundary:
- Formulates X -> W, probabilistic ambiguity, MAP decoding via Bayes' theorem,
  conceptual ASR approaches, generic 8-block pipeline, and WER/CER + limitations.
- Defers Levenshtein DP to Module 10, DSP to Modules 2-3, Neural/CTC/Decoding math to Modules 6-9.
- Uses real verified Kashmiri prediction examples from the repository.
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
LECTURE_DIR = BASE_DIR / "teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation"

# ---------------------------------------------------------------------------
# 1. README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 02: Automatic Speech Recognition — Challenges and Mathematical Formulation

**Module**: 01 — Understanding Speech and Our Research Problem  
**Central Question**: *Given an uncertain acoustic signal, how can a machine determine what was spoken?*  
**Prerequisite Boundary**: Elementary mathematics, basic probability, and introductory Python. No wave equations, Fourier transforms, neural network math, CTC derivations, beam search algorithms, or Levenshtein dynamic programming are developed here.

---

## Lecture Overview

In Lecture 01, we observed that human speech varies dramatically across speakers, rates, channels, and environments—yet humans recover the intended sentence effortlessly. In this lecture, we turn that observation into a formal scientific problem: **how can a machine recover a discrete sequence of words $W$ from an uncertain, variable-length acoustic signal $X$?**

We introduce why speech recognition is fundamentally **probabilistic** rather than deterministic, derive Maximum A Posteriori (MAP) decoding from Bayes' Theorem, trace the conceptual evolution of ASR approaches, walk through the **generic 8-stage anatomy** of a speech recognition system, and learn how transcription accuracy is measured (along with the critical limitations of WER and CER).

---

## Learning Objectives

By the end of this lecture, students will be able to:
1. Formulate Automatic Speech Recognition as a **variable-length sequence transduction problem under uncertainty** ($X \longrightarrow W$), explaining why it is not a simple fixed-length classification task.
2. Contrast **deterministic** and **probabilistic** reasoning, and explain why uncertain acoustic observations require conditional probabilities $P(W \mid X)$.
3. Apply **Bayes' Theorem** to derive the MAP decision rule $\hat{W} = \arg\max_W P(X \mid W) P(W)$, clearly distinguishing **acoustic likelihood** $P(X \mid W)$ from **linguistic prior** $P(W)$—while recognizing that not all modern architectures explicitly factorize the problem this way.
4. Summarize the five major historical paradigms of ASR (**template matching**, **statistical models**, **hybrid neural systems**, **end-to-end systems**, and **speech foundation models**) through the scientific problems each sought to solve.
5. Describe the role of each block in a **generic conceptual ASR pipeline** from `Audio Input` to `Final Transcription`.
6. Compute **Word Error Rate (WER)** and **Character Error Rate (CER)**, and explain five critical limitations of these metrics (including why WER can exceed 100% and why normalization affects scores).

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/lecture_notes.md) | Complete chapter covering Parts 1–6, worked Bayesian example, conceptual pipeline, and WER/CER limitations. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/instructor_script.md) | 90-minute delivery plan with interactive probability exercises and board layouts. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/mathematical_foundations.md) | Rigorous probability derivation of MAP decoding, zero-one sequence loss note, and WER/CER definitions. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/code_walkthrough.md) | Inspecting `calculate_wer_and_cer()` in [`src/evaluation/metrics.py`](file:///home/musa/Kashmiri%20Project/src/evaluation/metrics.py) at a high level (deferring DP internals to Module 10). |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/practical_lab.md) | **Practical Lab 02**: Bayesian disambiguation in Python, manual WER/CER, library evaluation, and real Kashmiri transcript analysis. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/exercises.md) | Analytical exercises on sequence transduction, Bayesian scoring, and WER/CER edge cases (>100% WER, normalization). |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/solutions.md) | Complete worked solutions and explanations. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/quiz.md) | 5 concept-check MCQs with answer key and distractor analyses. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/research_connections.md) | Selected real Kashmiri ASR evaluation examples illustrating meaning preservation vs. WER and insertion errors. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/references.md) | Foundational readings on Bayesian ASR formulation and speech recognition history. |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 02: Automatic Speech Recognition — Challenges and Mathematical Formulation

**Central Question**: *Given an uncertain acoustic signal, how can a machine determine what was spoken?*

---

## Part 1 — From Speech to a Computational Problem

In Lecture 01, we saw that a computer receives speech as a long numerical array representing sound pressure over time. Our computational goal is to transform that acoustic observation into the spoken words:

$$X \longrightarrow W$$

where:
- $X$ represents an **observed acoustic sequence** (for example, thousands of audio measurements or frames over time).
- $W$ represents the corresponding **sequence of words** (or characters/tokens).

### Why This Is Not a Straightforward Classification Problem `[THEORY]`

In introductory machine learning, students often start with fixed-input classification (e.g., classifying a $28 \times 28$ image into one of 10 digits). Speech recognition is fundamentally harder for four structural reasons:

1. **Variable and Unaligned Lengths**: Input $X$ might contain $48,000$ audio samples ($3\text{ seconds}$), while output $W$ contains $6$ words. Speaking faster shrinks $X$ without changing $W$, and there are no explicit time markers in $X$ saying where Word 1 ends and Word 2 begins.
2. **Infinite Output Space**: Instead of choosing among 10 fixed classes, $W$ is a sequence drawn from a vast, combinatorially large set of possible sentences in the language.
3. **Many-to-One Acoustic Realizations**: The same word sequence $W$ produces wildly different acoustic signals $X$ across different speakers, speaking rates, microphones, and background noise.
4. **One-to-Many Ambiguity**: A single noisy or ambiguous acoustic segment $X$ can plausibly match multiple different word sequences $W_1, W_2, W_3$.

Therefore, Automatic Speech Recognition is best understood as a **variable-length sequence transduction problem under uncertainty**.

---

## Part 2 — Why Speech Recognition Is Probabilistic

To handle uncertainty, we must contrast two ways of designing a system `[THEORY]`:

- **Deterministic Systems**: Given input $x$, the system always applies a fixed rule to produce a single rigid output $f(x)$ with no representation of doubt. (For example, looking up a typed word in a dictionary.)
- **Probabilistic Systems**: Given an uncertain observation $X$, multiple interpretations may be compatible with the evidence. Instead of committing blindly to one rigid rule, the system assigns probabilities to competing hypotheses and selects the most plausible one.

### When Acoustics Alone Are Ambiguous

Consider two English phrases that sound nearly identical when spoken quickly:
- Candidate $W_1$: *"recognize speech"*
- Candidate $W_2$: *"wreck a nice beach"*

Both produce remarkably similar acoustic patterns in $X$. Yet in a university lecture on artificial intelligence, $W_1$ is vastly more plausible than $W_2$. Conversely, in a story about a hurricane hitting a coastline, $W_2$ becomes plausible.

Because the observed signal $X$ leaves room for multiple interpretations, we represent our uncertainty using **conditional probability**:

$$P(W \mid X)$$

This reads: *"the probability that word sequence $W$ was spoken, given that we observed acoustic signal $X$."*

---

## Part 3 — Mathematical Formulation of ASR

### 3.1 Maximum A Posteriori (MAP) Decoding `[THEORY]`

If we want to pick the single most probable transcription $\hat{W}$ given the observed speech $X$, we choose the candidate $W$ that maximizes the posterior probability $P(W \mid X)$:

$$\hat{W} = \arg\max_W P(W \mid X)$$

This decision rule is known as **Maximum A Posteriori (MAP) decoding**.

### 3.2 Applying Bayes' Theorem `[DEDUCTION]`

Often, it is easier to separate the problem into two questions: *"How does a word sequence sound?"* and *"Which word sequences occur in the language?"* Applying **Bayes' Theorem**:

$$P(W \mid X) = \frac{P(X \mid W) \, P(W)}{P(X)}$$

Notice that while we compare different candidate transcriptions $W_1, W_2, W_3, \dots$ for the **same** audio recording $X$, the denominator $P(X)$ does not depend on $W$—it is a constant scaling factor across all candidates. Removing $P(X)$ does not change which candidate achieves the maximum:

$$\boxed{\hat{W} = \arg\max_W P(X \mid W) \, P(W)}$$

Each term answers a distinct, intuitive question:

| Component | Name | Fundamental Question |
| :--- | :--- | :--- |
| $P(X \mid W)$ | **Acoustic likelihood** | *How compatible is the observed speech $X$ with this transcription $W$?* |
| $P(W)$ | **Linguistic prior** | *How plausible is this word sequence $W$ in the language?* |
| $P(W \mid X)$ | **Posterior probability** | *How plausible is this transcription $W$ given the observed speech $X$?* |

### 3.3 Worked Educational Example *(Hypothetical Probabilities)*

Suppose an ASR system hears a noisy 3-word utterance $X$ and considers three candidate sentences (the numbers below are **hypothetical educational probabilities** chosen to illustrate the mathematics):

| Candidate | Acoustic Likelihood $P(X \mid W)$ | Language Prior $P(W)$ | Combined Score $P(X \mid W) \cdot P(W)$ |
| :--- | :---: | :---: | :---: |
| **Sentence A** | **0.70** | 0.10 | 0.070 |
| **Sentence B** | 0.50 | 0.40 | **0.200** |
| **Sentence C** | 0.20 | **0.50** | 0.100 |

Look closely at what happens:
- **Sentence A** has the highest acoustic match (`0.70`), but it is an awkward, unlikely phrase (`0.10`). Its combined score is only `0.070`.
- **Sentence C** is the most common phrase in the language (`0.50`), but it matches the audio poorly (`0.20`). Its combined score is `0.100`.
- **Sentence B** balances strong acoustic compatibility (`0.50`) with strong linguistic plausibility (`0.40`), winning with the highest combined score (`0.200`).

**Key takeaway**: *The candidate with the highest acoustic likelihood alone is not necessarily the most probable transcription.*

### 3.4 Two Important Scientific Caveats `[THEORY]`

1. **Zero-One Loss vs. Word Error Rate**: Mathematically, MAP decoding $\arg\max_W P(W \mid X)$ is optimal under **zero-one sequence loss** (getting the *entire sentence* 100% exact vs. making any mistake at all). It does **not** automatically minimize expected word-level error rate (for example, getting 9 out of 10 words right). Optimizing directly for expected word errors (Minimum Bayes Risk decoding) is a deeper topic we revisit in later modules.
2. **Not Every Modern System Uses Explicit Bayesian Factorization**: While the Bayesian factorization $P(X \mid W) P(W)$ shaped decades of classical ASR, modern End-to-End neural models often estimate $P(W \mid X)$ **directly** without explicitly separating $P(X \mid W)$ and $P(W)$—and may later combine a direct acoustic model with an external language model during decoding.

---

## Part 4 — How Scientists Have Approached ASR

Over the past seventy years, speech recognition has evolved through five major scientific paradigms, each invented to overcome a fundamental bottleneck of the previous one `[THEORY]`:

| Scientific Approach | Fundamental Idea | Problem It Attempted to Solve |
| :--- | :--- | :--- |
| **1. Template Matching** | Store reference audio templates for words and compare new audio against them (using time-warping alignment). | How to match utterances spoken at slightly different speeds. |
| **2. Statistical Models** | Model sequences probabilistically using acoustic distributions and $n$-gram language probabilities. | How to generalize beyond a tiny set of memorized recordings to large vocabularies. |
| **3. Hybrid Neural Systems** | Replace classical acoustic probability estimators with neural networks while keeping structured sequence alignment and dictionaries. | How to learn richer, non-linear acoustic representations from noisy speech. |
| **4. End-to-End Systems** | Train a single neural architecture to map speech directly to character or subword sequences. | How to eliminate hand-crafted pronunciation dictionaries and fragile multi-stage pipelines. |
| **5. Speech Foundation Models** | Pretrain massive encoders on hundreds of thousands of hours of unlabeled multilingual speech, then adapt to target languages. | How to build accurate ASR even when labeled data for a target language is scarce. |

*(We will study the mathematics and implementations of each of these paradigms in Modules 06–09.)*

---

## Part 5 — Anatomy of a Speech Recognition System

Before inspecting our specific Kashmiri ASR codebase in Lecture 03 and later modules, it is essential to understand the **generic conceptual pipeline** of a speech recognition system:

```
  [Audio Input]
        │
        ▼
  [Audio Preprocessing]                  (Standardize format, channels, loudness, sample rate)
        │
        ▼
  [Acoustic Representation]              (Convert raw samples into structured acoustic features)
        │
        ▼
  [Acoustic Modelling]                   (Score how acoustic frames relate to speech units)
        │
        ▼
  [Sequence Prediction]                  (Handle variable-length alignment from frames to tokens)
        │
        ▼
  [Decoding & Linguistic Information]    (Search for fluent, plausible word sequences)
        │
        ▼
  [Text Normalization]                   (Standardize spelling, Unicode, punctuation, digits)
        │
        ▼
  [Final Transcription]
```

### What Each Component Does (Conceptual Roles)
1. **Audio Input**: Reads raw recorded sound from a file or microphone stream.
2. **Audio Preprocessing**: Cleans and standardizes technical properties (mono channels, consistent sampling rate, safe amplitude range) so downstream components receive uniform inputs.
3. **Acoustic Representation**: Extracts informative patterns over short time windows (covered in Module 03 & Module 07).
4. **Acoustic Modelling**: Maps acoustic patterns to probabilities over speech sounds or characters (Modules 06–08).
5. **Sequence Prediction**: Bridges the length mismatch between many acoustic time steps and fewer output symbols (Module 08).
6. **Decoding & Linguistic Information**: Combines acoustic predictions with language knowledge to select coherent word sequences (Module 09).
7. **Text Normalization**: Converts raw predicted characters into clean, standardized text (Module 04).

> **Important Clarification**: This is a **conceptual pipeline**. Real ASR architectures frequently **combine, omit, or reorganize** these blocks—for example, some End-to-End models merge representation, acoustic modelling, and sequence prediction into one network, while others skip external language models during greedy decoding.

---

## Part 6 — How Do We Know Whether ASR Works?

Once a system outputs a predicted transcription (hypothesis $H$) for a recording whose true transcript is reference $R$, we need an objective way to count mistakes.

### 6.1 Word Error Rate (WER) and Character Error Rate (CER) `[THEORY]`

We align the predicted words against the reference words and count three types of errors:
- **$S$ (Substitutions)**: A reference word was replaced by a different word.
- **$D$ (Deletions)**: A reference word was missed/omitted.
- **$I$ (Insertions)**: An extra word was hallucinated that was not in the reference.
- **$N$**: Total number of words in the reference transcript.

**Word Error Rate (WER)** is defined as:

$$\mathrm{WER} = \frac{S + D + I}{N} \times 100\%$$

**Character Error Rate (CER)** uses the exact same formula, but counts substitutions, deletions, insertions, and total length $N_{\text{char}}$ at the **character** level instead of the word level. *(The dynamic programming algorithm used to find the optimal alignment—Levenshtein distance—will be studied in Module 10.)*

### 6.2 Five Critical Limitations of WER and CER `[THEORY]`

1. **WER Does Not Measure Meaning**: Replacing a small function word (e.g., *"a"* $\to$ *"the"*) counts as 1 error, and replacing *"not"* (which flips the entire meaning of a sentence!) also counts as just 1 error.
2. **Normalization Policies Change Scores Dramatically**: If the speaker says *"nineteen oh eight"* and the reference writes `1908` while the model outputs the spoken Kashmiri words, WER treats all of those words as errors even though the transcription is acoustically and semantically accurate!
3. **Overall Averages Hide Failures**: A 20% average WER can mask 5% WER on clean studio speech and 60% WER on spontaneous elderly speakers or noisy street audio.
4. **WER Can Exceed 100%**: Because insertions $I$ are added to the numerator while $N$ is only the reference word count, if a 5-word reference receives 7 wrong/inserted words ($S + D + I = 6$ or $7$), $\mathrm{WER} = \frac{6}{5} \times 100\% = 120\%$!
5. **Fair Comparison Requires Identical Conditions**: Comparing two models' WER numbers is scientifically invalid unless both were evaluated on the exact same test set, preprocessing, and text normalization rules.

---

## Closing Question (Bridge to Lecture 03)

We now have a clear mathematical formulation of ASR, a generic 8-stage pipeline, and an objective way to measure errors.

**If speech recognition is already such a well-established scientific problem with powerful global models, why do existing systems perform poorly on certain languages—such as Kashmiri?**

That question launches **Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey**.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 02 (ASR Challenges & Formulation)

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
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Mathematical Foundations: Lecture 02

**Scope Note**: Covers probabilistic formulation (Bayes' theorem, MAP decision rule, zero-one loss optimality) and WER/CER definitions. Levenshtein dynamic programming is deferred to Module 10.

---

## 1. Bayes' Theorem and the MAP Decision Rule `[THEORY]`

Let $\mathcal{W}$ denote the set of all possible word sequences in the language, and let $X$ be a fixed acoustic observation.

Under **Maximum A Posteriori (MAP)** decoding, we choose the transcription $\hat{W} \in \mathcal{W}$ maximizing the posterior probability:

$$\hat{W} = \arg\max_{W \in \mathcal{W}} P(W \mid X)$$

By Bayes' Theorem:

$$P(W \mid X) = \frac{P(X \mid W) \, P(W)}{P(X)}$$

where $P(X) = \sum_{W' \in \mathcal{W}} P(X \mid W') P(W')$ is the marginal probability of the acoustic signal. Since $P(X) > 0$ does not depend on the candidate $W$ inside $\arg\max_W$:

$$\arg\max_{W \in \mathcal{W}} \frac{P(X \mid W) \, P(W)}{P(X)} = \arg\max_{W \in \mathcal{W}} P(X \mid W) \, P(W)$$

### Note on Log-Probability Form `[DEDUCTION]`
Because probabilities of long sequences become tiny numbers (risking floating-point underflow) and $\log(\cdot)$ is strictly monotonically increasing:

$$\hat{W} = \arg\max_{W \in \mathcal{W}} \big[ \log P(X \mid W) + \log P(W) \big]$$

---

## 2. Why MAP Optimizes Zero-One Sequence Loss `[THEORY]`

Define the **zero-one sequence loss** between a predicted sentence $\hat{W}$ and true sentence $W^*$:

$$\mathcal{L}_{0-1}(\hat{W}, W^*) = \begin{cases} 0 & \text{if } \hat{W} = W^* \\ 1 & \text{if } \hat{W} \neq W^* \end{cases}$$

The expected risk of predicting $\hat{W}$ given $X$ is:

$$R(\hat{W} \mid X) = \sum_{W^* \in \mathcal{W}} \mathcal{L}_{0-1}(\hat{W}, W^*) P(W^* \mid X) = \sum_{W^* \neq \hat{W}} P(W^* \mid X) = 1 - P(\hat{W} \mid X)$$

Minimizing expected risk $1 - P(\hat{W} \mid X)$ is mathematically equivalent to **maximizing $P(\hat{W} \mid X)$**. However, $\mathcal{L}_{0-1}$ treats a 1-word typo the same as getting every word wrong, so MAP does not strictly minimize expected **Word Error Rate**.

---

## 3. Word Error Rate (WER) and Character Error Rate (CER) `[THEORY]`

Given a reference sequence of $N$ words and an aligned hypothesis with $S$ substitutions, $D$ deletions, and $I$ insertions:

$$\mathrm{WER} = \frac{S + D + I}{N} \times 100\%$$

Note the mathematical bounds:
- Minimum: $\mathrm{WER} = 0\%$ when $S = D = I = 0$.
- Upper bound: **Unbounded above $100\%$** whenever $S + D + I > N$ (since insertions $I$ can be arbitrarily large).

At the character level, with character reference length $N_{\text{char}}$ and character-level edits $S_c, D_c, I_c$:

$$\mathrm{CER} = \frac{S_c + D_c + I_c}{N_{\text{char}}} \times 100\%$$
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Inspecting the Repository's ASR Evaluator

In this walkthrough, we look at how our repository computes WER and CER in [`src/evaluation/metrics.py`](file:///home/musa/Kashmiri%20Project/src/evaluation/metrics.py)—focusing on inputs, outputs, and normalization flags (we will study the dynamic programming alignment algorithm inside `levenshtein_distance` in Module 10).

---

## 1. Calling `calculate_wer_and_cer()`

```python
# From src/evaluation/metrics.py (lines 39-58)
def calculate_wer_and_cer(ref: str, hyp: str, normalize: bool = False) -> Dict[str, Any]:
    if normalize:
        ref = normalize_for_wer_evaluation(ref)
        hyp = normalize_for_wer_evaluation(hyp)

    ref_words = ref.strip().split()
    hyp_words = hyp.strip().split()

    # Word level
    if len(ref_words) == 0:
        wer = 1.0 if len(hyp_words) > 0 else 0.0
        word_dist = len(hyp_words)
        ref_word_count = 0
    else:
        word_dist = levenshtein_distance(ref_words, hyp_words)
        wer = word_dist / len(ref_words)
        ref_word_count = len(ref_words)
```

### Key Observations:
1. **`normalize: bool = False`**: Notice that `calculate_wer_and_cer` exposes a `normalize` switch! When `normalize=True`, both reference and hypothesis pass through text normalization *before* counting errors. This directly demonstrates why normalization policy changes reported WER.
2. **Word Tokenization via `.split()`**: Words are separated by whitespace. If spacing differs in Perso-Arabic text, word counts $N$ and WER change immediately.
3. **Empty Reference Edge Case**: If `len(ref_words) == 0` and the model hallucinates words (`len(hyp_words) > 0`), `wer` is set to `1.0` (`100%`) to avoid division by zero.
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab 02: Building Our First ASR Evaluator

## Objectives
1. Simulate **Bayesian word disambiguation** in Python.
2. Manually calculate **WER and CER** for simple examples (including an insertion case exceeding 100%).
3. Use the project's evaluation function (`src/evaluation/metrics.py`) to measure errors.
4. Compare **real reference and predicted Kashmiri transcripts** from our repository.
5. Analyze differences between **strict transcription correctness** and **preservation of meaning**.

---

## Part 1: Simulating Bayesian Word Disambiguation

Run the following script to reproduce and experiment with the MAP calculation from Part 3:

```python
#!/usr/bin/env python3
# Practical Lab 02 - Part 1: Bayesian Candidate Ranking (Educational Simulation)

candidates = [
    {"text": "Sentence A (acoustically close, rare phrasing)",   "p_x_given_w": 0.70, "p_w": 0.10},
    {"text": "Sentence B (balanced acoustics & strong grammar)", "p_x_given_w": 0.50, "p_w": 0.40},
    {"text": "Sentence C (poor acoustics, very common phrase)",  "p_x_given_w": 0.20, "p_w": 0.50},
]

print(f"{'Candidate':48s} | {'P(X|W)':>6s} | {'P(W)':>6s} | {'Score':>7s}")
print("-" * 76)
for c in candidates:
    score = c["p_x_given_w"] * c["p_w"]
    c["score"] = score
    print(f"{c['text']:48s} | {c['p_x_given_w']:6.2f} | {c['p_w']:6.2f} | {score:7.3f}")

winner = max(candidates, key=lambda c: c["score"])
print(f"\nMAP Winner: {winner['text']} (score={winner['score']:.3f})")
```

**Experiment**: Change Sentence A's language prior `p_w` from `0.10` to `0.35`. Which candidate wins now, and why?

---

## Part 2: Manual WER & CER Calculation

Before running any code, compute $S, D, I, N$, and $\mathrm{WER}$ **by hand** for these three pairs:
1. Reference: `"the cat sat"` | Hypothesis: `"the cat sat"`
2. Reference: `"the cat sat on mat"` | Hypothesis: `"the dog sat mat"`
3. Reference: `"hello world"` | Hypothesis: `"oh well hello there my world"` *(Hint: check whether WER exceeds 100%!)*

---

## Part 3 & 4: Evaluating Real Kashmiri Transcripts

Run this script using [`src/evaluation/metrics.py`](file:///home/musa/Kashmiri%20Project/src/evaluation/metrics.py) on real Kashmiri reference/prediction pairs sampled from our repository:

```python
#!/usr/bin/env python3
# Practical Lab 02 - Parts 3 & 4: Evaluating Real Kashmiri Transcripts
import sys
sys.path.insert(0, ".")
from src.evaluation.metrics import calculate_wer_and_cer

# Real reference & prediction pairs from dev_c_clean_e2201_temp108_predictions.jsonl
samples = [
    (
        "kac_001637 (Exact Match)",
        "مطلب",
        "مطلب",
    ),
    (
        "waaz_759ca717 (Insertions > 100% WER)",
        "تس اوس راوُن خوش کران",
        "بنٛد تۄہہ سہ آس لون خۄش کران",
    ),
    (
        "waaz_b1838a9f (Digits vs Spoken Number Words)",
        "دینا ناتھ اوس زامت 1908 مَنٛز تہِ مود 2006 مَنٛز",
        "دینہ ناتھ اوس زامت کنوہ شیتھ ٲٹھس منٛز تہٕ مود زٕ ساس شےٚ ہس منٛز",
    ),
]

for label, ref, hyp in samples:
    raw = calculate_wer_and_cer(ref, hyp, normalize=False)
    norm = calculate_wer_and_cer(ref, hyp, normalize=True)
    print(f"=== {label} ===")
    print(f"  REF: {ref}")
    print(f"  HYP: {hyp}")
    print(f"  Raw  WER: {raw['wer']*100:.2f}% | CER: {raw['cer']*100:.2f}%")
    print(f"  Norm WER: {norm['wer']*100:.2f}% | CER: {norm['cer']*100:.2f}%\n")
```

---

## Part 5: Meaning vs. Metric Reflection

Inspect the output for `waaz_b1838a9f` above:
1. Why is the WER so high (`90%`) even though a Kashmiri speaker reading both sentences understands the **exact same years (`1908` and `2006`) and meaning**?
2. How did `normalize=True` vs. `normalize=False` change the numbers?
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 02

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
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions: Lecture 02

## Solution to Problem 1
1. **Variable unaligned lengths**: Input duration and sample count vary continuously with speaking rate, and audio contains no explicit boundaries marking where each word begins or ends.
2. **Combinatorial output space**: Output $W$ is a variable-length sequence of words from a huge vocabulary, not a small fixed set of labels.
3. **Acoustic ambiguity & variability**: Different speakers/environments alter $X$ for the same $W$, and one ambiguous $X$ can match multiple plausible $W$.

---

## Solution to Problem 2
1. Unnormalized posterior scores:
   - Candidate 1: $0.60 \times 0.05 = \mathbf{0.030}$
   - Candidate 2: $0.45 \times 0.30 = \mathbf{0.135}$
   - Candidate 3: $0.15 \times 0.65 = \mathbf{0.0975}$
   **Winner**: **Candidate 2** (`0.135`).
2. Because $P(X)$ is identical for every candidate transcription of the same fixed audio recording $X$, dividing all candidates by the same positive constant $P(X)$ preserves their ranking.

---

## Solution to Problem 3
1. $N = 3$ reference words (`she`, `is`, `here`). Every reference word appears in the right order, so $S = 0$ and $D = 0$. The hypothesis adds 5 extra words (`oh`, `yes`, `actually`, `right`, `over`), so $I = 5$.
2. $\mathrm{WER} = \frac{0 + 0 + 5}{3} \times 100\% = \frac{5}{3} \times 100\% = \mathbf{166.67\%}$.
   It exceeds $100\%$ because insertions $I$ can grow without bound even while the denominator $N$ stays fixed at $3$.

---

## Solution to Problem 4
1. **Misleadingly high WER despite preserved meaning**: When the reference uses digits (`1908`) and the model writes spoken words (`nineteen oh eight`), every word mismatches even though the meaning is 100% preserved.
2. **Misleadingly low average WER**: A model can score 15% overall WER on a benchmark dominated by clean read speech while failing catastrophically (e.g., >50% WER) on spontaneous or accented speech.
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Concept Check Quiz: Lecture 02

## Question 1: Bayes' Theorem in ASR
In $\hat{W} = \arg\max_W P(X \mid W) P(W)$, why can $P(X)$ be dropped from the denominator?

- [ ] A) Because $P(X)$ is always equal to $1.0$.
- [ ] B) Because $P(X)$ depends only on the fixed audio signal $X$ and is constant across all candidate transcriptions $W$.
- [ ] C) Because acoustic likelihood $P(X \mid W)$ is always larger than $P(X)$.
- [ ] D) Because modern ASR systems never use probabilities.

---

## Question 2: Acoustic Likelihood vs. Language Prior
Suppose Candidate A has $P(X \mid W_A) = 0.80, P(W_A) = 0.05$ and Candidate B has $P(X \mid W_B) = 0.50, P(W_B) = 0.20$. Under MAP decoding, which candidate wins?

- [ ] A) Candidate A ($0.040$)
- [ ] B) Candidate B ($0.100$)
- [ ] C) Both tie
- [ ] D) Cannot be determined without knowing $P(X)$

---

## Question 3: MAP Decoding Loss
MAP decoding $\arg\max_W P(W \mid X)$ is mathematically optimal under which loss function?

- [ ] A) Zero-one sequence loss (exact full-sentence match)
- [ ] B) Word Error Rate (WER)
- [ ] C) Character Error Rate (CER)
- [ ] D) Signal-to-Noise Ratio

---

## Question 4: WER Bounds
If a reference transcript has $N = 4$ words and the ASR system outputs $S=1, D=0, I=4$ errors, what is the WER?

- [ ] A) $25\%$
- [ ] B) $100\%$
- [ ] C) $125\%$
- [ ] D) Impossible—WER cannot exceed $100\%$

---

## Question 5: Conceptual Pipeline
Which statement about the generic 8-stage ASR pipeline (`Audio Input` $\to$ `Final Transcription`) is most accurate?

- [ ] A) Every real ASR system must implement all 8 stages as separate software programs.
- [ ] B) It is a conceptual functional map; real architectures may combine, omit, or reorganize stages.
- [ ] C) Text Normalization always happens before Audio Input.
- [ ] D) Acoustic Modelling requires zero data.

---

## Answer Key & Explanations

1. **B** — $P(X)$ is constant for a fixed utterance $X$ when comparing candidate $W$'s.
2. **B** — $0.50 \times 0.20 = 0.100 > 0.80 \times 0.05 = 0.040$.
3. **A** — MAP maximizes the probability of getting the *entire sequence* exactly right (0-1 sequence loss).
4. **C** — $\frac{1 + 0 + 4}{4} \times 100\% = 125\%$; WER can exceed $100\%$ due to insertions.
5. **B** — Modern End-to-End models often combine representation, acoustic modelling, and sequence prediction into a single neural architecture.
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Connections: Lecture 02

## Selected Kashmiri ASR Evaluation Examples `[OBSERVED]`

Before presenting our full multi-benchmark evaluation tables in Module 10, inspect three real predictions from [`dev_c_clean_e2201_temp108_predictions.jsonl`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl) to see Lecture 02's concepts in action:

1. **Clean Exact Match (`kac_001637`)**:
   - Reference: `مطلب` | Prediction: `مطلب` | **WER: `0.0%`**
2. **WER Exceeding 100% (`waaz_759ca717-a9a4-4dfc-b515-6cd9221b82eb`)**:
   - Reference (5 words): `تس اوس راوُن خوش کران`
   - Prediction (6 words): `بنٛد تۄہہ سہ آس لون خۄش کران`
   - **WER: `120.0%`** — Real demonstration of insertions pushing WER above 100%.
3. **Meaning Preserved Despite High WER (`waaz_b1838a9f-98ce-4fbb-a4e1-3312e4988075`)**:
   - Reference: `دینا ناتھ اوس زامت 1908 مَنٛز تہِ مود 2006 مَنٛز`
   - Prediction: `دینہ ناتھ اوس زامت کنوہ شیتھ ٲٹھس منٛز تہٕ مود زٕ ساس شےٚ ہس منٛز`
   - **WER: `90.0%`** — The model faithfully transcribed the spoken Kashmiri year words (`1908`, `2006`), yet WER penalizes it heavily because the reference wrote numerals.

These concrete observations reinforce why **evaluation metrics must always be interpreted alongside normalization policies and qualitative error inspection**.
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# References & Further Reading: Lecture 02

1. **Bahl, L. R., Jelinek, F., & Mercer, R. L.** (1983). *A maximum likelihood approach to continuous speech recognition*. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-5(2), 179–190.
   - Classic formulation of speech recognition as Bayesian noisy-channel decoding ($P(X \mid W) P(W)$).
2. **Jurafsky, D., & Martin, J. H.** (2024). *Speech and Language Processing* (3rd ed. draft), ASR Evaluation (WER) & Overview.
3. **EduCasheer Repository Evaluation Code & Prediction Artifacts**:
   - [`src/evaluation/metrics.py`](file:///home/musa/Kashmiri%20Project/src/evaluation/metrics.py) — Standardized WER/CER evaluator.
   - [`kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl) — Real Kashmiri reference/prediction pairs.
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
    print(f"Building Module 01, Lecture 02 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        text = content.strip() + "\n"
        file_path.write_text(text, encoding="utf-8")
        lines = len(text.splitlines())
        total_lines += lines
        print(f"  [+] Wrote {filename:28s} ({lines:4d} lines)")
    print(f"\nCompleted Lecture 02! Total lines: {total_lines}")


if __name__ == "__main__":
    main()
