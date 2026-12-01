# Lecture 02: Automatic Speech Recognition — Challenges and Mathematical Formulation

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
