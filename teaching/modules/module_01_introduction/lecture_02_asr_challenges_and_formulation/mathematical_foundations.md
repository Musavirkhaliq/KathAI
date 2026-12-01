# Mathematical Foundations: Lecture 02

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
