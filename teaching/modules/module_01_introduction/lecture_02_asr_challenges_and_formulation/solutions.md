# Solutions: Lecture 02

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
