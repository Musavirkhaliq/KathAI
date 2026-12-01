# Concept Check Quiz: Lecture 02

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
