# Practical Lab 02: Building Our First ASR Evaluator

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
