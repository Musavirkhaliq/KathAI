# Code Walkthrough: Inspecting the Repository's ASR Evaluator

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
