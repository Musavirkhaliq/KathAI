# Practical Lab 03: Investigating Our First Research Results

## Strict Experimental Hygiene Rule
**NEVER use the sealed final test set (`stage22b_final_test`) for repeated classroom demonstrations, debugging, or parameter tuning.** Use only a small, designated classroom subset (e.g., 5–10 samples from a development partition).

---

## Objectives
1. Inspect a few real predictions from [`dev_c_clean_e2201_temp108_predictions.jsonl`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl).
2. Run controlled inference (or load saved predictions) on 5 classroom utterances, compute WER/CER, and compare greedy vs. KenLM outputs.
3. Record structured observations and `[HYPOTHESIS]` notes in [`RESEARCH_LOG.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/RESEARCH_LOG.md).

---

## Classroom Inspection Script

```python
#!/usr/bin/env python3
# Practical Lab 03: Inspecting Classroom Subset Predictions & Error Patterns
import json
from pathlib import Path
import sys
sys.path.insert(0, ".")
from src.evaluation.metrics import calculate_wer_and_cer

pred_file = Path("kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl")

rows = []
with pred_file.open("r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("ref_text") and d["ref_text"] != "<unintelligible>":
            rows.append(d)
        if len(rows) >= 8:
            break

for r in rows:
    metrics = calculate_wer_and_cer(r["ref_text"], r["kenlm_text"], normalize=True)
    print(f"ID: {r['sample_id']} | Source: {r['source']} | Dur: {r['duration']}s")
    print(f"  REF   : {r['ref_text']}")
    print(f"  GREEDY: {r['greedy_text']}")
    print(f"  KENLM : {r['kenlm_text']}")
    print(f"  Norm WER: {metrics['wer']*100:.1f}% | Norm CER: {metrics['cer']*100:.1f}%\n")
```
