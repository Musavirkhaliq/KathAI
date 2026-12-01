# References & Further Reading: Lecture 02

1. **Bahl, L. R., Jelinek, F., & Mercer, R. L.** (1983). *A maximum likelihood approach to continuous speech recognition*. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-5(2), 179–190.
   - Classic formulation of speech recognition as Bayesian noisy-channel decoding ($P(X \mid W) P(W)$).
2. **Jurafsky, D., & Martin, J. H.** (2024). *Speech and Language Processing* (3rd ed. draft), ASR Evaluation (WER) & Overview.
3. **EduCasheer Repository Evaluation Code & Prediction Artifacts**:
   - [`src/evaluation/metrics.py`](file:///home/musa/Kashmiri%20Project/src/evaluation/metrics.py) — Standardized WER/CER evaluator.
   - [`kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl`](file:///home/musa/Kashmiri%20Project/kashmiri_dataset/experiments/stage23_acoustic_lm_interaction/evaluation/dev_c_clean_e2201_temp108_predictions.jsonl) — Real Kashmiri reference/prediction pairs.
