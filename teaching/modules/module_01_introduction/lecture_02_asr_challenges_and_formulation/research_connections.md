# Research Connections: Lecture 02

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
