# Concept Check Quiz: Lecture 03

## Question 1: Low-Resource Definition
What primarily determines whether a language is "low-resource" for ASR?
- [ ] A) Whether the language has fewer than 10,000 speakers.
- [ ] B) The availability and suitability of transcribed/unlabelled speech, text corpora, lexicons, consistent orthography, benchmarks, and compute.
- [ ] C) Whether the language uses a right-to-left script.
- [ ] D) Whether the language has vowels.

## Question 2: Comparing Reported WERs
Why should `E22-01` (`24.12%` on `dev_assessment`), `E22-01` (`28.99%` on `stage22b_final_test`), and `B-02C` (`51.80%` on `dev_b_waaz_val`) never be merged as if measured on identical conditions?
- [ ] A) They use different evaluation partitions, domains (clean vs. sealed vs. spontaneous WAAZ), and in `24.12%` a different calibrated decoder setting.
- [ ] B) Because WER cannot be computed on development sets.
- [ ] C) Because `28.99%` is a CER score, not WER.
- [ ] D) Because `E22-01` is a text-to-speech model.

## Question 3: Epistemic Rigor
Which statement properly distinguishes observation from causal proof?
- [ ] A) "The model scored 84% WER, therefore central vowels caused every error."
- [ ] B) "The model scored 84% WER and exhibited repetitive outputs; isolating the cause requires controlled error analysis."
- [ ] C) "Any model scoring over 50% WER must have a broken audio loader."
- [ ] D) "Because Stage 01 had 141.61 raw hours, all 141.61 hours are clean training data."

## Question 4: Evaluation Hygiene
Why must we **never** use the sealed final test set (`stage22b_final_test`) for repeated classroom demos and hyperparameter tuning?
- [ ] A) It would corrupt the `.wav` files on disk.
- [ ] B) Repeatedly inspecting or tuning on the sealed test set leaks test information and invalidates unbiased generalization measurement.
- [ ] C) Python cannot read files with 5,923 utterances.
- [ ] D) Test sets have no reference transcripts.

## Question 5: Project Positioning
How is the EduCasheer Kashmiri ASR project best categorized?
- [ ] A) Wrapping an existing commercial speech API.
- [ ] B) Blindly fine-tuning a model without auditing data or benchmarks.
- [ ] C) Developing a reliable, scientifically audited low-resource ASR research system atop transparent existing architectures.
- [ ] D) Building only a pronunciation dictionary without audio.

## Answer Key
1. **B** | 2. **A** | 3. **B** | 4. **B** | 5. **C**
