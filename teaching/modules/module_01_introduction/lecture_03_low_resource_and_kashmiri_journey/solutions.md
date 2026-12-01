# Solutions: Lecture 03

## Solution to Problem 1
Low-resource status reflects computational/linguistic infrastructure, not speaker population: (1) limited cleanly transcribed multi-domain speech, (2) absence of a standardized machine-readable pronunciation dictionary, (3) non-standardized Perso-Arabic orthography/diacritic omission, and (4) scarce clean Kashmiri text corpora and standardized disjoint benchmarks.

## Solution to Problem 2
1. **Different test partitions**: Early `val.jsonl`, `val_eligible_6728.jsonl` (`6,728` utterances), and sealed `stage22b_final_test` (`5,923` utterances) contain different utterances and domains.
2. **In-domain data overlap**: `IndicConformer` included `IndicVoices` in pretraining/fine-tuning, giving an in-domain advantage on `IndicVoices` subsets (`15.05%`) while scoring `66.58%` on literary `openslr_slr122`.
3. **Different architectures & normalization**: Comparing RNN-T, AED, and CTC+KenLM across inconsistent normalization settings violates controlled comparison.

## Solution to Problem 3
High overall WER only establishes **poor overall performance**, not the **specific cause**. Many factors could contribute (unseen vocabulary, script mismatch, acoustic domain shift, speaking rate, or missing phonemes). Establishing central vowels as a primary cause requires phoneme/character-level confusion analysis isolating central-vowel words vs. non-central-vowel words under controlled conditions.

## Solution to Problem 4
*(Evaluated via completion of all 8 template fields: Research Problem, Motivation, Existing Limitations, Proposed Approach, Dataset, Evaluation Methodology, Main Findings, Remaining Questions.)*
