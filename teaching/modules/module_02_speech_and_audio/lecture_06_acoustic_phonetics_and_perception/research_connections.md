# Research Activity 02 — Investigating the Acoustic Characteristics of Kashmiri Speech

## 1. Two-Level Investigation Design

### Level 1 — Compulsory Educational Investigation (Individual Competence)
Every student selects a small verified subset of Kashmiri recordings (excluding non-Kashmiri Arabic recitations) and produces:
- Annotated waveform identifying **voiced vs. unvoiced** regions
- **Pitch contour** and $F_0$ estimates (`N/A` on unvoiced segments)
- Timestamped **vowel annotations** and **duration table**
- **$F_1, F_2$ estimates** and a preliminary **$(F_1, F_2)$ vowel-space figure**
- Short **speaker variability** observation report

### Level 2 — Collaborative Scientific Investigation (Team Research)
Consolidate verified student measurements into a shared, systematically designed study addressing:
> **Provisional Research Question**: *Which acoustic characteristics of Kashmiri speech are associated with systematic recognition errors in multilingual and Kashmiri-specific ASR models?*

Target investigations: central vowel $(F_1, F_2)$ distributions, short vs. long duration contrasts, palatalization trajectories, speaker-dependent variation, read vs. spontaneous speech differences, and acoustic properties vs. ASR error patterns. *(Note: Sample size and statistical design depend on the research question—5–10 segments are an educational pilot, not sufficient for broad language-level claims!)*

---

## 2. Standard 16-Field Acoustic Measurement Protocol

Every consolidated observation row must record:
`sample_id`, `speaker_id`, `dataset_source`, `transcript`, `phoneme_label`, `start_time`, `end_time`, `duration_ms`, `f0_hz`, `f1_hz`, `f2_hz`, `measurement_method`, `analysis_parameters`, `quality_flag`, `reviewer`, `observations`.
- Use consistent measurement points (e.g., **vowel midpoint**) for steady vowels, and **trajectories** for dynamic phenomena like palatalization.
- Never record `f0_hz = 0` for unvoiced regions—mark `null / N/A`.

---

## 3. Module 02 Manuscript Contribution (Provisional Section 3.1)

```
3. Kashmiri Linguistic and Acoustic Background
   3.1 Acoustic Characteristics of Kashmiri Speech
       3.1.1 Vowel System and Central Vowels
       3.1.2 Vowel Duration and Temporal Contrasts
       3.1.3 Palatalization and Consonantal Characteristics
       3.1.4 Acoustic and Speaker Variability
       3.1.5 Implications for Speech Recognition
```

**Proposed Figures** *(include in final manuscript ONLY if verified evidence supports them)*:
- `Figure 1`: Kashmiri vowel-space distribution
- `Figure 2`: Short vs. long vowel duration distributions
- `Figure 3`: Representative palatalization-related formant trajectories
- `Figure 4`: Speaker-dependent acoustic variation
- `Figure 5`: Acoustic characteristics of representative ASR confusions
