# Lecture 06: Acoustic Phonetics, Human Hearing and Speech Perception

**Central Question**: *How is linguistic information encoded in acoustic properties, and how do humans recognise speech despite substantial variability?*

---

## Part 1 — Fundamental Frequency, Pitch and Prosody `[THEORY]`

In Lecture 05, we defined fundamental frequency $F_0 = 1/T_0$ as the physical rate at which the vocal folds open and close. We must carefully separate **physical measurement** from **perceptual experience**:
- **Fundamental frequency ($F_0$)**: A measurable physical rate in Hertz ($\text{Hz}$).
- **Pitch**: The human auditory *perception* of how high or low a sound is on a musical scale. Pitch generally rises with $F_0$, but is also shaped by harmonic structure and loudness.

### Beyond Speaker Identity: Linguistic & Prosodic Roles of $F_0$
Over time, $F_0$ traces a **pitch contour** across an utterance, combining with timing and intensity to create **prosody**:
- **Intonation**: Sentence-level pitch patterns distinguishing statements from questions or signaling turn-taking.
- **Stress & Emphasis**: Highlighting prominent syllables or focused words.
- **Rhythm & Speaking Rate**: Temporal pacing, syllable timing, and pauses.
- **Speaker-Dependent & Emotional Variability**: Vocal fold size differences across speakers plus emotional arousal (excitement, anger, sadness).

> **Important Linguistic Note**: Do **not** assume $F_0$ carries only speaker or emotional information! Even in languages without lexical tone (such as Kashmiri), pitch contours contribute directly to emphasis, phrasing, and sentence interpretation—and Kashmiri metrical/linguistic research explicitly discusses pitch and duration in relation to stress (Munshi, 2012).

---

## Part 2 — Harmonics, Resonances and Formants `[THEORY]`

One of the most important distinctions in all of speech science separates **source harmonics** from **vocal tract formants**:

| Concept | Physical / Perceptual Meaning |
| :--- | :--- |
| **Fundamental frequency ($F_0$)** | Repetition rate of periodic vocal fold excitation |
| **Harmonics ($f_k = k F_0$)** | Discrete frequency components produced by the source at integer multiples of $F_0$ |
| **Resonances** | Natural frequencies at which the vocal tract air column vibrates most strongly |
| **Formants ($F_1, F_2, F_3$)** | Resonance-related concentrations of acoustic energy shaped by the vocal tract filter |
| **Timbre** | Perceptual sound quality influenced by overall spectral and harmonic structure |

For a periodic glottal source with fundamental $F_0$, harmonics sit strictly at:

$$f_k = k F_0 \qquad (k = 1, 2, 3, \dots)$$

When this harmonic ladder passes through the vocal tract filter $H(f)$, harmonics near a vocal tract resonance are amplified, while harmonics between resonances are attenuated. **Formants are the peaks of that spectral envelope—not individual harmonics!**

### Essential Experiments (Partly Independent Control)
1. **Same vowel, different $F_0$**: A speaker sings `/aː/` on a low note ($F_0 = 110\text{ Hz}$) and a high note ($F_0 = 220\text{ Hz}$). Harmonic spacing doubles, yet the formant envelope peaks ($F_1, F_2$) remain in roughly the same region—so listeners hear the **same vowel** at two pitches.
2. **Different vowels, same $F_0$**: A speaker holds a steady pitch ($F_0 = 130\text{ Hz}$) while moving the tongue from `/iː/` to `/aː/` to `/uː/`. Harmonic positions $k F_0$ stay fixed, while formant peaks shift dramatically—so listeners hear **different vowels** at the same pitch.
3. **Speaker-dependent variation**: Two speakers with different vocal tract lengths (e.g., an adult male vs. a child) produce the *same vowel category* using **different absolute formant frequencies**—meaning ASR cannot rely on rigid universal $(F_1, F_2)$ cutoffs!

---

## Part 3 — Acoustic Characteristics of Vowels `[THEORY]`

Vowels are commonly visualized in the two-dimensional **$(F_1, F_2)$ vowel space**, which shows useful *general* articulatory tendencies (not exact one-to-one rules):

| Acoustic Characteristic | General Articulatory Relationship |
| :--- | :--- |
| **Lower $F_1$** | Higher tongue position (e.g., `/i, u, ɨ/`) |
| **Higher $F_1$** | Lower / more open tongue position (e.g., `/a/`) |
| **Higher $F_2$** | Generally more fronted articulation (e.g., `/i, e/`) |
| **Lower $F_2$** | Generally more backed or lip-rounded articulation (e.g., `/u, o/`) |

### Why Real Vowel Acoustics Are Complex
- **Vowel Duration**: Short vs. long vowel pairs differ substantially in duration.
- **Formant Trajectories**: Real vowels inside words rarely sit still—$F_1$ and $F_2$ curve smoothly as articulators enter from and exit toward neighboring consonants (**coarticulation**).
- **Vowel Reduction**: Unstressed or rapid conversational vowels drift toward the center of $(F_1, F_2)$ space.
- **Speaker Variation & Acoustic Overlap**: Because vocal tract length shifts all formants, one speaker's `/e/` can overlap physically in $(F_1, F_2)$ Hz with another speaker's `/i/` or central vowel!

---

## Part 4 — Acoustic Characteristics of Consonants `[THEORY]`

Speech recognition must distinguish far more than vowels. Consonants are encoded through rich temporal and spectral cues (inspected visually via waveforms and precomputed frequency plots here; spectrogram computation math is deferred to Module 03):

| Acoustic Cue | Speech Phenomenon |
| :--- | :--- |
| **Voice Onset Time (VOT)** | Time interval between stop consonant burst release and onset of periodic voicing (distinguishes voiced, voiceless unaspirated, and voiceless aspirated stops) |
| **Burst energy** | Brief, sharp transient spike marking stop consonant release (`/p, t, k/`) |
| **Turbulent noise** | Sustained high-frequency aperiodic energy during frication (`/s, ʃ, f/`) |
| **Formant transitions** | Rapid bending of neighboring vowel $F_1, F_2$ into/out of consonant place of articulation |
| **Periodic excitation** | Low-frequency voicing bar present during voiced consonants (`/b, d, z/`) |
| **Resonances & antiresonances** | Nasal murmur and spectral zeros created when the nasal cavity couples (`/m, n/`) |
| **Closure duration** | Silent or low-energy gap preceding a stop or affricate release |
| **Duration & energy patterns** | Distinguishes affricates (burst + frication) and aspirated stops from plain stops |

---

## Part 5 — Human Hearing and Speech Perception `[THEORY]`

We have traced how speech is produced and how it travels—now: **how do humans perceive and recognize it?**

```
  [Acoustic Pressure Waves] ──► [Outer Ear] ──► [Middle Ear] ──► [Cochlea]
                                                                      │
  [Linguistic Understanding] ◄── [Speech Perception] ◄── [Auditory Processing] ◄── [Auditory Nerve]
```

### Key Auditory & Perceptual Mechanisms
1. **Auditory System & Cochlear Frequency Selectivity**: The outer ear funnels waves to the eardrum; middle-ear bones match acoustic impedance into the fluid-filled **cochlea**, where the basilar membrane acts as a biological frequency analyzer—with finer resolution at lower frequencies than high frequencies (motivating the **Mel scale** in Module 03!).
2. **Hearing Sensitivity & Auditory Masking**: Human hearing is most sensitive around $1\text{–}4\text{ kHz}$; loud sounds at one frequency can **mask** quieter neighboring sounds.
3. **Pitch & Loudness Perception**: Non-linear mappings from physical $F_0$ and pressure to perceived pitch and loudness.
4. **Categorical Perception**: When listeners hear synthetic sounds morphed gradually along a continuum (e.g., changing VOT or $(F_1, F_2)$ between two vowel categories), perception jumps sharply across category boundaries rather than varying smoothly.
5. **Speaker Normalization & Context-Dependent Perception**: Listeners rapidly adapt to a talker's vocal tract size and use surrounding words/expectations to recover **partially obscured or noisy speech** (phonemic restoration).

### Five Human Speech Recognition Demonstrations

| Classroom Demonstration | Scientific Question It Raises |
| :--- | :--- |
| Same vowel spoken by adult male, female, and child | How do humans recognize invariant linguistic categories despite shifted formants? |
| Sentence presented with background noise | How does perception remain robust under masking? |
| Ambiguous word presented alone vs. inside a sentence | How does linguistic context reshape what we hear? |
| Synthetic sounds morphed between two vowel categories | How do listeners carve continuous acoustic space into discrete categories? |
| Partially obscured speech (brief cough/noise gap) | How does the brain reconstruct missing acoustic information? |

---

## Part 6 — Kashmiri Acoustic Phonetics Investigation `[OBSERVED]` / `[HYPOTHESIS]`

Applying Module 02 directly to real Kashmiri recordings (`indicvoices_kashmiri/`, `bolbosh/`, WAAZ, and verified Kashmiri segments—**never** mixing unverified Arabic recitation from `quran_kashmiri/arabic_recitation_only/` with Kashmiri speech!):

| Research Investigation | Target Acoustic Measurements |
| :--- | :--- |
| **Central vowel distinctions** | $(F_1, F_2)$ distributions across central vs. front/back vowels |
| **Short vs. long vowels** | Segment duration distributions ($\text{ms}$) |
| **Palatalized consonants** | Dynamic $F_2$ formant trajectories into/out of consonants |
| **Aspirated consonants** | Voice Onset Time (VOT) and post-burst aspiration noise |
| **Speaker variability** | Cross-speaker $F_0$ and $(F_1, F_2)$ spread |
| **Read vs. spontaneous speech** | Duration, pause structure, vowel reduction, and articulation variability |
| **Potential phonetic confusions** | Examining whether acoustically overlapping sounds correspond to ASR error patterns |

> **Epistemic Discipline**: Explicitly separate **published linguistic facts**, **classroom acoustic measurements (`[OBSERVED]`)**, **observed ASR errors**, and **hypotheses (`[HYPOTHESIS]`)** about their relationship. Five to ten classroom segments teach measurement technique, while broader scientific claims require sufficient speakers, repeated observations, reliable labels, and statistical tests.

---

## Closing Question (Bridge to Module 03)

We now understand how human speech is physically produced, how linguistic cues live inside acoustic waves, and how human ears perceive them. **How can a computer capture these continuous properties digitally, represent them mathematically, and extract useful acoustic features—without corrupting them?**

This leads directly into **Module 03: Digital Speech and Signal Processing**.
