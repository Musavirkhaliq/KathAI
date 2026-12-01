# Concept Check Quiz: Lecture 01

## Question 1: Speech vs. Text
Why is converting an audio recording into written text inherently lossy?

- [ ] A) Because audio files cannot store punctuation symbols directly in WAV headers.
- [ ] B) Because written text discards speaker identity, emotion, prosody, timing, and environmental cues present in the acoustic signal.
- [ ] C) Because computers can only read text files one character per second.
- [ ] D) Because all spoken languages have fewer words than written languages.

---

## Question 2: Speech AI Task Taxonomy
Which speech technology has the objective of identifying *which time segments* of an audio recording contain speech versus silence or background noise?

- [ ] A) Text-to-Speech (TTS)
- [ ] B) Speaker Verification
- [ ] C) Voice Activity Detection (VAD)
- [ ] D) Speech Translation

---

## Question 3: Observing Speech Variability
When a speaker pronounces the phrase *"did you"* rapidly inside a sentence so it sounds like *"didja"*, which phenomenon is primarily demonstrated?

- [ ] A) Channel variability
- [ ] B) Coarticulation
- [ ] C) Code-switching
- [ ] D) Stereo downmixing

---

## Question 4: First Computational View
A mono audio file has $N = 48,000$ samples and a sampling rate of $f_s = 16,000 \text{ Hz}$. What is its duration?

- [ ] A) $0.33 \text{ seconds}$
- [ ] B) $3.00 \text{ seconds}$
- [ ] C) $4.80 \text{ seconds}$
- [ ] D) $16.00 \text{ seconds}$

---

## Question 5: Scientific Discipline
When listening to Kashmiri recordings for the first time in Lecture 01, which statement reflects sound scientific practice?

- [ ] A) Immediately conclude that central vowels caused 80% of all errors in every ASR model.
- [ ] B) Document observable differences in clarity, pacing, noise, and unfamiliar sounds as hypotheses to be tested with controlled evidence later.
- [ ] C) Discard noisy or spontaneous recordings because real-world ASR should only be tested on studio speech.
- [ ] D) Assume Kashmiri behaves identically to Urdu because both can be written in Perso-Arabic script.

---

## Answer Key & Explanations

1. **B** — Speech simultaneously encodes linguistic, speaker, emotional, acoustic, environmental, and contextual information; text retains only the linguistic words. *(A is irrelevant; C and D are false.)*
2. **C** — Voice Activity Detection (VAD) segments audio into speech vs. non-speech regions. *(TTS synthesizes speech; Speaker Verification identifies speakers; Speech Translation translates languages.)*
3. **B** — Coarticulation is the overlapping and blending of neighboring articulatory gestures in connected speech. *(Channel variability involves mics/rooms; code-switching mixes languages; stereo downmixing is a digital operation.)*
4. **B** — $T_{\text{dur}} = N / f_s = 48,000 / 16,000 = 3.00 \text{ seconds}$. *(A inverts the ratio; C and D miscompute.)*
5. **B** — Observations generate hypotheses; causal claims about ASR failures require controlled experiments and verified evidence. *(A, C, and D violate scientific methodology.)*
