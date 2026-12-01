# Instructor Delivery Script: Lecture 01 (Understanding Human Speech, Language and Communication)

## Pedagogical Philosophy for Day 1

Today's goal is **curiosity and scientific intuition**, not technical intimidation.
Do **not** write wave equations, Fourier integrals, neural network diagrams, or CTC loss formulas on the board. Every time a student asks *"How does the computer actually detect those frequencies?"* or *"How does the model learn?"*, smile and say: *"That is the exact question that will drive Module 03 / Module 07!"*

**Duration**: 90 Minutes

---

## Master Timetable (90 Minutes)

```
00:00 - 00:15 | Part 1: Human Communication Chain & Scientific Dimensions of Speech
00:15 - 00:30 | Part 2: What Speech Contains & Speech AI Task Taxonomy
00:30 - 00:50 | Part 3: Live Classroom Demonstrations — Why Speech Is Hard
00:50 - 01:10 | Part 4: Listening to Real Kashmiri Speech Across Domains
01:10 - 01:25 | Part 5: First Computational View (Waveforms as Numbers)
01:25 - 01:30 | Lab 01 Briefing & Closing Bridge to Lecture 02
```

---

## Minute-by-Minute Delivery Guide

### 00:00 - 00:15 | Part 1: Human Communication First
- **Opening Hook**: Walk in and ask two students to briefly greet each other from across the room. Ask the class: *"What physically traveled between them?"*
- **Board Diagram**: Draw the 7-step communication chain vertically on the center board (`Thought` $\to$ `Linguistic Formulation` $\to$ `Speech Production` $\to$ `Acoustic Signal` $\to$ `Human Hearing` $\to$ `Speech Perception` $\to$ `Language Understanding`).
- **Key Contrast**: Play 5 seconds of a language none of the students speak. Ask: *"Did you hear it clearly? Yes. Did you understand it? No."* Use this to cleanly separate **hearing** from **understanding**, and **speech** from **text**.

### 00:15 - 00:30 | Part 2: Everything Inside a Single Utterance
- **Demonstration**: Speak the same short sentence three ways—calmly, urgently, and sarcastically.
- **Discussion**: Ask students what changed even though the words stayed identical. Build the 6-row table on the board (`Linguistic`, `Speaker`, `Emotional`, `Acoustic`, `Environmental`, `Contextual`).
- **Taxonomy**: Briefly contrast ASR with TTS, Speaker Recognition, Speech Translation, Enhancement, Emotion Recognition, and VAD. Emphasize: *"What is noise for ASR (emotion, room echo, speaker voice) is the primary signal for other speech tasks."*

### 00:30 - 00:50 | Part 3: Live Demonstrations — Why Speech Is Hard
- Run quick, energetic 30-second classroom demos:
  1. **Speaker variability**: Two students read the same Kashmiri phrase.
  2. **Speaking rate**: One student reads it slowly, then rapidly.
  3. **Coarticulation**: Compare isolated words vs. connected natural speech (*"did you"* $\to$ *"didja"*).
  4. **Acoustic ambiguity**: *"recognize speech"* vs. *"wreck a nice beach"*—ask students why context resolves it.
  5. **Noise & Channel**: Tap the desk or step away from the mic; contrast phone mic vs. laptop mic.
  6. **Dialect & Code-switching**: Ask students for natural Kashmiri sentences that mix Urdu or English words.

### 00:50 - 01:10 | Part 4: First Encounter With Kashmiri Speech
- Play 3–4 short clips from `kashmiri_dataset/processed/audio/` (clean read speech, Bolbosh archival audio, and spontaneous speech).
- Have students try to transcribe a few seconds by ear! Ask:
  - *"Which clip was easiest to transcribe, and why?"*
  - *"Did you hear any vowels or consonant releases that don't exist in Urdu or English?"*
- **Guardrail**: Remind students that we are only *observing* right now—we never jump to unproven claims about what caused model failures before measuring them.

### 01:10 - 01:25 | Part 5: First Computational View
- Open Python/terminal and plot a single Kashmiri `.wav` waveform.
- Point to the axes: time/sample index on the x-axis, amplitude on the y-axis.
- Explain intuitively: duration, sample count, sampling rate (`16,000` numbers per second), mono vs. stereo, `.wav` vs. `.mp3`.

### 01:25 - 01:30 | Lab Briefing & Closing Question
- Introduce **Practical Lab 01**: students will record their own voices under 5 conditions and compare them with existing Kashmiri corpus files.
- **Closing Question**: *"Two recordings of the exact same sentence look completely different as arrays of numbers, yet you recognized both effortlessly. How can we turn that ability into a mathematical problem?"* $\to$ **Lecture 02**.
