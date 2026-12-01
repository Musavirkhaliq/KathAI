#!/usr/bin/env python3
"""
Builder Script for Module 01, Lecture 01:
"Understanding Human Speech, Language and Communication"

Generates all 11 standard documents in:
teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/

Strictly adheres to the Module 01 Prerequisite Boundary:
- Begins with human communication rather than computers.
- Introduces speech variability, Kashmiri listening examples, and first computational view of audio.
- Explicitly avoids wave equations, Fourier/STFT, neural networks, HMMs/CTC, and beam search math.
- Applies epistemic tags ([THEORY], [DEDUCTION], [OBSERVED], [DECISION], [HYPOTHESIS]).
"""

from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
LECTURE_DIR = BASE_DIR / "teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication"

# ---------------------------------------------------------------------------
# 1. README.md
# ---------------------------------------------------------------------------
README_CONTENT = r"""# Lecture 01: Understanding Human Speech, Language and Communication

**Module**: 01 — Understanding Speech and Our Research Problem  
**Central Question**: *What happens when one human speaks and another human understands?*  
**Prerequisite Boundary**: Elementary mathematics, basic probability, and introductory Python. No wave equations, Fourier transforms, neural networks, or CTC mathematics are introduced here.

---

## Lecture Overview

Before we write a single line of speech recognition code or train a model, we must understand the phenomenon we are trying to model: **human speech**.

This lecture begins with human communication rather than computers. We trace the complete chain from a speaker's internal thought to a listener's understanding, separate speech from text, hearing from understanding, and explore how a single spoken utterance simultaneously encodes linguistic content, speaker identity, emotion, and environmental context.

Students then encounter real **Kashmiri speech recordings** from our research corpus—listening to clean read speech, broadcast archives, and spontaneous religious/conversational speech—before taking their very first computational look at a speech waveform as a sequence of numbers.

---

## Learning Objectives

By the end of this lecture, students will be able to:
1. Trace the 7-stage human speech communication chain from **thought/intention** to **language understanding**.
2. Distinguish clearly between **speech**, **language**, **text**, **meaning**, **hearing**, and **understanding**.
3. Identify the multiple layers of information encoded in a single speech signal and contrast **Automatic Speech Recognition (ASR)** with related speech tasks (TTS, Speaker Recognition, Speech Translation, Enhancement, Emotion Recognition, and VAD).
4. Observe and categorize the primary sources of speech variability (**speaker**, **rate**, **coarticulation**, **acoustic ambiguity**, **noise**, **channel**, **dialect**, and **code-switching**) through live listening and classroom demonstrations.
5. Load, play, and inspect a real speech recording in Python using basic numerical quantities: **duration**, **sample count**, **sampling rate**, **mono/stereo channels**, and **amplitude**.
6. Formulate initial scientific observations about variability in Kashmiri speech corpora for **Section 1** of the collaborative research manuscript.

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/lecture_notes.md) | Complete reading chapter covering Parts 1–5, Kashmiri listening observations, and the closing bridge to Lecture 02. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/instructor_script.md) | 90-minute classroom delivery plan with live speaker/rate/noise demonstrations and listening cues. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/mathematical_foundations.md) | Elementary quantitative foundations of digital audio arrays: indexing, duration, sampling rate arithmetic, RMS loudness, and byte storage. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/code_walkthrough.md) | Minimal, beginner-friendly Python walkthrough for loading, inspecting, and plotting a real Kashmiri WAV file. |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/practical_lab.md) | **Practical Lab 01**: Record your own voice under 5 conditions and compare waveforms/metadata against real Kashmiri corpus recordings. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/exercises.md) | Analytical and observational exercises on speech dimensions, task taxonomy, variability, and waveform arithmetic. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/solutions.md) | Complete worked solutions and explanation notes. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/quiz.md) | 5 conceptual check questions with answer key and distractor explanations. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/research_connections.md) | Observation task connecting real Kashmiri corpus variability to Section 1 of the collaborative paper. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/references.md) | Accessible foundational readings on human speech communication and acoustic phonetics. |
"""

# ---------------------------------------------------------------------------
# 2. lecture_notes.md
# ---------------------------------------------------------------------------
LECTURE_NOTES_CONTENT = r"""# Lecture 01: Understanding Human Speech, Language and Communication

**Central Question**: *What happens when one human speaks and another human understands?*

---

## Part 1 — Speech as a Scientific Phenomenon

When two people talk in a quiet room, the exchange feels effortless. Yet beneath that everyday experience lies one of the most intricate transformations in nature: converting an abstract thought inside one brain into an identical or closely related thought inside another brain, using nothing more than tiny, rapid fluctuations in air pressure.

### 1.1 The Complete Human Communication Chain `[THEORY]`

We can trace human spoken communication as a seven-stage chain:

```
  [1. Thought or Intention]          (Speaker decides what to communicate)
             │
             ▼
  [2. Linguistic Formulation]        (Words, grammar, and sound plan selected)
             │
             ▼
  [3. Speech Production]             (Lungs, vocal folds, tongue, lips move)
             │
             ▼
  [4. Acoustic Signal]               (Air pressure fluctuations travel through air)
             │
             ▼
  [5. Human Hearing]                 (Eardrum and inner ear detect vibrations)
             │
             ▼
  [6. Speech Perception]             (Brain groups sounds into words and cues)
             │
             ▼
  [7. Language Understanding]        (Listener recovers meaning and intent)
```

Notice something remarkable about stage 4 (**the acoustic signal**): **there is no text anywhere in the air**. There are no spaces between words, no punctuation marks, and no spelling rules floating between the speaker and the listener. There is only a continuous stream of sound pressure variations over time.

### 1.2 Seven Scientific Dimensions of Speech `[THEORY]`

Because speech bridges mind, body, physics, and computation, no single academic discipline owns it. Studying speech scientifically requires seven complementary perspectives:

| Dimension | What We Study |
| :--- | :--- |
| **Biological** | How the lungs, larynx (vocal folds), pharynx, tongue, jaw, and lips coordinate to produce sound. |
| **Physical** | How mechanical pressure disturbances travel through air (or another medium) from speaker to listener. |
| **Acoustic** | How phonetic and paralinguistic information is carried inside the physical properties of sound. |
| **Linguistic** | How continuous sounds map onto discrete units—phonemes, syllables, words, grammar, and meaning. |
| **Cognitive** | How the human auditory system and brain segment, disambiguate, and interpret noisy, variable speech. |
| **Communicative** | How speech conveys not just literal words, but also emotion, emphasis, sarcasm, politeness, and speaker intent. |
| **Computational** | How machines can capture, represent, model, and recognize speech automatically from numerical signals. |

### 1.3 Crucial Distinctions: Speech, Language, Text, Meaning, Hearing, and Understanding

In everyday life we treat these words as interchangeable. In speech science, confusing them leads to fundamental mistakes:

- **Hearing vs. Understanding**: If you listen to a clear recording of a language you do not speak, your ears **hear** every sound accurately—your auditory system captures the acoustic signal cleanly—yet you do not **understand** a single word. Hearing is sensory detection; understanding requires linguistic knowledge and context.
- **Speech vs. Language**: **Language** is an abstract symbolic system (vocabulary, grammar, meaning) that can be expressed through writing, sign language, or speech. **Speech** is the oral, acoustic medium through which spoken language is realized.
- **Speech vs. Text**: **Text** is a discrete, standardized visual representation of language (characters, spaces, punctuation). **Speech** is continuous, unsegmented, and full of acoustic cues (tone, hesitation, emphasis) that text throws away.
- **Text vs. Meaning**: Two identical written sentences (*"You're going now."* vs. *"You're going now?"*) can mean completely opposite things depending on spoken pitch contour and stress.

---

## Part 2 — What Information Does Speech Contain?

Consider a single short sentence spoken aloud: *"Did you finish the work?"*  
If three different people say it—or if the same person says it calmly, angrily, or from across a noisy street—the written transcript is identical every time. Yet the acoustic signal changes dramatically because **speech encodes far more than words** `[THEORY]`:

| Information Layer | What It Captures | Everyday Example |
| :--- | :--- | :--- |
| **Linguistic content** | *What* words were spoken | `"Did you finish the work?"` |
| **Speaker information** | *Who* is speaking | Adult vs. child, vocal timbre, habitual pitch, regional accent |
| **Emotional & attitudinal cues** | *How* it was said | Calm curiosity, frustration, urgency, sarcasm, fatigue |
| **Acoustic & prosodic cues** | *Physical & timing structure* | Loudness, speaking rate, pauses, rising pitch at the end |
| **Environmental information** | *Where* it was recorded | Quiet studio, windy street, echoing hall, passing traffic |
| **Contextual information** | *How it fits the conversation* | Whispering in a library vs. shouting over a phone call |

### 2.1 Automatic Speech Recognition vs. Other Speech Technologies

Because speech carries all of these layers simultaneously, **Automatic Speech Recognition (ASR)** is only one branch of speech AI. Different tasks focus on extracting—or generating—different layers of the signal:

| Speech AI Task | Primary Objective |
| :--- | :--- |
| **Automatic Speech Recognition (ASR)** | Convert spoken audio into a written text transcription (linguistic content). |
| **Text-to-Speech (TTS)** | Synthesize natural-sounding spoken audio from written text. |
| **Speaker Recognition / Verification** | Identify *who* is speaking (or verify claimed identity) from voice characteristics. |
| **Speech Translation** | Convert spoken audio in one language into text or speech in another language. |
| **Speech Enhancement** | Remove background noise, reverberation, or interference to improve audio clarity. |
| **Speech Emotion Recognition (SER)** | Estimate the speaker's emotional state (e.g., calm, angry, sad) from acoustic cues. |
| **Voice Activity Detection (VAD)** | Identify which time segments contain human speech versus silence or background noise. |

> **Why this distinction matters**: In ASR, speaker identity, emotion, room reverberation, and background noise are usually **nuisance factors** that we want the system to ignore so it recovers only the words—whereas in Speaker Recognition or Emotion Recognition, those exact same cues are the primary target!

---

## Part 3 — Why Speech Is Difficult to Recognise

If humans understand speech so naturally, why has teaching machines to recognize speech taken decades of research? We can observe eight fundamental difficulties directly—without needing any advanced mathematics:

| Challenge | What Happens Physically / Linguistically | Simple Classroom Demonstration |
| :--- | :--- | :--- |
| **1. Speaker variability** | Vocal tract size, vocal fold thickness, and accent differ across every human. | Have three different students say the exact same Kashmiri or English sentence; compare how different they sound. |
| **2. Speaking rate** | Humans speed up, slow down, and stretch or compress vowels dynamically. | Say one sentence very slowly and clearly, then say the same sentence rapidly in casual conversation. |
| **3. Coarticulation** | Articulators (tongue, lips) overlap adjacent sounds; a word sounds different alone than inside a sentence. | Pronounce *"did you"* carefully word-by-word, then say it naturally at conversational speed (*"didja"*). |
| **4. Acoustic ambiguity** | Different word sequences can produce nearly identical sounds. | Classic English example: *"recognize speech"* vs. *"wreck a nice beach"*—context resolves what acoustics alone cannot. |
| **5. Environmental noise** | Real-world speech mixes with traffic, fans, wind, or overlapping talkers. | Record a sentence in a silent room, then record it near an open window or with background chatter. |
| **6. Channel variability** | Microphones, phones, codecs, and room echoes reshape the sound before a computer ever sees it. | Record the same speaker simultaneously on a laptop microphone and a phone held across the table. |
| **7. Dialect & regional variation** | Pronunciation, vowel quality, and vocabulary vary across regions and communities. | Compare speakers from different districts or backgrounds reading the same prompt. |
| **8. Code-switching** | Multilingual speakers mix languages seamlessly within a single sentence. | Natural Kashmiri conversation frequently mixes Kashmiri with Urdu and English words mid-utterance. |

Notice how humans handle all eight challenges effortlessly: **we combine what our ears hear with our expectation of what makes sense in the language and situation**. How to formalize that combination mathematically will be the central theme of Lecture 02.

---

## Part 4 — The First Encounter With Kashmiri Speech

Now we connect these universal speech phenomena directly to our course's running research problem: **building ASR for the Kashmiri language (*Koshur*)**.

In our research repository, we work with real Kashmiri recordings spanning very different acoustic and linguistic conditions (`[OBSERVED]`):
1. **Clean Read Speech** (e.g., `indicvoices_kashmiri`, `quran_kashmiri`): Recorded relatively close to a microphone with clear articulation and low background noise.
2. **Broadcast & Archival Audio** (e.g., `bolbosh`): Older radio/multimedia recordings with distinct channel characteristics and archival audio formatting.
3. **Spontaneous Religious & Public Speech** (e.g., WAAZ sermons): Long, expressive, emotionally charged speech with variable pacing, room reverberation, and audience/ambient noise.
4. **Conversational & Code-Switched Speech**: Natural dialogue where speakers fluidly mix Kashmiri with Urdu or English terms.

### Listening Carefully: What Makes Kashmiri Sound Distinct?

When you listen to Kashmiri recordings side-by-side with Urdu or Hindi, two auditory patterns stand out immediately—even before studying formal linguistics in Module 04:
- **Central Vowels**: Kashmiri makes heavy use of central vowel sounds (such as the mid-central /ə, əː/ and high-central /ɨ, ɨː/) that do not exist in standard Urdu or Hindi. Listen carefully to minimal pairs where changing only a central vowel changes the entire word.
- **Palatalization**: Many Kashmiri consonants carry a subtle "y-like" secondary release (palatalization) that distinguishes otherwise identical words.

> **Epistemic Discipline Note `[OBSERVED]` vs. `[HYPOTHESIS]`**: At this stage of the course, we observe these phonetic qualities by **listening** and **transcribing**. We do **not** yet claim that any particular phonetic feature caused a specific ASR model error—causal claims in this course must always be backed by controlled evidence (which we build in Modules 04–10).

---

## Part 5 — Our First Computational View of Speech

When a computer opens an audio file (for example, a `.wav` file from `kashmiri_dataset/processed/audio/`), it does **not** see words, letters, or phonemes. It receives a one-dimensional array of numbers representing air pressure variations measured at regular moments in time.

```
  Amplitude
   +1.0 ┤         ╭╮      ╭╮
        │    ╭╮  ╭╯╰╮    ╭╯╰╮   ╭╮
    0.0 ┼───╭╯╰──╯──╰─╭──╯──╰──╭╯╰───► Time (samples 0, 1, 2, ..., N-1)
        │  ╭╯         ╰╮      ╭╯
   -1.0 ┤              ╰╯     ╰╯
```

From this waveform view, we can read six foundational properties intuitively (without yet studying sampling theory or signal processing):

1. **Audio Duration ($T_{\text{dur}}$)**: How long the recording lasts in seconds (e.g., `3.50 s`).
2. **Sample Count ($N$)**: How many individual numerical measurements are stored in the array (e.g., `56,000` numbers).
3. **Sampling Rate ($f_s$)**: How many measurements the microphone/converter records per second, measured in Hertz (Hz). Standard speech ASR files in our processed corpus use `16,000 Hz` (16,000 numbers per second).
4. **Signal Amplitude**: The height of each number at a given moment—roughly corresponding to instantaneous acoustic pressure and perceived loudness. Silence sits near `0.0`; loud speech swings further positive and negative.
5. **Mono vs. Stereo (Channels)**: A **mono** file has 1 sequence of numbers (`shape: [N]`). A **stereo** file has 2 parallel sequences (`shape: [N, 2]`), left and right.
6. **Audio File Formats**: Containers and encodings such as `.wav` (typically uncompressed Pulse Code Modulation), `.flac` (lossless compression), and `.mp3` (lossy compression).

---

## Closing Question (Bridge to Lecture 02)

In Part 3 and Practical Lab 01, you will observe that two recordings of the **exact same sentence**—one spoken slowly in a quiet room, one spoken quickly on a mobile phone—look completely different as arrays of numbers. Yet a human listener recognizes both as the exact same sentence.

**How can we formulate this ability—recovering a single discrete sentence from wildly variable, noisy numerical signals—as a clear mathematical problem?**

That question leads directly into **Lecture 02: Automatic Speech Recognition: Challenges and Mathematical Formulation**.
"""

# ---------------------------------------------------------------------------
# 3. instructor_script.md
# ---------------------------------------------------------------------------
INSTRUCTOR_SCRIPT_CONTENT = r"""# Instructor Delivery Script: Lecture 01 (Understanding Human Speech, Language and Communication)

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
"""

# ---------------------------------------------------------------------------
# 4. mathematical_foundations.md
# ---------------------------------------------------------------------------
MATH_FOUNDATIONS_CONTENT = r"""# Elementary Quantitative Foundations: Lecture 01

**Scope Note**: In keeping with the Module 01 Prerequisite Boundary, this document develops **only** elementary arithmetic and basic descriptive statistics for discrete audio arrays. Wave equations, Nyquist sampling proofs, Fourier transforms, and probabilistic ASR formulations appear in later lectures (starting with Bayes' Rule in Lecture 02).

---

## 1. Discrete Audio as an Indexed Numerical Sequence `[THEORY]`

When a computer loads a single-channel (mono) audio recording, it represents the sound as a finite sequence of $N$ real numbers:

$$\mathbf{x} = (x[0], x[1], x[2], \dots, x[N-1]), \quad x[n] \in [-1.0, +1.0]$$

- $n \in \{0, 1, \dots, N-1\}$ is the **sample index**.
- $x[n]$ is the normalized **amplitude** at sample $n$.

For a stereo recording with $C = 2$ channels, the computer stores two parallel sequences of length $N$ (a $N \times 2$ matrix).

---

## 2. Duration, Sample Count, and Sampling Rate Arithmetic `[DEDUCTION]`

Let $f_s$ denote the **sampling rate** (number of samples recorded per second, in Hertz, $\text{Hz}$) and $T_{\text{dur}}$ denote the **duration** of the audio clip in seconds.

The three quantities are linked by simple proportionality:

$$N = f_s \cdot T_{\text{dur}}$$

$$T_{\text{dur}} = \frac{N}{f_s}$$

$$f_s = \frac{N}{T_{\text{dur}}}$$

### Worked Example:
A Kashmiri utterance recorded at $f_s = 16,000 \text{ Hz}$ contains $N = 72,000$ samples. Its duration is:

$$T_{\text{dur}} = \frac{72,000 \text{ samples}}{16,000 \text{ samples/s}} = 4.50 \text{ seconds}$$

Each individual sample index step $n \to n+1$ corresponds to a physical time step of:

$$\Delta t = \frac{1}{f_s} = \frac{1}{16,000} \text{ s} = 0.0000625 \text{ s} = 0.0625 \text{ ms}$$

---

## 3. Elementary Amplitude & Loudness Summaries `[THEORY]`

Given an audio array $\mathbf{x} = (x[0], \dots, x[N-1])$, three simple summary statistics help us compare recordings quantitatively:

1. **Peak Amplitude**: The largest absolute excursion from zero:
   $$A_{\text{peak}} = \max_{0 \le n < N} |x[n]|$$
   If a recording hits the digital ceiling ($A_{\text{peak}} = 1.0$ across consecutive samples), **clipping** may have occurred.

2. **Mean Amplitude (DC Bias)**:
   $$\mu_x = \frac{1}{N} \sum_{n=0}^{N-1} x[n]$$
   A symmetric acoustic pressure wave oscillating around ambient pressure should have $\mu_x \approx 0$.

3. **Root-Mean-Square (RMS) Amplitude**:
   $$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x[n]^2}$$
   Because acoustic oscillations swing both positive and negative, averaging $x[n]$ directly cancels out to near zero. Squaring $x[n]^2$ first and taking the square root gives a reliable summary of overall signal strength (closely tied to perceived loudness).

---

## 4. Uncompressed Audio Storage Arithmetic `[DEDUCTION]`

An uncompressed PCM `.wav` file stores $N$ samples per channel, with $C$ channels and $b$ bytes per sample (e.g., $b = 2$ bytes for 16-bit audio):

$$\text{Audio Payload Size (bytes)} = N \cdot C \cdot b = (f_s \cdot T_{\text{dur}}) \cdot C \cdot b$$

For 1 hour ($3,600 \text{ s}$) of mono ($C=1$) 16-bit ($b=2$) speech at $16,000 \text{ Hz}$:

$$\text{Size} = 16,000 \times 3,600 \times 1 \times 2 = 115,200,000 \text{ bytes} \approx 109.86 \text{ MiB}$$

This explains why a 141-hour raw speech corpus requires tens of gigabytes of storage—and why formats, channel counts, and sampling rates immediately affect large-scale speech datasets.
"""

# ---------------------------------------------------------------------------
# 5. code_walkthrough.md
# ---------------------------------------------------------------------------
CODE_WALKTHROUGH_CONTENT = r"""# Code Walkthrough: Loading and Inspecting a Speech Waveform in Python

**Goal**: Keep code minimal and crystal clear. Students should see how an audio file on disk becomes a Python/NumPy array of numbers with measurable duration, sample count, sampling rate, and amplitude.

---

## 1. Loading an Audio File With `soundfile`

We use the `soundfile` library to read `.wav` or `.flac` files directly into NumPy arrays without hidden modifications:

```python
import numpy as np
import soundfile as sf

audio_path = "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav"

# Load the raw waveform array and its sampling rate
waveform, sample_rate = sf.read(audio_path)

# Inspect basic properties
num_samples = waveform.shape[0]
num_channels = 1 if waveform.ndim == 1 else waveform.shape[1]
duration_sec = num_samples / sample_rate

print(f"File:          {audio_path}")
print(f"Sampling rate: {sample_rate} Hz")
print(f"Channels:      {num_channels} ({'mono' if num_channels == 1 else 'stereo'})")
print(f"Sample count:  {num_samples}")
print(f"Duration:      {duration_sec:.3f} seconds")
print(f"Data type:     {waveform.dtype}")
```

### What Each Line Teaches:
- `sf.read(audio_path)` returns two items:
  1. `waveform`: a NumPy array of numbers representing amplitude over time.
  2. `sample_rate`: how many numbers correspond to 1 second of audio.
- `duration_sec = num_samples / sample_rate` directly applies $T_{\text{dur}} = N / f_s$.

---

## 2. Inspecting Amplitude and Plotting the Waveform

```python
import matplotlib.pyplot as plt

# Simple amplitude statistics
peak_amp = np.max(np.abs(waveform))
rms_amp = np.sqrt(np.mean(waveform ** 2))
print(f"Peak amplitude: {peak_amp:.4f}")
print(f"RMS amplitude:  {rms_amp:.4f}")

# Create a time axis in seconds
time_axis = np.arange(num_samples) / sample_rate

plt.figure(figsize=(10, 3))
plt.plot(time_axis, waveform, linewidth=0.6)
plt.title("First Computational View: Kashmiri Speech Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Normalized Amplitude")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Guiding Questions While Looking at the Plot:
1. Where are the pauses/silences (amplitude close to `0.0`)?
2. Where are the loudest bursts (vowels vs. quiet consonants)?
3. Can you read the words just by looking at the plotted squiggles? *(No—and that visual difficulty is a great intuitive preview of why ASR is hard!)*
"""

# ---------------------------------------------------------------------------
# 6. practical_lab.md
# ---------------------------------------------------------------------------
PRACTICAL_LAB_CONTENT = r"""# Practical Lab 01: Exploring Human Speech

## Objective
Record the **exact same sentence** under five contrasting conditions, inspect your recordings in Python, and compare them against real Kashmiri recordings from the project corpus.

> **Prerequisite Note**: Keep your Python implementation minimal—use only file loading, basic statistics, playback, and waveform plotting.

---

## Part A: Five Classroom / Self-Recording Experiments

Choose one short sentence (4–6 words in Kashmiri, or a shared class sentence) and record it under the following conditions (`.wav` format):

| Experiment ID | Condition | What to Vary | What to Observe |
| :---: | :--- | :--- | :--- |
| **Exp 1** | **Different speakers** | Two or more students say the exact same sentence | Differences in overall waveform shape and amplitude |
| **Exp 2** | **Slow vs. fast speech** | Same speaker says the sentence slowly, then rapidly | Total duration ($T_{\text{dur}}$), pause lengths, compressed word boundaries |
| **Exp 3** | **Quiet vs. noisy room** | Record in silence, then near traffic / fan / chatter | Baseline noise floor during "silent" gaps |
| **Exp 4** | **Different devices** | Laptop microphone vs. mobile phone recording | Sample rate, stereo vs. mono, loudness, channel differences |
| **Exp 5** | **Read vs. spontaneous** | Read the sentence from paper, then say a similar thought naturally | Hesitations, fillers, uneven pacing, coarticulation |

---

## Part B: Minimal Python Comparison Script

Save your recordings in a local folder (e.g., `lab01_recordings/`) and run this script to compare metadata and waveforms side by side with a Kashmiri corpus sample:

```python
#!/usr/bin/env python3
# Practical Lab 01: Comparing Speech Recordings
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

files_to_inspect = [
    # Replace/add your own recorded .wav paths below:
    "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0000.wav",
    "kashmiri_dataset/processed/audio/quran_kashmiri/quran_kashmiri_s007_seg0001.wav",
]

fig, axes = plt.subplots(len(files_to_inspect), 1, figsize=(10, 3 * len(files_to_inspect)))
if len(files_to_inspect) == 1:
    axes = [axes]

print(f"{'Filename':45s} | {'SR (Hz)':>7s} | {'Ch':>2s} | {'Dur (s)':>7s} | {'Peak':>6s} | {'RMS':>6s}")
print("-" * 88)

for ax, path_str in zip(axes, files_to_inspect):
    path = Path(path_str)
    if not path.exists():
        print(f"[SKIP] Missing file: {path}")
        continue

    audio, sr = sf.read(str(path))
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=1)

    dur = len(mono) / sr
    peak = np.max(np.abs(mono))
    rms = np.sqrt(np.mean(mono ** 2))

    print(f"{path.name:45s} | {sr:7d} | {channels:2d} | {dur:7.2f} | {peak:6.3f} | {rms:6.3f}")

    t = np.arange(len(mono)) / sr
    ax.plot(t, mono, linewidth=0.5)
    ax.set_title(f"{path.name} ({sr} Hz, {dur:.2f} s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## Part C: Observation Deliverable

Write a brief (half-page) **Observation Report** answering:
1. Which condition changed the **duration** most dramatically?
2. Which condition made the **"silent" gaps** look non-zero in the waveform?
3. When listening to a Kashmiri corpus sample alongside your own recording, what differences in pacing, clarity, or background acoustics did you notice?
"""

# ---------------------------------------------------------------------------
# 7. exercises.md
# ---------------------------------------------------------------------------
EXERCISES_CONTENT = r"""# Exercises: Lecture 01 (Understanding Human Speech, Language and Communication)

## Problem 1: Separating Hearing, Speech, Text, and Understanding
1. Give one concrete real-world example illustrating the difference between **hearing** and **understanding**.
2. Give one concrete example showing how **speech** carries meaning that **text** loses.
3. Explain why a speech recognition system must treat speaker identity and background noise differently from a **Speaker Recognition** or **Speech Enhancement** system.

---

## Problem 2: Observing Speech Variability
For each of the following real-world scenarios, identify which speech difficulty (or difficulties) from Part 3 is present and describe what you would expect to observe in the audio:
1. A Kashmiri speaker pauses mid-sentence and switches into English to say a technical term, then continues in Kashmiri.
2. A student records a sentence once while relaxed and once while rushing to catch a bus.
3. A speaker records the same phrase on a studio headset and on a smartphone across the room.

---

## Problem 3: First Computational View (Waveform Arithmetic)
Suppose a mono audio clip is recorded at a sampling rate of $f_s = 16,000 \text{ Hz}$ for $T_{\text{dur}} = 6.25 \text{ seconds}$ using 16-bit PCM ($2$ bytes per sample).
1. How many numerical samples $N$ does the waveform array contain?
2. How much raw uncompressed audio data (in bytes and kilobytes, using $1 \text{ KiB} = 1024 \text{ bytes}$) does this utterance occupy?
3. Suppose another recording contains $N = 110,250$ samples and lasts $2.50 \text{ seconds}$. What is its sampling rate $f_s$?

---

## Problem 4: RMS Loudness vs. Mean Amplitude
Consider a short 4-sample segment from a normalized waveform:
$$\mathbf{x} = (0.4, -0.4, 0.4, -0.4)$$
1. Compute the mean amplitude $\mu_x$. Why is $\mu_x$ a poor measure of how loud the segment is?
2. Compute the RMS amplitude $\text{RMS}(\mathbf{x})$.
"""

# ---------------------------------------------------------------------------
# 8. solutions.md
# ---------------------------------------------------------------------------
SOLUTIONS_CONTENT = r"""# Solutions: Lecture 01

## Solution to Problem 1: Separating Hearing, Speech, Text, and Understanding
1. **Hearing vs. Understanding**: Listening to a clear radio broadcast in an unfamiliar foreign language. Your auditory system accurately detects the acoustic signal (hearing), but without knowing the vocabulary and grammar, you cannot extract meaning (understanding).
2. **Speech vs. Text**: Spoken emphasis and intonation—for example, saying *"Fine."* warmly vs. saying *"Fine."* with sharp falling pitch and clipped duration to signal annoyance. The written word is identical, while the spoken signal conveys opposite communicative intent.
3. **ASR vs. Other Tasks**: ASR aims to extract *only the linguistic words*, treating speaker timbre and background noise as variability to ignore. Conversely, **Speaker Recognition** relies on speaker-specific voice characteristics as its primary signal, and **Speech Enhancement** aims to output cleaner audio rather than text.

---

## Solution to Problem 2: Observing Speech Variability
1. **Code-switching** (mixing Kashmiri and English mid-utterance), often combined with **coarticulation** at language boundaries.
2. **Speaking rate variability** (shorter overall duration, compressed vowels, reduced pauses) and stronger **coarticulation** when rushing.
3. **Channel variability** (different microphone frequency responses and room reverberation/echo from distance) plus potential **environmental noise**.

---

## Solution to Problem 3: Waveform Arithmetic
1. **Sample count**:
   $$N = f_s \cdot T_{\text{dur}} = 16,000 \times 6.25 = \mathbf{100,000 \text{ samples}}$$
2. **Uncompressed size** ($C = 1$, $b = 2$ bytes/sample):
   $$\text{Bytes} = 100,000 \times 1 \times 2 = \mathbf{200,000 \text{ bytes}}$$
   $$\text{KiB} = \frac{200,000}{1024} \approx \mathbf{195.31 \text{ KiB}}$$
3. **Sampling rate**:
   $$f_s = \frac{N}{T_{\text{dur}}} = \frac{110,250}{2.50} = \mathbf{44,100 \text{ Hz}}$$

---

## Solution to Problem 4: RMS Loudness vs. Mean Amplitude
1. **Mean amplitude**:
   $$\mu_x = \frac{0.4 + (-0.4) + 0.4 + (-0.4)}{4} = \mathbf{0.0}$$
   Because acoustic oscillations swing symmetrically positive and negative around zero, positive and negative values cancel out, making $\mu_x$ useless for measuring loudness.
2. **RMS amplitude**:
   $$\text{RMS}(\mathbf{x}) = \sqrt{\frac{0.4^2 + (-0.4)^2 + 0.4^2 + (-0.4)^2}{4}} = \sqrt{\frac{4 \times 0.16}{4}} = \sqrt{0.16} = \mathbf{0.4}$$
"""

# ---------------------------------------------------------------------------
# 9. quiz.md
# ---------------------------------------------------------------------------
QUIZ_CONTENT = r"""# Concept Check Quiz: Lecture 01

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
"""

# ---------------------------------------------------------------------------
# 10. research_connections.md
# ---------------------------------------------------------------------------
RESEARCH_CONNECTIONS_CONTENT = r"""# Research Connections: Lecture 01

## 1. Connecting Human Speech Variability to Our Kashmiri Corpus

In our repository (`kashmiri_dataset/processed/audio/`), the multi-domain Kashmiri corpus reflects nearly every challenge observed in Part 3 of this lecture `[OBSERVED]`:

| Corpus Subdomain | Real Repository Directory | Observable Acoustic / Linguistic Characteristics |
| :--- | :--- | :--- |
| **Clean / Read Speech** | `indicvoices_kashmiri/`, `quran_kashmiri/` | Clear articulation, relatively controlled microphone distance, lower background noise |
| **Broadcast / Archival Audio** | `bolbosh/` | Archival broadcast channel characteristics and older recording pipelines |
| **Spontaneous & Public Speech** | WAAZ domain recordings | Dynamic speaking rate, emotional emphasis, room reverberation, ambient noise |
| **Conversational / Mixed Speech** | Community & spontaneous subsets | Regional dialect variation and natural Kashmiri–Urdu–English code-switching |

---

## 2. Collaborative Paper Contribution (Preparation for Section 1)

At the end of Lecture 01, students record a brief entry in [`teaching/manuscript/RESEARCH_LOG.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/RESEARCH_LOG.md) documenting:
1. Two concrete observations from comparing their own voice recordings (Practical Lab 01) against at least two contrasting Kashmiri corpus domains.
2. One open question about how those acoustic or linguistic differences might affect automatic transcription—explicitly tagged as `[HYPOTHESIS]` rather than a proven causal claim.

These observations lay the factual, intuitive groundwork for **Section 1 (Introduction & Problem Statement)** of [`PAPER_OUTLINE.md`](file:///home/musa/Kashmiri%20Project/teaching/manuscript/PAPER_OUTLINE.md).
"""

# ---------------------------------------------------------------------------
# 11. references.md
# ---------------------------------------------------------------------------
REFERENCES_CONTENT = r"""# References & Further Reading: Lecture 01

1. **Denes, P. B., & Pinson, E. N.** (1993). *The Speech Chain: The Physics and Biology of Spoken Language* (2nd ed.). W. H. Freeman and Company.
   - Classic, accessible introduction to the full biological, physical, and cognitive speech communication chain.
2. **Jurafsky, D., & Martin, J. H.** (2024). *Speech and Language Processing* (3rd ed. draft), Chapter on Phonetics & Automatic Speech Recognition.
   - Standard computational linguistics introduction to speech tasks and linguistic variability.
3. **Koul, O. N.** (2005). *Studies in Kashmiri Linguistics*. Indian Institute of Language Studies, Delhi.
   - Reference on Kashmiri linguistic structure, vowel contrasts, and palatalization.
4. **EduCasheer Repository Corpus & Stage Records**:
   - [`stages/stage_01/README.md`](file:///home/musa/Kashmiri%20Project/stages/stage_01/README.md) — Raw multi-domain Kashmiri speech corpus harvest (`141.61` hours, `75,679` samples).
"""

FILES = {
    "README.md": README_CONTENT,
    "lecture_notes.md": LECTURE_NOTES_CONTENT,
    "instructor_script.md": INSTRUCTOR_SCRIPT_CONTENT,
    "mathematical_foundations.md": MATH_FOUNDATIONS_CONTENT,
    "code_walkthrough.md": CODE_WALKTHROUGH_CONTENT,
    "practical_lab.md": PRACTICAL_LAB_CONTENT,
    "exercises.md": EXERCISES_CONTENT,
    "solutions.md": SOLUTIONS_CONTENT,
    "quiz.md": QUIZ_CONTENT,
    "research_connections.md": RESEARCH_CONNECTIONS_CONTENT,
    "references.md": REFERENCES_CONTENT,
}


def main():
    print(f"Building Module 01, Lecture 01 in: {LECTURE_DIR}")
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    for filename, content in FILES.items():
        file_path = LECTURE_DIR / filename
        text = content.strip() + "\n"
        file_path.write_text(text, encoding="utf-8")
        lines = len(text.splitlines())
        total_lines += lines
        print(f"  [+] Wrote {filename:28s} ({lines:4d} lines)")
    print(f"\nCompleted Lecture 01! Total lines: {total_lines}")


if __name__ == "__main__":
    main()
