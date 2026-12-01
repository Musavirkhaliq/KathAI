# Exercises: Lecture 01 (Understanding Human Speech, Language and Communication)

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
