# Solutions: Lecture 01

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
