#!/usr/bin/env python3
"""
Rebuilds Lecture 01 (`lecture_01.ipynb`) into a listening-first, visually rich,
scientifically precise, book-ready and live-teaching-ready Jupyter Notebook
following the 14-part revised blueprint and all scientific corrections.
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
NB_PATH = BASE_DIR / "teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/lecture_01.ipynb"


def md(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(src: str) -> dict:
    lines = [line + "\n" for line in src.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELLS = [
    # -----------------------------------------------------------------------
    # TITLE & OVERVIEW
    # -----------------------------------------------------------------------
    md(r"""# Lecture 01: Understanding Human Speech, Language and Communication

**Course**: *Speech Science and Automatic Speech Recognition: From First Principles to Research*  
**Module 01**: Understanding Speech and Our Research Problem  
**Central Question**: *What happens when one human speaks and another human understands?*

---

### Learning Objectives
By the end of this lecture, you will be able to:
1. Explore and listen to fundamental acoustic building blocks of speech—silence, sustained vowels, fricatives, transients, words, and sentences—before formalizing them mathematically.
2. Distinguish clearly between **speech**, **language**, **text**, **meaning**, **hearing**, and **understanding**.
3. Describe the **simplified seven-stage human communication model** across biological, physical, acoustic, linguistic, cognitive, communicative, and computational dimensions.
4. Observe how a single spoken signal encodes multiple information layers and contrast **Automatic Speech Recognition (ASR)** with related speech AI tasks.
5. Identify real-world sources of speech variability through listening demonstrations and connect them to verified **Kashmiri ASR** corpus domains.
6. Inspect a speech recording as a numerical sequence $X = (x_0, x_1, \dots, x_{N-1})$ with duration $T = N / f_s$ and sample interval $\Delta t = 1 / f_s$.

> **Prerequisite Boundary**: Elementary algebra and introductory Python (`numpy`, `soundfile`, `matplotlib`). Acoustic wave equations, Fourier transforms, detailed sampling/quantization theory, neural networks, and CTC are **deferred** to later modules.

### Environment & Reusable Setup
Minimal dependencies: `numpy`, `soundfile`, `matplotlib`, `ipython` (`pip install numpy soundfile matplotlib ipython`).  
Run the single setup cell below once to locate the repository root and load our verified **Kashmiri Teaching Sample Manifest** (`teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl`, drawn strictly from validation splits—never the sealed test set)."""),

    # CONSOLIDATED SETUP CELL
    code(r"""import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from IPython.display import Audio, display

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False
    print("[WARN] `soundfile` not installed. Install with: pip install soundfile")

# Locate repository root using project-specific markers
REPO_ROOT = Path.cwd().resolve()
while not (
    (REPO_ROOT / "src").exists()
    and (REPO_ROOT / "teaching").exists()
    and (REPO_ROOT / "kashmiri_dataset").exists()
) and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

if (REPO_ROOT / "src").exists() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MANIFEST_PATH = REPO_ROOT / "teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl"
TEACHING_SAMPLES = {}
if MANIFEST_PATH.exists():
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                TEACHING_SAMPLES[row["sample_id"]] = row

def load_teaching_audio(sample_id: str, downmix_mono: bool = True):
    # Loads a verified teaching sample safely, retaining channel info.
    if not HAS_SOUNDFILE or sample_id not in TEACHING_SAMPLES:
        return None, None, None
    meta = TEACHING_SAMPLES[sample_id]
    wav_path = REPO_ROOT / meta["audio_path"]
    if not wav_path.exists():
        print(f"[MISSING AUDIO] {wav_path} not found on disk.")
        return None, None, meta
    raw, sr = sf.read(str(wav_path))
    n_ch = 1 if raw.ndim == 1 else raw.shape[1]
    if downmix_mono and raw.ndim > 1:
        audio = np.mean(raw, axis=1)
    else:
        audio = raw
    return audio, sr, {**meta, "channels": n_ch, "raw_shape": raw.shape}

print(f"Repository root : {REPO_ROOT}")
print(f"Teaching samples: {len(TEACHING_SAMPLES)} verified entries loaded")"""),

    # -----------------------------------------------------------------------
    # PART 01 — OPENING: WHAT IS SPEECH? (LISTENING EXPERIMENT)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 01 — Opening: What Is Speech? (A Listening Experiment)

Before defining anything formally, **listen first**.

Imagine two recordings:
1. A clear recording of a spoken sentence in a language you do **not** speak.
2. A clear recording of a sentence in a language you **do** speak.

> **Question to consider before continuing**:  
> In the first recording, your ears receive clean acoustic vibrations—so why do you still not know what was said? What is the difference between **hearing** the sound and **understanding** the speech?

Let's listen to a real Kashmiri recording (`EDU-001`, clean read speech) right now. Notice what you can detect purely from sound (voice quality, pacing, pauses) versus what requires knowing the Kashmiri language."""),

    code(r"""audio_01, sr_01, meta_01 = load_teaching_audio("EDU-001")
if audio_01 is not None:
    print(f"Sample {meta_01['sample_id']} | Source: {meta_01['source']} | Duration: {len(audio_01)/sr_01:.2f}s")
    print("Listen first (reference transcript hidden below until you listen):")
    display(Audio(audio_01, rate=sr_01))"""),

    # -----------------------------------------------------------------------
    # PART 02 — SPEECH, LANGUAGE, TEXT AND MEANING
    # -----------------------------------------------------------------------
    md(r"""---

## Part 02 — Speech, Language, Text and Meaning `[THEORY]`

In everyday conversation, we use *speech*, *language*, *text*, *hearing*, and *understanding* almost interchangeably. In speech science, separating them reveals why speech recognition is far more subtle than reading text:

- **Hearing vs. Understanding**: Hearing is sensory detection of acoustic vibrations. Even when speech is clearly audible, auditory perception has physical and cognitive limitations (such as masking or unfamiliar sound contrasts), and **understanding** requires linguistic knowledge and context.
- **Speech vs. Language**: **Language** is an abstract symbolic system (vocabulary, grammar, meaning) that can be expressed in writing, sign, or voice. **Speech** is the spoken, acoustic realization of language.
- **Speech vs. Text**: **Text** is a discrete, standardized sequence of written characters and spaces. **Speech** is a continuous, unsegmented acoustic stream containing timing, pitch, emphasis, and environmental cues that written text discards.
- **Same Written Sentence, Different Spoken Meaning**: Consider the exact same written sentence *"You are coming."* spoken with flat falling intonation (a calm statement) versus sharp rising intonation (a surprised question). The written text is identical, yet the spoken signal reverses the communicative intent!

Let's visualize what happens when continuous speech is reduced to written text."""),

    code(r"""# Visual Illustration 1: Speech vs. Text (What Transcription Discards)
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.axis("off")

# Left box: Rich Spoken Signal
speech_box = mpatches.FancyBboxPatch((0.03, 0.15), 0.40, 0.72, boxstyle="round,pad=0.03",
                                     facecolor="#E8F1FA", edgecolor="#2B5B84", linewidth=1.8)
ax.add_patch(speech_box)
ax.text(0.23, 0.78, "SPOKEN UTTERANCE", ha="center", va="center", fontsize=11, fontweight="bold", color="#1A3A5C")
ax.text(0.23, 0.50, "• Words & grammar\n• Speaker voice & timbre\n• Pitch contour & emphasis\n• Emotion & hesitation\n• Speaking rate & pauses\n• Room & background noise",
        ha="center", va="center", fontsize=9.5, linespacing=1.45)

# Arrow
ax.annotate("", xy=(0.57, 0.51), xytext=(0.45, 0.51),
            arrowprops=dict(arrowstyle="->", lw=2.2, color="#444444"))
ax.text(0.51, 0.60, "ASR\n(Transcription)", ha="center", va="center", fontsize=9, fontweight="bold")

# Right box: Discrete Text
text_box = mpatches.FancyBboxPatch((0.58, 0.28), 0.39, 0.46, boxstyle="round,pad=0.03",
                                   facecolor="#FDF2E9", edgecolor="#B9770E", linewidth=1.8)
ax.add_patch(text_box)
ax.text(0.775, 0.64, "WRITTEN TEXT", ha="center", va="center", fontsize=11, fontweight="bold", color="#7E5109")
ax.text(0.775, 0.45, "Discrete characters & spaces\n(Prosody, speaker identity,\nemotion & acoustics discarded)",
        ha="center", va="center", fontsize=9.5, linespacing=1.4)

ax.set_title("Figure 1: Written Text Captures Only One Layer of the Spoken Signal", fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 03 — THE HUMAN COMMUNICATION CHAIN
    # -----------------------------------------------------------------------
    md(r"""---

## Part 03 — The Human Communication Chain `[THEORY]`

How does a spoken message travel from one person to another? We can organize the process using a **simplified seven-stage conceptual model** (note: this is an educational abstraction, not a complete model of human cognition):

1. **Thought or Intention**: The speaker forms an intended message.
2. **Linguistic Formulation**: Ideas are organized into words, grammar, and a sound plan.
3. **Speech Production**: Breathing, vocal fold vibration, and tongue/lip movements shape airflow.
4. **Acoustic Signal**: Pressure disturbances travel through air from speaker to listener.
5. **Human Hearing**: The outer, middle, and inner ear detect mechanical vibrations.
6. **Speech Perception**: The auditory system groups continuous cues into linguistic categories.
7. **Language Understanding**: The listener constructs an **interpretation** of the speaker's intended meaning *(which is not necessarily identical to the speaker's original thought!)*.

Let's render this communication chain alongside the physical transmission path between two people."""),

    code(r"""# Visual Illustration 2: Simplified 7-Stage Human Speech Communication Chain & Propagation
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.axis("off")

stages = [
    ("1. Thought /\nIntention", "#EAECEE"),
    ("2. Linguistic\nFormulation", "#D6EAF8"),
    ("3. Speech\nProduction", "#D1F2EB"),
    ("4. Acoustic\nSignal (Air)", "#FCF3CF"),
    ("5. Human\nHearing", "#FADBD8"),
    ("6. Speech\nPerception", "#E8DAEF"),
    ("7. Constructed\nMeaning", "#EAECEE"),
]

xs = np.linspace(0.07, 0.93, len(stages))
for i, ((label, color), x) in enumerate(zip(stages, xs)):
    box = mpatches.FancyBboxPatch((x - 0.058, 0.42), 0.116, 0.34, boxstyle="round,pad=0.015",
                                  facecolor=color, edgecolor="#333333", linewidth=1.2)
    ax.add_patch(box)
    ax.text(x, 0.59, label, ha="center", va="center", fontsize=8.5, fontweight="bold")
    if i < len(stages) - 1:
        ax.annotate("", xy=(xs[i + 1] - 0.062, 0.59), xytext=(x + 0.062, 0.59),
                    arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"))

ax.text(0.21, 0.22, "SPEAKER (Biology & Language)", ha="center", fontsize=9.5, fontweight="bold", color="#1F618D")
ax.text(0.50, 0.22, "MEDIUM (Physics)", ha="center", fontsize=9.5, fontweight="bold", color="#B7950B")
ax.text(0.79, 0.22, "LISTENER (Hearing & Cognition)", ha="center", fontsize=9.5, fontweight="bold", color="#7D3C98")
ax.set_title("Figure 2: Simplified Conceptual Model of Human Speech Communication", fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 04 — SPEECH AS A MULTIDISCIPLINARY PHENOMENON
    # -----------------------------------------------------------------------
    md(r"""---

## Part 04 — Speech as a Multidisciplinary Phenomenon `[THEORY]`

Because speech spans brain, body, air, and computation, seven scientific dimensions work together:

| Dimension | Core Scientific Question |
| :--- | :--- |
| **Biological** | How do the lungs, larynx, vocal folds, tongue, velum, and lips produce sound? |
| **Physical** | How do pressure disturbances travel, reflect, and attenuate in air? |
| **Acoustic** | How are vowels, consonants, pitch, and timing encoded in sound waves? |
| **Linguistic** | How do sounds map onto phonemes, words, grammar, and scripts? |
| **Cognitive** | How do human ears and brains normalize variability and perceive categories? |
| **Communicative** | How do prosody, emphasis, and context shape speaker intent and listener interpretation? |
| **Computational** | How can machines represent, model, and transcribe speech automatically? |

Let's visualize the simplified **human vocal apparatus** (without detailed anatomy yet—that comes in Module 02) to see where speech physically originates."""),

    code(r"""# Visual Illustration 3: Conceptual Overview of the Human Vocal Apparatus
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.axis("off")

blocks = [
    (0.08, 0.45, 0.18, 0.30, "Lungs &\nDiaphragm\n(Airflow Power)", "#D4EFDF"),
    (0.32, 0.45, 0.18, 0.30, "Larynx &\nVocal Folds\n(Sound Source)", "#FCF3CF"),
    (0.56, 0.45, 0.22, 0.30, "Pharynx, Tongue,\nOral & Nasal Cavities\n(Resonant Shaping)", "#D6EAF8"),
    (0.84, 0.45, 0.12, 0.30, "Lips &\nNose\n(Radiation)", "#FADBD8"),
]
for x, y, w, h, lbl, col in blocks:
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                   facecolor=col, edgecolor="#333333", linewidth=1.3)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=9, fontweight="bold")

for x_start, x_end in [(0.26, 0.32), (0.50, 0.56), (0.78, 0.84)]:
    ax.annotate("", xy=(x_end, 0.60), xytext=(x_start, 0.60),
                arrowprops=dict(arrowstyle="->", lw=2, color="#2C3E50"))

ax.text(0.50, 0.18, "Detailed physiology and acoustic resonances will be studied in Module 02.",
        ha="center", fontsize=9.5, style="italic", color="#555555")
ax.set_title("Figure 3: Conceptual Stages of Human Speech Production", fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 05 — WHAT INFORMATION DOES SPEECH CONTAIN?
    # -----------------------------------------------------------------------
    md(r"""---

## Part 05 — What Information Does Speech Contain? `[THEORY]`

A single spoken utterance simultaneously carries **six distinct layers of information**:
1. **Linguistic content** (*what* words were spoken)
2. **Speaker information** (*who* is speaking: vocal timbre, habitual pitch, accent)
3. **Emotional expression** (*how* it was said, inferred from observable prosodic cues—note that observable expression does not reliably reveal internal psychological state)
4. **Acoustic & prosodic structure** (pitch contour, loudness, timing, stress)
5. **Environmental information** (room echo, background noise, recording channel)
6. **Contextual cues** (conversational pacing, whispering vs. shouting)

### Listening Comparison: Same Corpus, Different Speakers & Environments
**Listen first** to `EDU-001` (Speaker A, clean read) vs. `EDU-002` (Speaker B, clean read) vs. `EDU-003` (Broadcast/archival channel).  
> **Question**: What non-linguistic cues change between these recordings even before you read the words?"""),

    code(r"""# Visual + Audio Comparison: Multiple Information Layers Across Real Kashmiri Samples
for sid in ["EDU-001", "EDU-002", "EDU-003"]:
    audio, sr, meta = load_teaching_audio(sid)
    if audio is not None:
        print(f"{sid} | {meta['recording_category']} | Speaker: {meta['speaker_id']} | {len(audio)/sr:.2f}s")
        display(Audio(audio, rate=sr))"""),

    # -----------------------------------------------------------------------
    # PART 06 — EXPLORING THE STRUCTURE OF SPEECH (PROGRESSIVE WAVEFORMS)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 06 — Exploring the Structure of Speech: Progressive Acoustic Phenomena

Before jumping straight to a 5-second speech waveform, let's build intuition **progressively** by listening to and plotting six basic acoustic building blocks (synthesized safely at `16,000 Hz` alongside real Kashmiri speech):

1. **Silence**: What a recording actually contains when nobody speaks (subtle background room floor).
2. **Sustained vowel**: Smooth, repetitive periodic oscillations.
3. **Sustained `/s/`-like fricative**: Dense, irregular, non-repetitive turbulent oscillations.
4. **A single clap / transient**: A sudden, brief spike that dies out rapidly.
5. **One spoken word**: Combines voiced vowels, quiet closures, and turbulent consonants.
6. **A complete sentence**: Varies continuously over time with no blank gaps between every word.

> **Question while listening & looking**: Why does a sustained vowel look repetitive while an `/s/` sound looks jagged and random, and why does a clap produce such a short disturbance? *(We will answer this physically in Module 02!)*"""),

    code(r"""# Progressive Listening & Waveform Demonstrations (Educational Synthesis + Real Speech)
sr_demo = 16000
rng = np.random.default_rng(7)

# 1. Silence (quiet room floor)
t_05 = np.linspace(0, 0.4, int(0.4 * sr_demo), endpoint=False)
sig_silence = rng.normal(0.0, 0.003, size=len(t_05))

# 2. Sustained vowel-like periodic tone (complex harmonic wave)
sig_vowel = 0.25 * (
    np.sin(2 * np.pi * 140 * t_05)
    + 0.6 * np.sin(2 * np.pi * 420 * t_05)
    + 0.35 * np.sin(2 * np.pi * 1400 * t_05)
)

# 3. Sustained /s/-like turbulent sound (aperiodic noise)
sig_fricative = rng.normal(0.0, 0.12, size=len(t_05))

# 4. Single clap / transient burst
sig_clap = np.zeros_like(t_05)
burst_len = int(0.03 * sr_demo)
decay = np.exp(-np.linspace(0, 8, burst_len))
sig_clap[1200:1200 + burst_len] = 0.65 * rng.normal(0.0, 1.0, size=burst_len) * decay

# 5. Real Kashmiri sentence (EDU-001)
sig_sentence, sr_sent, _ = load_teaching_audio("EDU-001")

demos = [
    ("1. Silence (room floor)", sig_silence, sr_demo, None),
    ("2. Sustained Vowel-Like (repetitive)", sig_vowel, sr_demo, (0.00, 0.04)),
    ("3. Sustained /s/-Like (non-repetitive)", sig_fricative, sr_demo, (0.00, 0.04)),
    ("4. Single Clap / Transient", sig_clap, sr_demo, (0.05, 0.14)),
]
if sig_sentence is not None:
    demos.append(("5. Real Kashmiri Sentence (EDU-001)", sig_sentence, sr_sent, None))

fig, axes = plt.subplots(len(demos), 1, figsize=(10.5, 2.2 * len(demos)))
for ax, (title, sig, srate, xlim) in zip(axes, demos):
    t_ax = np.arange(len(sig)) / srate
    ax.plot(t_ax, sig, linewidth=0.6)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel("Amp")
    ax.grid(True, alpha=0.3)
    if xlim is not None:
        ax.set_xlim(xlim)
axes[-1].set_xlabel("Time (seconds)")
plt.suptitle("Figure 4: Progressive Acoustic Building Blocks of Speech", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

for title, sig, srate, _ in demos:
    print(f"Play -> {title}")
    display(Audio(sig, rate=srate))"""),

    # -----------------------------------------------------------------------
    # PART 07 — WHY SPEECH IS DIFFICULT TO RECOGNISE
    # -----------------------------------------------------------------------
    md(r"""---

## Part 07 — Why Speech Is Difficult to Recognise `[THEORY]`

Humans are generally robust to everyday speech variability—though we still mishear unfamiliar names, quiet whispers, or noisy calls. Teaching a machine to recognize speech must overcome eight core challenges:

1. **Speaker variability** (vocal tract size, pitch, accent)
2. **Speaking rate** (slow careful speech vs. rapid conversational delivery)
3. **Coarticulation** (overlapping articulatory gestures—*"did you"* $\to$ *"didja"*)
4. **Acoustic ambiguity** (*"recognize speech"* vs. *"wreck a nice beach"*)
5. **Environmental noise** (traffic, fans, crowd chatter)
6. **Channel variability** (phone mic vs. studio mic vs. room echo)
7. **Dialect variation** (regional pronunciation & vocabulary differences)
8. **Code-switching** (mixing Kashmiri, Urdu, and English mid-sentence)

### Visual Demonstration: Why Segmentation Is Difficult
Unlike printed text, spoken waveforms **do not insert clean spaces between words**. Let's compare a continuous Kashmiri utterance against discrete word boundaries, and compare two different speakers (`EDU-001` vs. `EDU-002`) side by side."""),

    code(r"""# Visual Illustration 5: Continuous Speech vs. Discrete Word Boundaries & Two Speakers
a1, sr1, m1 = load_teaching_audio("EDU-001")
a2, sr2, m2 = load_teaching_audio("EDU-002")

if a1 is not None and a2 is not None:
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.6))
    for ax, a, sr, m in [(axes[0], a1, sr1, m1), (axes[1], a2, sr2, m2)]:
        t = np.arange(len(a)) / sr
        ax.plot(t, a, linewidth=0.5, color="#1F618D")
        ax.set_title(f"{m['sample_id']} — {m['recording_category']} (Dur: {len(a)/sr:.2f}s)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
    axes[1].set_xlabel("Time (seconds) — Notice continuous energy with no neat blank 'word spaces'")
    plt.suptitle("Figure 5: Acoustic Variability Across Kashmiri Speakers and Continuous Flow", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 08 — HUMAN SPEECH PERCEPTION AND CONTEXTUAL UNDERSTANDING
    # -----------------------------------------------------------------------
    md(r"""---

## Part 08 — Human Speech Perception and Contextual Understanding `[THEORY]`

Why can you understand a friend speaking in a noisy café even when half the consonants are drowned out by clattering dishes?

Because human perception does **not** rely on acoustics alone—we combine **bottom-up acoustic cues** with **top-down linguistic and contextual expectations**:
- If a noisy word could sound like *"bat"* or *"pat"*, surrounding context (*"she swung the ___"*) resolves the ambiguity instantly.
- Even when brief noise masks a sound completely, the human brain uses context to infer the missing word.

> **Question**: Can you think of a time you misheard a song lyric or an unfamiliar name on the phone, even when the audio was loud and clear? That happens when top-down expectations fail or mislead perception!"""),

    # -----------------------------------------------------------------------
    # PART 09 — DIFFERENT PROBLEMS IN SPEECH AI
    # -----------------------------------------------------------------------
    md(r"""---

## Part 09 — Different Problems in Speech AI `[THEORY]`

Automatic Speech Recognition (ASR) is only one task within Speech AI. Because speech carries multiple layers of information, different technologies target different outputs:

| Speech AI Task | Primary Objective |
| :--- | :--- |
| **Automatic Speech Recognition (ASR)** | Convert spoken speech into written text |
| **Text-to-Speech (TTS)** | Generate natural spoken audio from written text |
| **Speaker Recognition** | Identify or verify *who* is speaking |
| **Speech Translation** | Translate spoken audio in one language into another language |
| **Speech Enhancement** | Improve speech clarity by suppressing noise or reverberation |
| **Speech Emotion Recognition (SER)** | Estimate emotional expression from observable acoustic and prosodic cues |
| **Voice Activity Detection (VAD)** | Detect time segments containing speech vs. silence/noise |

> **Nuance on Variability**: While speaker traits and prosody create variability across utterances, prosody and speaker characteristics are **not** merely "useless noise" for ASR—rhythm, stress, and speaker cues can also provide helpful recognition information!"""),

    # -----------------------------------------------------------------------
    # PART 10 — OUR KASHMIRI SPEECH RESEARCH
    # -----------------------------------------------------------------------
    md(r"""---

## Part 10 — Our Kashmiri Speech Research `[OBSERVED]`

Now let's listen to our real **Kashmiri research problem** across contrasting corpus domains (`EDU-001` clean read, `EDU-003` Bolbosh broadcast, `EDU-004` conversational, and `EDU-005` Kashmiri–English code-switching).

### Important Linguistic Context `[THEORY]`
- **Central Vowels**: Hindi and Urdu also have schwa-like vowels; what distinguishes Kashmiri is its **particular central-vowel inventory and phonemic contrasts** (Koul, *Kashmiri Linguistics*).
- **Palatalization**: Kashmiri uses **secondary articulation involving raising the tongue body toward the hard palate**, distinguishing otherwise similar words.

**Listen first** to `EDU-004` (conversational) and `EDU-005` (code-switched) below, and observe what makes them harder than `EDU-001`! *(Remember: we are observing speech phenomena—not yet proving what caused specific historical ASR failures.)*"""),

    code(r"""# Listening to Contrasting Kashmiri Research Domains (Verified Validation Samples)
for sid in ["EDU-004", "EDU-005"]:
    audio, sr, meta = load_teaching_audio(sid)
    if audio is not None:
        print(f"=== {sid}: {meta['recording_category']} ({meta['source']}) ===")
        print(f"  Duration  : {len(audio)/sr:.2f} s")
        print(f"  Reference : {meta['transcript']}")
        display(Audio(audio, rate=sr))"""),

    md(r"""### Real Research Motivation: Representative ASR Outputs `[OBSERVED]`
Below are actual reference vs. predicted transcripts from our repository (`dev_c_clean_e2201_temp108_predictions.jsonl`—without discussing model architecture or WER formulas yet):
- **Clean success (`kac_001318`)**: Reference `مطلب اگر أسِہ چھ` $\to$ Predicted `مطلب اگر أسہ چھ`
- **Challenging spontaneous utterance (`waaz_759ca717`)**: Reference `تس اوس راوُن خوش کران` $\to$ Predicted `بنٛد تۄہہ سہ آس لون خۄش کران`
- **Orthographic / code-switching challenge (`xkaab_002687`)**: Reference `نہ حظ أسۍ حظ چھِ کران تہٕ وۄنۍ <unintelligible> وٕچھُن اَسہِ راے کیٛاہ چھِ گۄڈٕنٮ۪تھ` $\to$ Predicted `نہ حظ أسۍ حظ چھ کران تہٕ وۅنۍintliie وچھن أسۍ راے کیاہ چھ گۄڈٕنیٚتھ`

Why do clean utterances succeed while spontaneous and mixed utterances still struggle? That question drives the entire rest of this course!"""),

    # -----------------------------------------------------------------------
    # PART 11 — FIRST COMPUTATIONAL REPRESENTATION OF SPEECH (INLINE MATH!)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 11 — First Computational Representation of Speech

When a microphone and recording system capture sound and store it digitally, a computer receives **a sequence of numbers** representing the digitized output of the recording system (not necessarily calibrated physical air pressure in Pascals):

$$X = (x_0, x_1, \dots, x_{N-1})$$

- **Sample count ($N$)**: Total number of values stored in the array.
- **Sampling rate ($f_s$)**: Number of samples captured per second (in Hertz, $\text{Hz}$).
- **Duration ($T$)**: Total recording length in seconds:
  $$T = \frac{N}{f_s}$$
- **Time step ($\Delta t$)**: Physical time interval between consecutive samples:
  $$\Delta t = \frac{1}{f_s}$$

For example, if a recording contains $N = 48,000$ samples captured at $f_s = 16,000\text{ samples/s}$:
$$T = \frac{48,000}{16,000} = 3\text{ seconds}, \qquad \Delta t = \frac{1}{16,000} = 0.0000625\text{ s}$$

- **Normalized PCM Range**: Normalized PCM representations typically lie in $[-1, +1]$ (though unnormalized or boosted floating-point audio is not guaranteed to stay within $[-1, +1]$).
- **Channels**: **Mono** (1 array) vs. **Stereo** (2 arrays, left & right). *(Detailed sampling theory, quantization, clipping, and PCM storage arithmetic belong in Module 03, Lecture 07.)*

Let's inspect these exact numbers on real Kashmiri audio arrays and zoom into 100 individual samples!"""),

    code(r"""# Visual Illustration 6 & 7: Microphone-to-Digital Array Visualization on Real Kashmiri Audio
audio, sr, meta = load_teaching_audio("EDU-001", downmix_mono=False)
if audio is not None:
    n_samples = audio.shape[0]
    dur = n_samples / sr
    dt_ms = (1.0 / sr) * 1000.0
    peak = float(np.max(np.abs(audio)))

    print(f"Sample ID   : {meta['sample_id']} (Channels: {meta['channels']}, Shape: {meta['raw_shape']})")
    print(f"N (samples) : {n_samples}")
    print(f"f_s (rate)  : {sr} Hz (dt = {dt_ms:.4f} ms per sample)")
    print(f"T (duration): {dur:.3f} s  [check: {n_samples}/{sr} = {n_samples/sr:.3f}s]")
    print(f"Peak |x_n|  : {peak:.4f}")

    # Zoom into a voiced region (around 1.0s) to see individual discrete samples x_n
    start = min(int(1.0 * sr), max(0, n_samples - 120))
    segment = audio[start:start + 80]
    idx = np.arange(start, start + len(segment))

    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.stem(idx, segment, linefmt="#2E86C1", markerfmt="o", basefmt="gray")
    ax.set_title(f"Figure 6: Digital Audio Array X = (x_0, ..., x_{{N-1}}) — Zoomed 80 Samples of {meta['sample_id']}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Sample Index n")
    ax.set_ylabel("Digitized Amplitude x_n")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 12 — PRACTICAL SCIENTIFIC INVESTIGATION (STUDENT RECORDINGS)
    # -----------------------------------------------------------------------
    md(r"""---

## Part 12 — Practical Lab 01: Investigating Speech Variability

### Instructions & Privacy/Consent Practice
Record the **same short sentence** across five conditions (using your own voice *only with your own consent*, or anonymized volunteer recordings—never publish identifiable student recordings without explicit consent):
1. **Speaker A vs. Speaker B** (two speakers, same sentence)
2. **Slow vs. Fast speech** (same speaker)
3. **Quiet vs. Noisy environment**
4. **Different recording devices** (e.g., laptop mic vs. phone mic)
5. **Read vs. Spontaneous speech**

Add your `.wav` paths below (or run directly on our multi-domain Kashmiri teaching samples `EDU-001` through `EDU-004`) to compare metadata, listen side by side, and plot waveforms!"""),

    code(r"""# Practical Lab 01: Multi-Domain Kashmiri & Student Recording Comparison
lab_ids = ["EDU-001", "EDU-002", "EDU-003", "EDU-004"]
valid_items = []

print(f"{'ID':8s} | {'Source':20s} | {'SR':>6s} | {'Ch':>2s} | {'N':>8s} | {'T (s)':>6s} | {'Peak':>6s}")
print("-" * 74)
for sid in lab_ids:
    a, sr, m = load_teaching_audio(sid, downmix_mono=False)
    if a is not None:
        # Retain original channels for metadata; compute mono view only for plotting if stereo
        plot_sig = a if a.ndim == 1 else np.mean(a, axis=1)
        valid_items.append((sid, plot_sig, sr, m))
        print(f"{sid:8s} | {m['source']:20s} | {sr:6d} | {m['channels']:2d} | {len(plot_sig):8d} | {len(plot_sig)/sr:6.2f} | {np.max(np.abs(plot_sig)):6.3f}")

if valid_items:
    fig, axes = plt.subplots(len(valid_items), 1, figsize=(10.5, 2.2 * len(valid_items)))
    if len(valid_items) == 1:
        axes = [axes]
    for ax, (sid, sig, sr, m) in zip(axes, valid_items):
        t = np.arange(len(sig)) / sr
        ax.plot(t, sig, linewidth=0.5)
        ax.set_title(f"{sid} ({m['recording_category']})", fontsize=10, fontweight="bold")
        ax.set_ylabel("Amp")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Figure 7: Multi-Domain Kashmiri Speech Waveforms", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()"""),

    # -----------------------------------------------------------------------
    # PART 13 — RESEARCH OBSERVATIONS AND OPEN QUESTIONS
    # -----------------------------------------------------------------------
    md(r"""---

## Part 13 — Research Observations and Open Questions (Collaborative Activity)

A core principle of this course is distinguishing:
$$\text{Observation} \neq \text{Explanation} \neq \text{Scientific Evidence of Causation}$$

Use this **Structured Observation Sheet** to log your Lab 01 findings into `teaching/manuscript/RESEARCH_LOG.md` (note: small classroom observations motivate **Section 1** of our manuscript, but do not automatically constitute publishable scientific results!):

| Field | Example Entry |
| :--- | :--- |
| **Recording identifiers** | `EDU-001` and `EDU-004` |
| **Research question** | Why is conversational/spontaneous speech harder to transcribe? |
| **Observed difference** | More pauses, faster bursts, and variable speaking rate |
| **Listening difficulty** | Some unstressed syllables are harder to distinguish by ear |
| **Waveform observation** | Irregular timing and amplitude variations across the clip |
| **Possible explanation** | Speaking-style differences and coarticulation may affect recognition |
| **Epistemic status** | `Hypothesis` |
| **Further investigation** | Compare model errors across speaking styles |
| **Relevant future module** | Modules 02, 03, and 10 |"""),

    # -----------------------------------------------------------------------
    # PART 14 — SUMMARY, EXERCISES, QUIZ & TRANSITION
    # -----------------------------------------------------------------------
    md(r"""---

## Part 14 — Summary & Transition to Lecture 02

Today we started from human communication, listened to progressive acoustic building blocks and real Kashmiri speech across domains, observed why speech variability makes transcription hard, and saw our first numerical representation $X = (x_0, \dots, x_{N-1})$ with $T = N / f_s$.

**Closing Question**: Humans recognize a sentence even when its acoustic waveform changes dramatically across speakers, rates, and noise. **How can we formulate this ability—recovering words from uncertain acoustic signals—as a mathematical problem?** That launches **Lecture 02**.

---

## Exercises
1. **Hearing vs. Understanding**: Give one real-world example of hearing an utterance clearly without understanding it, and one example of identical written text spoken with different intonation to convey different meaning.
2. **Waveform Arithmetic**: A mono recording has $N = 64,000$ samples at $f_s = 16,000\text{ Hz}$. Compute its duration $T$ and sample interval $\Delta t$.
3. *(Optional Quantitative Exercise)* **Mean vs. RMS Magnitude**: Given $\mathbf{x} = (0.4, -0.4, 0.4, -0.4)$, compute the sample mean and RMS magnitude. Why does RMS measure signal magnitude while still not uniquely determining human perceived loudness?

<details>
<summary><b>Click to reveal Worked Solutions</b></summary>

1. Listening to an unfamiliar foreign language clearly illustrates hearing without understanding; saying *"You are coming."* with falling vs. rising pitch flips statement vs. surprised question using identical text.
2. $T = 64,000 / 16,000 = \mathbf{4.0\text{ s}}$; $\Delta t = 1 / 16,000 = \mathbf{0.0000625\text{ s}\ (0.0625\text{ ms})}$.
3. Mean $= 0.0$ (oscillations cancel); $\mathrm{RMS} = \sqrt{0.16} = \mathbf{0.4}$. Perceived loudness also depends on frequency, duration, hearing sensitivity, and playback conditions.

</details>

---

## Concept Check Quiz
1. Which statement best describes human spoken communication?
   - A) Speech copies an identical thought from one brain to another.
   - B) Speech enables the listener to construct an interpretation of the speaker's intended meaning.
2. Which acoustic building block typically shows **repetitive periodic** waveform cycles?
   - A) Sustained vowel | B) Sustained `/s/` fricative | C) Single hand clap
3. A recording has $N = 48,000$ samples at $f_s = 16,000\text{ Hz}$. What is $T$?
   - A) $0.33\text{ s}$ | B) $3.0\text{ s}$ | C) $16.0\text{ s}$
4. Which statement is scientifically accurate regarding Kashmiri central vowels?
   - A) Central vowels do not exist at all in Hindi or Urdu.
   - B) Hindi and Urdu also have schwa-like vowels, while Kashmiri has a distinct central-vowel inventory and phonemic contrasts.

<details>
<summary><b>Click to reveal Quiz Answer Key</b></summary>

1. **B** | 2. **A** | 3. **B** | 4. **B**

</details>

---

## References
1. **Denes, P. B., & Pinson, E. N.** (1993). *The Speech Chain: The Physics and Biology of Spoken Language* (2nd ed.). W. H. Freeman.
2. **Koul, O. N.** *Kashmiri Linguistics* ([ikashmir.net](https://ikashmir.net/onkoul/pdf/KashmiriLinguistics.pdf#page=87)).
3. **Jurafsky, D., & Martin, J. H.** (2024). *Speech and Language Processing* (3rd ed. draft).
4. **IPython Audio Documentation** ([ipython.readthedocs.io](https://ipython.readthedocs.io/en/9.11.0/api/generated/IPython.display.html)).
5. **Verified Teaching Manifest**: `teaching/datasets_for_teaching/kashmiri_teaching_samples.jsonl` (sourced from `val_standard_v3.jsonl`)."""),

    # INSTRUCTOR APPENDIX
    md(r"""---

<details>
<summary><b>Appendix: Instructor Delivery Guide (75-Minute Classroom Plan)</b></summary>

- **00:00 – 00:15 (Listening Opening & Communication Chain)**: Start with `EDU-001` playback *before* showing text. Contrast hearing vs. understanding, and spoken intonation differences on identical text.
- **00:15 – 00:35 (Information Layers & Progressive Signals)**: Play `EDU-001`, `EDU-002`, `EDU-003`; then run the progressive signal cell (silence $\to$ vowel $\to$ `/s/` $\to$ clap $\to$ sentence) asking students to predict waveform shapes before running.
- **00:35 – 00:55 (Variability, Perception & Speech AI Tasks)**: Run live speaking-rate/noise demos; discuss human robustness and limitations; contrast ASR with TTS/VAD/SER.
- **00:55 – 01:15 (Kashmiri Research, Computational Array & Lab Briefing)**: Play `EDU-004` & `EDU-005`, inspect the zoomed 80-sample stem plot ($T = N / f_s$), and launch **Practical Lab 01** + the **Observation Sheet**.

</details>"""),
]


def main():
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {NB_PATH.relative_to(BASE_DIR)} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
