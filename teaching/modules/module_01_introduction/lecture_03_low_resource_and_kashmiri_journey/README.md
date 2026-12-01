# Lecture 03: Low-Resource Speech Recognition and Our Kashmiri Research Journey

**Module**: 01 — Understanding Speech and Our Research Problem  
**Central Question**: *Why did existing speech recognition technologies struggle with Kashmiri, and how are we approaching this research problem?*  
**Prerequisite Boundary**: Introductory probability, basic Python, and WER/CER definitions from Lecture 02. Deep signal processing, neural architectures, CTC, and decoding math are introduced only as a **course roadmap** to Modules 02–12.

---

## Lecture Overview

This is the flagship introductory research lecture of the course. We examine what makes a language **low-resource** computationally, why we initiated a dedicated Kashmiri ASR research project (beyond merely wrapping an off-the-shelf API), and how our investigation unfolded around concrete scientific questions rather than chronological stage labels.

We carefully audit project-reported metrics—separating development, sealed test, domain-specific WAAZ, and external benchmark conditions—inspect real successful and failed Kashmiri transcriptions, map every open question to **Modules 02–12**, and introduce our research repository (`src/`, `configs/`, `stages/`, `kashmiri_dataset/`, `docs/research/`, `teaching/`).

---

## Document Map

| File | Purpose |
| :--- | :--- |
| [`lecture_notes.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/lecture_notes.md) | Complete chapter covering Parts 1–7, verified metric caveats, real transcription examples, and the Module 02–12 roadmap. |
| [`instructor_script.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/instructor_script.md) | 75-minute lecture + 90-minute collaborative research lab delivery plan. |
| [`mathematical_foundations.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/mathematical_foundations.md) | Elementary quantitative accounting: corpus hours vs. eligible splits, error-rate comparability rules, and epistemic distinction between observation and causation. |
| [`code_walkthrough.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/code_walkthrough.md) | Purposeful repository orientation and tracing claims back to manifests, checkpoints, and logs. |
| [`practical_lab.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/practical_lab.md) | **Practical Lab 03**: Running controlled inference on a small classroom subset (never the sealed test set) and logging observations. |
| [`exercises.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/exercises.md) | Exercises on low-resource bottlenecks, benchmark comparability, error categorization, and paper reading. |
| [`solutions.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/solutions.md) | Worked solutions and scientific reasoning notes. |
| [`quiz.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/quiz.md) | 5 concept-check MCQs on low-resource ASR, metric comparability, and epistemic discipline. |
| [`research_connections.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/research_connections.md) | **Research Activity 01**: Guided Paper-Reading Template, `RQ-01`–`RQ-04`, and provisional Manuscript Section 1 outline. |
| [`references.md`](file:///home/musa/Kashmiri%20Project/teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/references.md) | Verified repository reports and foundational low-resource ASR literature. |
