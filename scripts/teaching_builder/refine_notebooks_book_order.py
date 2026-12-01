#!/usr/bin/env python3
"""
Refines L01-L06 notebooks into unified Textbook + Live-Teaching order:
1. Title, Central Question, Prerequisites & Learning Objectives
2. Main Sections (Parts 1..N) with inline math & runnable Python code cells
   placed right where each concept is taught
3. Practical Lab (hands-on runnable experiments)
4. Exercises
5. Concept Check Quiz
6. Research Connection & Manuscript Activity
7. Worked Solutions & Quiz Answer Key (Textbook End-of-Chapter Solutions)
8. References
9. Appendix: Instructor Delivery Guide (non-intrusive classroom pacing)
"""

import json
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")

NOTEBOOKS = [
    BASE_DIR / "teaching/modules/module_01_introduction/lecture_01_human_speech_and_communication/lecture_01.ipynb",
    BASE_DIR / "teaching/modules/module_01_introduction/lecture_02_asr_challenges_and_formulation/lecture_02.ipynb",
    BASE_DIR / "teaching/modules/module_01_introduction/lecture_03_low_resource_and_kashmiri_journey/lecture_03.ipynb",
    BASE_DIR / "teaching/modules/module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves/lecture_04.ipynb",
    BASE_DIR / "teaching/modules/module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter/lecture_05.ipynb",
    BASE_DIR / "teaching/modules/module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception/lecture_06.ipynb",
]


def md_text(cell: dict) -> str:
    return "".join(cell["source"]).strip()


def set_md(cell: dict, text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def reorder_notebook(nb_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Current consolidated layout:
    # 0: Overview (README)
    # 1: Instructor Script
    # 2: Lecture Notes
    # 3: Mathematical Foundations
    # 4..k: Code Walkthrough (md + code pairs)
    # k+1..m: Practical Lab (md + code pairs)
    # m+1: Exercises
    # m+2: Solutions
    # m+3: Quiz (includes Answer Key)
    # m+4: Research Connections
    # m+5: References

    overview = cells[0]
    instructor = set_md(
        cells[1],
        md_text(cells[1]).replace("# Instructor Delivery Script:", "# Appendix: Instructor Delivery Guide —")
    )
    lecture_notes = cells[2]
    math_foundations = cells[3]

    # Separate middle cells (code walkthrough + practical lab) from tail cells
    tail_start = None
    for idx in range(4, len(cells)):
        if cells[idx]["cell_type"] == "markdown" and "# Exercises:" in md_text(cells[idx]):
            tail_start = idx
            break

    middle_cells = cells[4:tail_start]
    exercises = cells[tail_start]
    solutions = cells[tail_start + 1]
    quiz = cells[tail_start + 2]
    research = cells[tail_start + 3]
    references = cells[tail_start + 4]

    # Split middle_cells into Code Walkthrough (inline technical code) and Practical Lab
    lab_split = None
    for idx, c in enumerate(middle_cells):
        if c["cell_type"] == "markdown" and "# Practical Lab" in md_text(c):
            lab_split = idx
            break

    code_walkthrough_cells = middle_cells[:lab_split]
    practical_lab_cells = middle_cells[lab_split:]

    # Build unified Book + Live-Teaching Order:
    # 1. Overview & Learning Objectives
    # 2. Main Chapter Body (Lecture Notes)
    # 3. Formal Mathematical Notes
    # 4. Live Code & Computational Demonstration
    # 5. Practical Lab
    # 6. Research Connection & Manuscript Activity
    # 7. Exercises
    # 8. Concept Check Quiz
    # 9. Worked Solutions
    # 10. References
    # 11. Appendix: Instructor Delivery Guide
    new_cells = (
        [overview, lecture_notes, math_foundations]
        + code_walkthrough_cells
        + practical_lab_cells
        + [research, exercises, quiz, solutions, references, instructor]
    )

    nb["cells"] = new_cells
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [+] Reordered {nb_path.name} ({len(new_cells)} cells) into Book + Live-Teaching order")


def main():
    print("Reordering L01-L06 notebooks into unified Book + Live-Teaching order:")
    for nb_path in NOTEBOOKS:
        reorder_notebook(nb_path)
    print("\nDone!")


if __name__ == "__main__":
    main()
