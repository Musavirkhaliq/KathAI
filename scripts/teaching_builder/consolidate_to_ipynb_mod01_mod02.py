#!/usr/bin/env python3
"""
Consolidates Module 01 (L01-L03) and Module 02 (L04-L06) so each lecture folder
contains a SINGLE comprehensive, teach-directly Jupyter Notebook (`lecture_XX.ipynb`)
with all sections in teaching order (Overview, Delivery Guide, Lecture Notes +
inline runnable Code Walkthroughs, Mathematical Foundations, Practical Lab,
Exercises, Solutions, Quiz, Research Connections, and References), and removes
the redundant per-lecture .md files.
"""

import json
import re
from pathlib import Path

BASE_DIR = Path("/home/musa/Kashmiri Project")
MODULES_DIR = BASE_DIR / "teaching/modules"

LECTURES = [
    (MODULES_DIR / "module_01_introduction/lecture_01_human_speech_and_communication", "lecture_01.ipynb"),
    (MODULES_DIR / "module_01_introduction/lecture_02_asr_challenges_and_formulation", "lecture_02.ipynb"),
    (MODULES_DIR / "module_01_introduction/lecture_03_low_resource_and_kashmiri_journey", "lecture_03.ipynb"),
    (MODULES_DIR / "module_02_speech_and_audio/lecture_04_physics_of_sound_and_waves", "lecture_04.ipynb"),
    (MODULES_DIR / "module_02_speech_and_audio/lecture_05_biology_of_speech_production_and_source_filter", "lecture_05.ipynb"),
    (MODULES_DIR / "module_02_speech_and_audio/lecture_06_acoustic_phonetics_and_perception", "lecture_06.ipynb"),
]

# Matches fenced ```python ... ``` blocks
PYTHON_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def split_md_with_runnable_python(md_text: str) -> list:
    """Converts markdown containing ```python blocks into alternating markdown & code cells."""
    cells = []
    pos = 0
    for match in PYTHON_BLOCK_RE.finditer(md_text):
        before = md_text[pos:match.start()].strip()
        if before:
            cells.append(md_cell(before))
        code = match.group(1).strip()
        if code:
            cells.append(code_cell(code))
        pos = match.end()
    after = md_text[pos:].strip()
    if after:
        cells.append(md_cell(after))
    return cells


def clean_readme(text: str) -> str:
    # Remove the Document Map table since everything is now inside one notebook
    idx = text.find("## Document Map")
    if idx != -1:
        text = text[:idx].strip()
    return text


def consolidate_lecture(lec_dir: Path, nb_name: str):
    cells = []

    # 1. Overview & Objectives (from README.md, minus Document Map)
    readme_text = clean_readme((lec_dir / "README.md").read_text(encoding="utf-8"))
    cells.append(md_cell(readme_text))

    # 2. Instructor Delivery Plan (collapsible/clear section for teaching flow)
    inst_text = (lec_dir / "instructor_script.md").read_text(encoding="utf-8")
    cells.append(md_cell("---\n\n" + inst_text))

    # 3. Core Lecture Notes
    notes_text = (lec_dir / "lecture_notes.md").read_text(encoding="utf-8")
    cells.extend(split_md_with_runnable_python("---\n\n" + notes_text))

    # 4. Mathematical Foundations
    math_text = (lec_dir / "mathematical_foundations.md").read_text(encoding="utf-8")
    cells.append(md_cell("---\n\n" + math_text))

    # 5. Live Code Walkthrough (all ```python blocks become runnable code cells)
    cw_text = (lec_dir / "code_walkthrough.md").read_text(encoding="utf-8")
    cells.extend(split_md_with_runnable_python("---\n\n" + cw_text))

    # 6. Practical Lab (all ```python blocks become runnable code cells)
    lab_text = (lec_dir / "practical_lab.md").read_text(encoding="utf-8")
    cells.extend(split_md_with_runnable_python("---\n\n" + lab_text))

    # 7. Exercises & Worked Solutions
    ex_text = (lec_dir / "exercises.md").read_text(encoding="utf-8")
    sol_text = (lec_dir / "solutions.md").read_text(encoding="utf-8")
    cells.append(md_cell("---\n\n" + ex_text))
    cells.append(md_cell("---\n\n" + sol_text))

    # 8. Concept Check Quiz
    quiz_text = (lec_dir / "quiz.md").read_text(encoding="utf-8")
    cells.append(md_cell("---\n\n" + quiz_text))

    # 9. Research Connections & Collaborative Paper Activity
    res_text = (lec_dir / "research_connections.md").read_text(encoding="utf-8")
    cells.append(md_cell("---\n\n" + res_text))

    # 10. References
    ref_text = (lec_dir / "references.md").read_text(encoding="utf-8")
    cells.append(md_cell("---\n\n" + ref_text))

    nb = {
        "cells": cells,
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

    nb_path = lec_dir / nb_name
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Remove the separate .md files in this lecture folder so only the .ipynb remains
    removed = 0
    for md_file in lec_dir.glob("*.md"):
        md_file.unlink()
        removed += 1

    code_count = sum(1 for c in cells if c["cell_type"] == "code")
    md_count = sum(1 for c in cells if c["cell_type"] == "markdown")
    print(f"  [+] {nb_path.relative_to(BASE_DIR)}: {len(cells)} cells ({md_count} md, {code_count} code) | removed {removed} .md files")


def main():
    print("Consolidating Module 01 & Module 02 lectures into single teach-ready .ipynb notebooks:")
    for lec_dir, nb_name in LECTURES:
        consolidate_lecture(lec_dir, nb_name)
    print("\nDone!")


if __name__ == "__main__":
    main()
