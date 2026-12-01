#!/usr/bin/env python3
"""
Interleaves Theory, Math, and Hands-On Runnable Code section-by-section in L01-L06
notebooks so each Part is immediately followed by its corresponding runnable Python
demonstration/experiment (never a wall of all theory followed by a wall of all code).
"""

import json
import re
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


def md(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def src(cell: dict) -> str:
    return "".join(cell["source"]).strip()


def split_parts(lecture_md: str) -> list:
    """Splits a lecture_notes markdown string at '## Part ' or '## Our Kashmiri' / '## Closing'."""
    parts = re.split(r"(?=^## (?:Part \d+|Our Kashmiri|Closing Question))", lecture_md, flags=re.MULTILINE)
    return [p.strip() for p in parts if p.strip()]


def interleave_nb(nb_path: Path, placement_map: dict):
    """
    placement_map: dict mapping substring of a Part heading -> list of code/md cell indices
    from the original notebook to insert right after that Part.
    """
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    overview = cells[0]
    parts = split_parts(src(cells[1]))
    math_cell = cells[2]

    # Collect code cells & their preceding intro md cells by index
    # Find tail index (where Research / Exercises / Quiz / Solutions / References / Appendix start)
    tail_idx = None
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and (
            src(c).startswith("---\n\n# Research") or src(c).startswith("---\n\n# Exercises")
        ):
            tail_idx = i
            break

    # Extract all code cells cleanly from range(3, tail_idx)
    code_cells = [c for c in cells[3:tail_idx] if c["cell_type"] == "code"]
    tail_cells = cells[tail_idx:]

    new_cells = [overview]
    used_code = set()

    for part_md in parts:
        # Clean leading '---' if present on first split
        new_cells.append(md(part_md))
        for key, code_indices in placement_map.items():
            if key in part_md:
                for ci in code_indices:
                    if ci < len(code_cells) and ci not in used_code:
                        new_cells.append(code_cells[ci])
                        used_code.add(ci)

    # Append any remaining code cells (e.g. multi-file lab comparison) before math/tail
    remaining = [code_cells[i] for i in range(len(code_cells)) if i not in used_code]
    if remaining:
        new_cells.append(md("---\n\n## Hands-On Synthesis Lab"))
        new_cells.extend(remaining)

    # Append Math Reference + Tail (Research, Exercises, Quiz, Solutions, References, Appendix)
    # Place math_cell right before tail_cells as a concise formal summary
    new_cells.append(math_cell)
    new_cells.extend(tail_cells)

    nb["cells"] = new_cells
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    code_positions = [i for i, c in enumerate(new_cells) if c["cell_type"] == "code"]
    print(f"  [+] {nb_path.name}: {len(new_cells)} cells | code cells at indices {code_positions}")


def main():
    print("Interleaving Theory + Hands-On Code section-by-section in L01-L06:")
    # L01: Part 5 (first computational view) -> code[0], code[1]; Closing/Lab -> code[2]
    interleave_nb(NOTEBOOKS[0], {"Part 5": [0, 1], "Closing Question": [2]})
    # L02: Part 3 (MAP) -> code[1]; Part 6 (WER/CER) -> code[0, 2]
    interleave_nb(NOTEBOOKS[1], {"Part 3": [1], "Part 6": [0, 2]})
    # L03: Part 5 (Successful & Unsuccessful Transcriptions) -> code[0]
    interleave_nb(NOTEBOOKS[2], {"Part 5": [0]})
    # L04: Part 3 (Superposition) -> code[0]; Part 4 (Environment) -> code[1]; Part 5 (Energy/dBFS) -> code[2]
    interleave_nb(NOTEBOOKS[3], {"Part 3": [0], "Part 4": [1], "Part 5": [2]})
    # L05: Part 4 (Source-Filter) -> code[0]; Part 6 / Kashmiri -> code[1]
    interleave_nb(NOTEBOOKS[4], {"Part 4": [0], "Our Kashmiri ASR": [1]})
    # L06: Part 6 (Kashmiri Acoustic Investigation) -> code[0, 1]
    interleave_nb(NOTEBOOKS[5], {"Part 6": [0, 1]})
    print("\nDone!")


if __name__ == "__main__":
    main()
