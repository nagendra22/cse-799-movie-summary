"""Parse a screenplay PDF into scenes with their dialogue.

Lines are classified by their left edge on the page (heading, action,
character cue, parenthetical, dialogue). The indents are in config.yaml.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Utterance:
    speaker: str
    text: str
    line_no: int          # position of the first line within the scene


@dataclass
class ScriptScene:
    number: int
    heading: str
    is_credits: bool = False
    n_lines: int = 0      # all lines in the scene; page space is the usual proxy for screen time
    utterances: list[Utterance] = field(default_factory=list)


@dataclass(frozen=True)
class Line:
    x0: float
    text: str


def pdf_lines(pdf_path: Path) -> list[Line]:
    lines: list[Line] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            for ln in page.extract_text_lines():
                text = ln["text"].strip()
                if text:
                    lines.append(Line(x0=ln["x0"], text=text))
    return lines


def parse_lines(lines: list[Line], cfg: dict) -> list[ScriptScene]:
    sp = cfg["script_parsing"]
    tol = sp["indent_tolerance"]
    heading_re = re.compile(sp["heading_regex"])
    credits_re = re.compile(sp["credits_regex"], re.IGNORECASE)

    def at(line: Line, key: str) -> bool:
        return abs(line.x0 - sp[key]) <= tol

    scenes: list[ScriptScene] = []
    speaker: str | None = None
    open_utt: Utterance | None = None
    for line in lines:
        if sp.get("indent_heading") is not None:      # headings sit at a known indent
            is_heading_indent = at(line, "indent_heading")
        else:                                         # headings sit left of the action text
            is_heading_indent = line.x0 < sp["indent_action"] - tol
        m = heading_re.match(line.text) if is_heading_indent else None
        if m:
            heading = m.group(2).strip()
            scenes.append(ScriptScene(number=int(m.group(1)), heading=heading,
                                      is_credits=bool(credits_re.search(heading))))
            speaker, open_utt = None, None
            continue
        if not scenes:
            continue                      # title page
        scene = scenes[-1]
        if line.text.rstrip(".").isdigit() and line.x0 > sp["indent_character"] + 10 * tol:
            continue                      # page number in the top-right corner
        scene.n_lines += 1
        if at(line, "indent_character"):
            speaker = re.sub(r"\s*\(.*?\)\s*$", "", line.text).strip().rstrip(":")   # drop (V.O.), (CONT'D)
            open_utt = None
        elif at(line, "indent_parenthetical"):
            pass                          # acting direction: keeps the current speaker
        elif at(line, "indent_dialogue") and speaker:
            if open_utt is None:
                open_utt = Utterance(speaker=speaker, text=line.text, line_no=scene.n_lines)
                scene.utterances.append(open_utt)
            else:
                open_utt.text += " " + line.text
        else:                             # action or transition
            speaker, open_utt = None, None
    return scenes


def parse_script(pdf_path: Path, cfg: dict) -> list[ScriptScene]:
    return parse_lines(pdf_lines(pdf_path), cfg)


@dataclass(frozen=True)
class Unit:
    """One sentence of script dialogue: the thing a subtitle line is matched against."""
    scene_idx: int        # index into the scene list
    line_no: int
    text: str


def dialogue_units(scenes: list[ScriptScene]) -> list[Unit]:
    units: list[Unit] = []
    for idx, scene in enumerate(scenes):
        for utt in scene.utterances:
            for sentence in _SENTENCE_END.split(utt.text):
                if sentence.strip():
                    units.append(Unit(scene_idx=idx, line_no=utt.line_no, text=sentence.strip()))
    return units
