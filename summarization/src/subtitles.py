"""Subtitle (.srt) loading and coverage statistics."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pysrt

_TAG = re.compile(r"<[^>]+>|\{[^}]+\}")


@dataclass(frozen=True)
class Cue:
    index: int
    start: float
    end: float
    text: str


def detect_encoding(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    try:
        data.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "cp1252"


def _seconds(t) -> float:
    return t.ordinal / 1000.0


def load_cues(path: Path) -> list[Cue]:
    subs = pysrt.open(str(path), encoding=detect_encoding(path))
    cues = []
    for i, s in enumerate(subs):
        text = " ".join(_TAG.sub("", s.text).split())
        if text:
            cues.append(Cue(index=i, start=_seconds(s.start), end=_seconds(s.end), text=text))
    cues.sort(key=lambda c: c.start)
    return cues


def coverage(cues: list[Cue], duration: float, long_gap_s: float = 60.0) -> dict:
    """How much of the film has subtitles, and where the long silent stretches are."""
    covered = sum(max(0.0, c.end - c.start) for c in cues)
    gaps = []
    gap_starts = [0.0] + [c.end for c in cues]
    gap_ends = [c.start for c in cues] + [duration]
    for a, b in zip(gap_starts, gap_ends):
        if b - a >= long_gap_s:
            gaps.append((round(a, 1), round(b, 1)))
    return {
        "count": len(cues),
        "first_start": cues[0].start if cues else None,
        "last_end": cues[-1].end if cues else None,
        "covered_s": round(covered, 1),
        "covered_fraction": round(covered / duration, 3) if duration else None,
        "long_gaps": gaps,
    }
