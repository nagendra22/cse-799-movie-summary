"""Subtitle files (.srt) and their place on the 1 Hz timeline.

A cue is one subtitle: (start, end, text), times in seconds from the start of its file.
In REELMO there is one file per run and its times restart at each run.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{1,3})")
_TAG = re.compile(r"<[^>]+>|\{\\[^}]*\}")       # <i>...</i> and {\an8} style marks
MIN_OVERLAP = 0.25                               # seconds a cue must be on screen to count in a second


def _seconds(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def parse_srt(path):
    """Cues of one .srt file as a list of (start, end, text), in file order.

    Formatting marks are removed, the lines of a cue are joined with a space, and cues
    without text or with end <= start are dropped. Reads UTF-8 (with or without a byte
    order mark) and falls back to Latin-1.
    """
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    cues, lines = [], text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = _TIME.search(lines[i])
        i += 1
        if not m:
            continue
        g = m.groups()
        start, end = _seconds(*g[:4]), _seconds(*g[4:])
        body = []
        while i < len(lines) and lines[i].strip() and not _TIME.search(lines[i]):
            body.append(lines[i].strip())
            i += 1
        if body and i < len(lines) and _TIME.search(lines[i]) and body[-1].isdigit():
            body.pop()                           # the number of the next cue, when no blank line separates them
        words = " ".join(_TAG.sub("", " ".join(body)).split())
        if words and end > start:
            cues.append((start, end, words))
    return cues


def cue_seconds(start, end, n_seconds):
    """The seconds [t, t+1) of the timeline that a cue belongs to, as a range.

    A cue belongs to the second it starts in and to every later second in which it is on
    screen for at least MIN_OVERLAP seconds. Seconds beyond the timeline are left out.
    """
    first = int(np.floor(start))
    last = int(np.floor(end - MIN_OVERLAP))
    return range(max(first, 0), min(max(last, first), n_seconds - 1) + 1)


def per_second(cues, vectors, n_seconds):
    """(n_seconds, d) float32: the mean vector of the cues in each second; zeros where nobody speaks.

    `vectors[i]` belongs to `cues[i]`.
    """
    vectors = np.asarray(vectors, np.float32)
    if len(cues) != len(vectors):
        raise ValueError(f"{len(cues)} cues but {len(vectors)} vectors")
    total = np.zeros((n_seconds, vectors.shape[1] if vectors.ndim == 2 else 0), np.float64)
    count = np.zeros(n_seconds)
    for (start, end, _), v in zip(cues, vectors):
        for t in cue_seconds(start, end, n_seconds):
            total[t] += v
            count[t] += 1
    return (total / np.maximum(count, 1)[:, None]).astype(np.float32)
