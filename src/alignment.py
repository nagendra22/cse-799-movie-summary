"""Match subtitle lines to script dialogue, in order.

Every subtitle cue is scored against every script sentence with a fuzzy
string match. A dynamic programme then picks the best set of matches that
never goes backwards in either the film or the script.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz, process

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def normalise(text: str) -> str:
    text = text.translate(_QUOTES).lower().replace("'", "")
    return " ".join(_NON_ALNUM.sub(" ", text).split())


def weight_matrix(cue_texts: list[str], unit_texts: list[str], cfg: dict) -> np.ndarray:
    """weights[i, j] = matched characters between cue i and script sentence j (0 = no match)."""
    al = cfg["alignment"]
    cues = [normalise(t) for t in cue_texts]
    units = [normalise(t) for t in unit_texts]
    if not cues or not units:
        return np.zeros((len(cues), len(units)), dtype=np.float32)
    scores = process.cdist(cues, units, scorer=fuzz.partial_ratio,
                           score_cutoff=al["min_score"], dtype=np.float32, workers=-1)
    shorter = np.minimum.outer(np.array([len(c) for c in cues]), np.array([len(u) for u in units]))
    weights = scores / 100.0 * shorter
    weights[shorter < al["min_chars"]] = 0.0
    return weights.astype(np.float32)


def monotonic_matches(weights: np.ndarray) -> list[tuple[int, int, float]]:
    """Best in-order set of (cue, unit, weight) matches.

    A path runs from the first cue/first sentence to the last, only ever
    moving forward, and collects the weight of every cell it visits.
    """
    n, m = weights.shape
    if n == 0 or m == 0:
        return []
    best = np.zeros((n + 1, m + 1), dtype=np.float64)
    for i in range(1, n + 1):
        prev = np.maximum(best[i - 1, 1:], best[i - 1, :-1])
        row, w, left = best[i], weights[i - 1], 0.0
        for j in range(1, m + 1):
            left = w[j - 1] + (prev[j - 1] if prev[j - 1] > left else left)
            row[j] = left
    matches = []
    i, j = n, m
    while i > 0 and j > 0:
        if weights[i - 1, j - 1] > 0:
            matches.append((i - 1, j - 1, float(weights[i - 1, j - 1])))
        moves = ((best[i - 1, j - 1], i - 1, j - 1), (best[i - 1, j], i - 1, j), (best[i, j - 1], i, j - 1))
        _, i, j = max(moves, key=lambda mv: mv[0])
    matches.reverse()
    return matches


@dataclass
class SceneMatch:
    scene_idx: int
    cue_indices: list[int]        # indices into the cue list, in order
    matched_units: int
    total_units: int
    matched_chars: float
    first_line: int | None = None  # script line (within the scene) of the first matched sentence
    last_line: int | None = None   # ... and of the last

    @property
    def confidence(self) -> float | None:
        return round(self.matched_units / self.total_units, 3) if self.total_units else None


def align(cue_texts: list[str], units: list, n_scenes: int, cfg: dict):
    """Assign each subtitle cue to a script scene (or to none).

    Returns (cue_scene, scene_matches, weights) where cue_scene[i] is the scene
    index for cue i or -1, and is non-decreasing over the assigned cues.
    """
    al = cfg["alignment"]
    weights = weight_matrix(cue_texts, [u.text for u in units], cfg)
    matches = monotonic_matches(weights)

    # One scene per cue: the scene of its strongest match.
    best_for_cue: dict[int, tuple[float, int]] = {}
    for ci, ui, w in matches:
        if w > best_for_cue.get(ci, (0.0, -1))[0]:
            best_for_cue[ci] = (w, units[ui].scene_idx)

    chars = np.zeros(n_scenes)
    for w, s in best_for_cue.values():
        chars[s] += w
    found = chars >= al["min_scene_match_chars"]

    cue_scene = np.full(len(cue_texts), -1, dtype=int)
    for ci, (_, s) in best_for_cue.items():
        if found[s]:
            cue_scene[ci] = s

    total_units = np.bincount([u.scene_idx for u in units], minlength=n_scenes)
    matched_unit_sets: list[set[int]] = [set() for _ in range(n_scenes)]
    for ci, ui, _ in matches:
        if cue_scene[ci] == units[ui].scene_idx:
            matched_unit_sets[units[ui].scene_idx].add(ui)

    scene_matches = [
        SceneMatch(scene_idx=s,
                   cue_indices=[int(c) for c in np.flatnonzero(cue_scene == s)],
                   matched_units=len(matched_unit_sets[s]),
                   total_units=int(total_units[s]),
                   matched_chars=float(chars[s]) if found[s] else 0.0,
                   first_line=min((units[u].line_no for u in matched_unit_sets[s]), default=None),
                   last_line=max((units[u].line_no for u in matched_unit_sets[s]), default=None))
        for s in range(n_scenes)
    ]
    return cue_scene, scene_matches, weights


def out_of_order_evidence(weights: np.ndarray, units: list, cue_starts: list[float],
                          scene_idx: int, cfg: dict) -> dict | None:
    """For a scene the in-order alignment did not find: is its dialogue elsewhere in the film?"""
    cols = [j for j, u in enumerate(units) if u.scene_idx == scene_idx]
    if not cols:
        return None
    al = cfg["alignment"]
    per_cue = weights[:, cols].max(axis=1)
    starts = np.asarray(cue_starts)
    # Stray matches are scattered over the film; a moved scene is a cluster. Take the densest window.
    best = None
    for i in np.flatnonzero(per_cue > 0):
        inside = (starts >= starts[i]) & (starts <= starts[i] + al["moved_scene_window_s"])
        chars = float(per_cue[inside].sum())
        if best is None or chars > best[0]:
            hit = np.flatnonzero(inside & (per_cue > 0))
            best = (chars, len(hit), float(starts[hit[0]]), float(starts[hit[-1]]))
    if best is None or best[0] < al["moved_scene_min_chars"]:
        return None
    return {"matched_chars": round(best[0], 1), "cues": int(best[1]),
            "first_time": round(best[2], 1), "last_time": round(best[3], 1)}
