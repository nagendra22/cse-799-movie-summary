"""Step 3: merge very short scenes into a neighbour and split long scenes into windows.

Reads scenes_segmented.json (step 2) and writes scenes.json, which every later step uses.
Scenes still tile the film afterwards. Windows belong to one scene and may overlap each other.
"""
from __future__ import annotations

import math
import statistics
from pathlib import Path

from . import scenes as scenes_io
from .config import FilmPaths

_EPS = 1e-6


def _length(s: dict) -> float:
    return s["end"] - s["start"]


def _is_credits(group: list[dict]) -> bool:
    return all(p.get("tag") == "credits" for p in group)


def merge_short_scenes(scenes: list[dict], min_scene_s: float) -> list[list[dict]]:
    """Group consecutive scenes so that no group is shorter than min_scene_s.

    The shortest group is merged first, into its shorter neighbour. A neighbour of the same
    kind (credits or not) is preferred over one of the other kind. Returns the groups in
    film order; each group is a list of the original scenes it is made of.
    """
    groups = [[s] for s in scenes]

    def glen(g: list[dict]) -> float:
        return g[-1]["end"] - g[0]["start"]

    while len(groups) > 1:
        i = min(range(len(groups)), key=lambda k: glen(groups[k]))
        if glen(groups[i]) >= min_scene_s:
            break
        neighbours = [k for k in (i - 1, i + 1) if 0 <= k < len(groups)]
        j = min(neighbours, key=lambda k: (_is_credits(groups[k]) != _is_credits(groups[i]), glen(groups[k])))
        lo, hi = min(i, j), max(i, j)
        groups[lo:hi + 1] = [groups[lo] + groups[hi]]
    return groups


def split_into_windows(start: float, end: float, shot_changes: list[float], nc: dict) -> list[tuple[float, float]]:
    """Windows covering [start, end]. One window if the scene is at most max_scene_s long.

    Otherwise windows of at most max_window_s, each starting window_overlap_s before the
    previous one ends. Windows are kept roughly equal in length, and a window's end moves to a
    shot change when one lies within window_snap_s of the ideal end.
    """
    max_w, overlap, snap = nc["max_window_s"], nc["window_overlap_s"], nc["window_snap_s"]
    if end - start <= nc["max_scene_s"] + _EPS:
        return [(start, end)]
    step = max_w - overlap
    windows = []
    w_start = start
    while True:
        remaining = end - w_start
        if remaining <= max_w + _EPS:
            windows.append((w_start, end))
            return windows
        n = math.ceil((remaining - overlap) / step - _EPS)
        ideal = w_start + (remaining + (n - 1) * overlap) / n
        # The end must leave a remainder that the other n-1 windows can still cover.
        lowest = end + overlap - ((n - 1) * max_w - (n - 2) * overlap)
        highest = w_start + max_w
        near = [c for c in shot_changes
                if max(lowest, ideal - snap) - _EPS <= c <= min(highest, ideal + snap) + _EPS]
        w_end = min(near, key=lambda c: abs(c - ideal)) if near else ideal
        w_end = round(w_end, 3)
        windows.append((w_start, w_end))
        w_start = round(w_end - overlap, 3)


def build_scenes(film: str, segmented: list[dict], shot_changes: list[float], nc: dict) -> list[dict]:
    out = []
    for n, group in enumerate(merge_short_scenes(segmented, nc["min_scene_s"]), start=1):
        main = max(group, key=_length)  # the longest part gives the merged scene its heading
        sid = scenes_io.scene_id(film, n)
        start, end = group[0]["start"], group[-1]["end"]
        out.append({
            "scene_id": sid,
            "start": start,
            "end": end,
            "source": main["source"],
            "script_heading": main.get("script_heading"),
            "match_confidence": main.get("match_confidence"),
            "windows": [{"window_id": f"{sid}_w{k}", "start": a, "end": b}
                        for k, (a, b) in enumerate(split_into_windows(start, end, shot_changes, nc))],
            "tag": "credits" if _is_credits(group) else None,
            "interpolated": main.get("interpolated"),
            "parts": [{"segmented_id": p["scene_id"], "start": p["start"], "end": p["end"],
                       "script_heading": p.get("script_heading"),
                       "script_scene_number": p.get("script_scene_number"),
                       "script_scene_numbers": p.get("script_scene_numbers")} for p in group],
        })
    return out


def window_problems(scenes: list[dict], nc: dict, tol: float = 1e-3) -> list[str]:
    """Each scene's windows must cover it exactly, in order, without exceeding the limits."""
    problems = []
    for s in scenes:
        ws = s["windows"]
        if abs(ws[0]["start"] - s["start"]) > tol or abs(ws[-1]["end"] - s["end"]) > tol:
            problems.append(f"{s['scene_id']}: windows do not span the scene")
        if len(ws) > 1:
            for w in ws:
                if w["end"] - w["start"] > nc["max_window_s"] + tol:
                    problems.append(f"{w['window_id']} is {w['end'] - w['start']:.1f} s long")
        for a, b in zip(ws, ws[1:]):
            if b["start"] > a["end"] + tol:
                problems.append(f"gap between {a['window_id']} and {b['window_id']}")
    return problems


def stats(values: list[float]) -> dict:
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def write_histogram(film: str, scenes: list[dict], nc: dict, target: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scene_lengths = [_length(s) for s in scenes]
    window_lengths = [_length(w) for s in scenes for w in s["windows"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(scene_lengths, bins=range(0, int(max(scene_lengths)) + 30, 30), color="#4c72b0", edgecolor="white")
    axes[0].set_xlabel("Scene length (s), 30 s bins")
    axes[0].set_ylabel("Scenes")
    axes[0].set_title(f"{len(scene_lengths)} scenes after merging those under {nc['min_scene_s']} s")
    axes[1].hist(window_lengths, bins=range(0, int(max(window_lengths)) + 5, 5), color="#4c72b0", edgecolor="white")
    axes[1].set_xlabel("Window length (s), 5 s bins")
    axes[1].set_ylabel("Windows")
    axes[1].set_title(f"{len(window_lengths)} windows (clips for the describe step)")
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"{film}: lengths after normalisation")
    fig.tight_layout()
    fig.savefig(target, dpi=130)
    plt.close(fig)
    return target


def normalise(film: str, paths: FilmPaths, cfg: dict, force: bool = False) -> dict | None:
    """Returns a summary, or None if scenes.json already exists and force is off."""
    if paths.scenes_json.exists() and not force:
        return None
    import json

    nc = cfg["normalise"]
    segmented = scenes_io.read_scenes(paths.segmented_json)
    shot_changes = json.loads(paths.shots_json.read_text())["shot_changes"]
    scenes = build_scenes(film, segmented, shot_changes, nc)

    duration = segmented[-1]["end"]
    problems = scenes_io.tiling_problems(scenes, duration) + window_problems(scenes, nc)
    if problems:
        raise RuntimeError("Normalised scenes are not valid: " + "; ".join(problems))
    scenes_io.write_scenes(paths.scenes_json, scenes)

    windows = [w for s in scenes for w in s["windows"]]
    cut_ends = [w["end"] for s in scenes for w in s["windows"][:-1]]
    summary = {
        "scenes_before": len(segmented),
        "scenes_after": len(scenes),
        "merged": [{"scene_id": s["scene_id"], "parts": [p["segmented_id"] for p in s["parts"]]}
                   for s in scenes if len(s["parts"]) > 1],
        "scenes_split": sum(len(s["windows"]) > 1 for s in scenes),
        "scene_lengths": stats([_length(s) for s in scenes]),
        "windows": len(windows),
        "window_lengths": stats([_length(w) for w in windows]),
        "window_cuts": len(cut_ends),
        "window_cuts_on_shot_change": sum(any(abs(c - e) < 1e-3 for c in shot_changes) for e in cut_ends),
        "histogram": str(write_histogram(film, scenes, nc, paths.notes / f"{film}_lengths_normalised.png")),
    }
    return summary
