"""scenes.json: reading, writing and the tiling check."""
from __future__ import annotations

import json
from pathlib import Path


def scene_id(film: str, n: int) -> str:
    return f"{film}_s{n:03d}"


def tiling_problems(scenes: list[dict], duration: float, tol: float = 1e-3) -> list[str]:
    """Scenes must cover the film from 0 to its end with no gaps and no overlaps."""
    problems = []
    if not scenes:
        return ["no scenes"]
    if abs(scenes[0]["start"]) > tol:
        problems.append(f"first scene starts at {scenes[0]['start']}, not 0")
    if abs(scenes[-1]["end"] - duration) > tol:
        problems.append(f"last scene ends at {scenes[-1]['end']}, film ends at {duration}")
    for s in scenes:
        if s["end"] - s["start"] <= 0:
            problems.append(f"{s['scene_id']} has no length ({s['start']} to {s['end']})")
    for a, b in zip(scenes, scenes[1:]):
        diff = b["start"] - a["end"]
        if diff > tol:
            problems.append(f"gap of {diff:.3f} s between {a['scene_id']} and {b['scene_id']}")
        elif diff < -tol:
            problems.append(f"overlap of {-diff:.3f} s between {a['scene_id']} and {b['scene_id']}")
    return problems


def write_scenes(path: Path, scenes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scenes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_scenes(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
