"""Step 2: scene boundaries for one film."""
from __future__ import annotations

import csv
import json

from . import alignment, boundaries, media, scenes as scenes_io, script_parser, shots, subtitles
from .config import FilmPaths, film_config


def segment_with_script(film: str, paths: FilmPaths, cfg: dict, redo_shots: bool = False) -> dict:
    info = media.probe(paths.video)
    duration, fps = info["duration"], info["video"][0]["fps"]
    cues = subtitles.load_cues(paths.subtitles)
    script = script_parser.parse_script(paths.script, cfg)
    units = script_parser.dialogue_units(script)
    shot_changes = shots.load_or_detect(paths.video, paths.shots_json, cfg, force=redo_shots)

    cue_scene, matches, weights = alignment.align([c.text for c in cues], units, len(script), cfg)
    placed, dropped = boundaries.place_scenes(script, matches, cues, shot_changes, duration, fps, cfg)

    entries = []
    for n, p in enumerate(placed, start=1):
        sc, sm = script[p.scene_idx], matches[p.scene_idx]
        sid = scenes_io.scene_id(film, n)
        entries.append({
            "scene_id": sid,
            "start": p.start,
            "end": p.end,
            "source": "script_alignment",
            "script_heading": sc.heading,
            "match_confidence": sm.confidence if p.anchored else None,
            "windows": [{"window_id": f"{sid}_w0", "start": p.start, "end": p.end}],
            "script_scene_number": sc.number,
            "tag": "credits" if sc.is_credits else None,
            "interpolated": not p.anchored,
        })

    problems = scenes_io.tiling_problems(entries, duration)
    cue_starts = [c.start for c in cues]
    report = {
        "film": film,
        "video": paths.video.name,
        "duration": duration,
        "fps": fps,
        "script_scenes": len(script),
        "script_dialogue_sentences": len(units),
        "subtitle_cues": len(cues),
        "subtitle_cues_matched": int((cue_scene >= 0).sum()),
        "shot_changes": len(shot_changes),
        "scenes_placed": len(entries),
        "tiling_problems": problems,
        "scenes": [
            {"scene_id": e["scene_id"], "script_scene_number": e["script_scene_number"],
             "matched_cues": len(matches[p.scene_idx].cue_indices),
             "matched_sentences": matches[p.scene_idx].matched_units,
             "script_sentences": matches[p.scene_idx].total_units,
             "start_snapped_to_shot_change": p.start_snapped,
             "start_gap_s": p.start_gap_s}
            for e, p in zip(entries, placed)
        ],
        "dropped_scenes": [
            {"script_scene_number": script[idx].number, "heading": script[idx].heading,
             "reason": reason, "script_sentences": matches[idx].total_units,
             "found_out_of_order": alignment.out_of_order_evidence(weights, units, cue_starts, idx, cfg)}
            for idx, reason in dropped
        ],
    }
    if problems:
        raise RuntimeError("Scenes do not tile the film: " + "; ".join(problems))
    scenes_io.write_scenes(paths.segmented_json, entries)
    paths.alignment_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def read_manual_rows(path) -> list[dict]:
    """Rows of a hand-written scene list (lines starting with # are comments)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.lstrip().startswith("#")))
    return [{"start": float(r["start"]), "label": (r.get("label") or "").strip(),
             "tag": (r.get("tag") or "").strip() or None,
             "script_scenes": [int(n) for n in (r.get("script_scenes") or "").split()]} for r in rows]


def manual_entries(film: str, rows: list[dict], duration: float) -> list[dict]:
    """Scenes from a hand-written list: each runs from its start to the next one's start."""
    if not rows:
        raise ValueError("the manual scene list is empty")
    starts = [r["start"] for r in rows]
    if abs(starts[0]) > 1e-3:
        raise ValueError(f"the first scene must start at 0, not {starts[0]}")
    if any(b <= a for a, b in zip(starts, starts[1:])) or starts[-1] >= duration:
        raise ValueError("scene starts must increase and lie inside the film")
    entries = []
    for n, (row, end) in enumerate(zip(rows, starts[1:] + [round(duration, 3)]), start=1):
        sid = scenes_io.scene_id(film, n)
        entries.append({
            "scene_id": sid, "start": row["start"], "end": end, "source": "manual",
            "script_heading": row["label"], "match_confidence": None,
            "windows": [{"window_id": f"{sid}_w0", "start": row["start"], "end": end}],
            "script_scene_number": row["script_scenes"][0] if len(row["script_scenes"]) == 1 else None,
            "script_scene_numbers": row["script_scenes"],
            "tag": row["tag"], "interpolated": False,
        })
    return entries


def segment_manual(film: str, paths: FilmPaths, cfg: dict, redo_shots: bool = False) -> dict:
    if not paths.manual_scenes.exists():
        raise SystemExit(f"Missing {paths.manual_scenes}: the hand-written scene list for '{film}'.")
    info = media.probe(paths.video)
    duration, fps = info["duration"], info["video"][0]["fps"]
    shot_changes = shots.load_or_detect(paths.video, paths.shots_json, cfg, force=redo_shots)
    entries = manual_entries(film, read_manual_rows(paths.manual_scenes), duration)
    problems = scenes_io.tiling_problems(entries, duration)
    cues = subtitles.load_cues(paths.subtitles)
    frame = 1.0 / fps
    report = {
        "film": film, "method": "manual", "scene_list": str(paths.manual_scenes.name),
        "video": paths.video.name, "duration": duration, "fps": fps,
        "subtitle_cues": len(cues), "shot_changes": len(shot_changes),
        "scenes_placed": len(entries), "tiling_problems": problems,
        "scenes": [
            {"scene_id": e["scene_id"],
             "cues": sum(e["start"] <= c.start < e["end"] for c in cues),
             "shots": 1 + sum(e["start"] + frame < t < e["end"] - frame for t in shot_changes),
             "start_on_shot_change": e["start"] < frame or any(abs(t - e["start"]) <= frame for t in shot_changes)}
            for e in entries
        ],
    }
    if problems:
        raise RuntimeError("Scenes do not tile the film: " + "; ".join(problems))
    scenes_io.write_scenes(paths.segmented_json, entries)
    paths.alignment_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def segment(film: str, paths: FilmPaths, cfg: dict, force: bool = False,
            redo_shots: bool = False) -> dict | None:
    """Returns the report, or None if scenes_segmented.json already exists and force is off."""
    if paths.segmented_json.exists() and not (force or redo_shots):
        return None
    method = film_config(cfg, film)["segmentation"]
    if method == "script_alignment":
        return segment_with_script(film, paths, cfg, redo_shots=redo_shots)
    if method == "manual":
        return segment_manual(film, paths, cfg, redo_shots=redo_shots)
    raise SystemExit(f"Segmentation method '{method}' is not built yet (only script_alignment and manual).")
