"""Step 2: scene boundaries for one film."""
from __future__ import annotations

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


def segment(film: str, paths: FilmPaths, cfg: dict, force: bool = False,
            redo_shots: bool = False) -> dict | None:
    """Returns the report, or None if scenes_segmented.json already exists and force is off."""
    if paths.segmented_json.exists() and not (force or redo_shots):
        return None
    method = film_config(cfg, film)["segmentation"]
    if method == "script_alignment":
        return segment_with_script(film, paths, cfg, redo_shots=redo_shots)
    raise SystemExit(f"Segmentation method '{method}' is not built yet (only script_alignment).")
