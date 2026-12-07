"""Human-readable outputs for checking a segmentation: table, histogram, contact sheet."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from .config import FilmPaths  # noqa: E402
from .inspect_film import hms  # noqa: E402
from .scenes import read_scenes  # noqa: E402


def length_stats(scenes: list[dict], cfg: dict) -> dict:
    lengths = [s["end"] - s["start"] for s in scenes]
    nc = cfg["normalise"]
    return {
        "count": len(lengths),
        "mean": statistics.mean(lengths),
        "median": statistics.median(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "under_min": sum(x < nc["min_scene_s"] for x in lengths),
        "over_max": sum(x > nc["max_scene_s"] for x in lengths),
    }


def write_table(film: str, paths: FilmPaths, cfg: dict) -> Path:
    scenes = read_scenes(paths.segmented_json)
    report = json.loads(paths.alignment_report.read_text(encoding="utf-8"))
    detail = {d["scene_id"]: d for d in report["scenes"]}
    st = length_stats(scenes, cfg)
    nc = cfg["normalise"]
    if report.get("method") == "manual":
        return _write_manual_table(film, paths, scenes, report, st, nc)

    out = [f"# {film}: segmentation", "",
           f"- Scenes: {st['count']} (from {report['script_scenes']} script scenes; "
           f"{len(report['dropped_scenes'])} dropped)",
           f"- Length: mean {st['mean']:.0f} s, median {st['median']:.0f} s, "
           f"shortest {st['min']:.0f} s, longest {st['max']:.0f} s",
           f"- Under {nc['min_scene_s']} s: {st['under_min']}. Over {nc['max_scene_s']} s: {st['over_max']}",
           f"- Subtitle cues matched to the script: {report['subtitle_cues_matched']} of {report['subtitle_cues']}",
           f"- Shot changes detected: {report['shot_changes']}",
           f"- Tiling check: {'PASS' if not report['tiling_problems'] else 'FAIL'}", "",
           "## Scenes", "",
           "Confidence is the share of the scene's script sentences found in the subtitles. "
           "Gap is the width of the dialogue-free stretch the scene's start was chosen from: "
           "the wider it is, the less certain the start.", "",
           "| Scene | Script # | Start | End | Length (s) | Heading | Confidence | Cues | Gap (s) | On shot change |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in scenes:
        d = detail[s["scene_id"]]
        conf = "interpolated" if s["interpolated"] else f"{s['match_confidence']:.2f}"
        heading = s["script_heading"] + (" [credits]" if s["tag"] == "credits" else "")
        out.append(f"| {s['scene_id'].rsplit('_', 1)[1]} | {s['script_scene_number']} | {hms(s['start'])} | "
                   f"{hms(s['end'])} | {s['end'] - s['start']:.0f} | {heading} | {conf} | "
                   f"{d['matched_cues']} | {d['start_gap_s']:.0f} | "
                   f"{'yes' if d['start_snapped_to_shot_change'] else 'NO'} |")

    out += ["", "## Script scenes not placed in the film", ""]
    if report["dropped_scenes"]:
        out += ["| Script # | Heading | Script sentences | Reason | Dialogue found elsewhere |", "|---|---|---|---|---|"]
        for d in report["dropped_scenes"]:
            ev = d["found_out_of_order"]
            where = (f"{ev['cues']} cues between {hms(ev['first_time'])} and {hms(ev['last_time'])}"
                     if ev else "no")
            out.append(f"| {d['script_scene_number']} | {d['heading']} | {d['script_sentences']} | "
                       f"{d['reason']} | {where} |")
    else:
        out.append("None.")
    target = paths.notes / f"{film}_segmentation.md"
    target.write_text("\n".join(out) + "\n", encoding="utf-8")
    return target


def _write_manual_table(film: str, paths: FilmPaths, scenes: list[dict], report: dict, st: dict, nc: dict) -> Path:
    detail = {d["scene_id"]: d for d in report["scenes"]}
    out = [f"# {film}: segmentation", "",
           f"- Method: MANUAL. Scene starts are read from `data/annotations/{film}/{report['scene_list']}`, "
           "written by hand; nothing here is detected by the pipeline except the shot changes.",
           f"- Scenes: {st['count']}",
           f"- Length: mean {st['mean']:.0f} s, median {st['median']:.0f} s, "
           f"shortest {st['min']:.0f} s, longest {st['max']:.0f} s",
           f"- Under {nc['min_scene_s']} s: {st['under_min']}. Over {nc['max_scene_s']} s: {st['over_max']}",
           f"- Shot changes detected: {report['shot_changes']}",
           f"- Tiling check: {'PASS' if not report['tiling_problems'] else 'FAIL'}", "",
           "## Scenes", "",
           "| Scene | Start | End | Start (s) | Length (s) | What happens | Script scenes | Shots | Subtitle cues | On shot change |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in scenes:
        d = detail[s["scene_id"]]
        label = s["script_heading"] + (" [credits]" if s["tag"] == "credits" else "")
        nums = " ".join(str(n) for n in s.get("script_scene_numbers") or []) or "-"
        out.append(f"| {s['scene_id'].rsplit('_', 1)[1]} | {hms(s['start'])} | {hms(s['end'])} | {s['start']:.3f} | "
                   f"{s['end'] - s['start']:.0f} | {label} | {nums} | {d['shots']} | {d['cues']} | "
                   f"{'yes' if d['start_on_shot_change'] else 'NO'} |")
    target = paths.notes / f"{film}_segmentation.md"
    target.write_text("\n".join(out) + "\n", encoding="utf-8")
    return target


def write_histogram(film: str, paths: FilmPaths, cfg: dict) -> Path:
    scenes = read_scenes(paths.segmented_json)
    lengths = [s["end"] - s["start"] for s in scenes]
    nc = cfg["normalise"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths, bins=range(0, int(max(lengths)) + 30, 30), color="#4c72b0", edgecolor="white")
    ax.axvline(nc["min_scene_s"], color="#888888", linestyle="--", linewidth=1)
    ax.axvline(nc["max_scene_s"], color="#888888", linestyle="--", linewidth=1)
    ax.set_xlabel("Scene length (s), 30 s bins")
    ax.set_ylabel("Scenes")
    ax.set_title(f"{film}: scene lengths before normalisation "
                 f"(dashed: {nc['min_scene_s']} s and {nc['max_scene_s']} s limits)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    target = paths.notes / f"{film}_scene_lengths.png"
    fig.savefig(target, dpi=130)
    plt.close(fig)
    return target


def _frame(cap: cv2.VideoCapture, t: float, fps: float, size: tuple[int, int]) -> Image.Image:
    """The frame at time t, resized to `size` (which also corrects non-square pixels)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(t * fps)))
    ok, frame = cap.read()
    if not ok:
        return Image.new("RGB", size, "#cc0000")
    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def write_contact_sheet(film: str, paths: FilmPaths, fps: float, columns: int = 4) -> Path:
    """One cell per scene: its first frame (left) and last frame (right)."""
    scenes = read_scenes(paths.segmented_json)
    cap = cv2.VideoCapture(str(paths.video))
    thumb, label_h, pad = (240, 135), 34, 8
    cell_w, cell_h = thumb[0] * 2 + pad, thumb[1] + label_h + pad
    rows = -(-len(scenes) // columns)
    sheet = Image.new("RGB", (columns * cell_w + pad, rows * cell_h + pad), "white")
    draw = ImageDraw.Draw(sheet)
    # matplotlib ships DejaVu Sans, which has the accented letters and dashes in script headings.
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 12)
    for i, s in enumerate(scenes):
        x, y = pad + (i % columns) * cell_w, pad + (i // columns) * cell_h
        label = (f"{s['scene_id'].rsplit('_', 1)[1]}  {hms(s['start'])}-{hms(s['end'])}  "
                 f"({s['end'] - s['start']:.0f} s)")
        draw.text((x, y), label, fill="black", font=font)
        draw.text((x, y + 15), s["script_heading"][:62], fill="#555555", font=font)
        sheet.paste(_frame(cap, s["start"], fps, thumb), (x, y + label_h))
        sheet.paste(_frame(cap, s["end"] - 1.0 / fps, fps, thumb), (x + thumb[0], y + label_h))
    cap.release()
    target = paths.scenes_dir / "contact_sheet.jpg"
    sheet.save(target, quality=88)
    return target
