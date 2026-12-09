"""Step 4: cut one low-resolution analysis clip per window and write clips.json.

clips.json holds everything the describe step needs (clip file, times in the film, subtitle
text), so that step only has to read the film's clips folder.
"""
from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from . import media, scenes as scenes_io, subtitles
from .config import FilmPaths, film_config


def clip_size(width: int, height: int, sample_aspect_ratio: str | None, short_side: int) -> tuple[int, int]:
    """Output size in square pixels with the short side at `short_side`; both sides even."""
    sar = Fraction(sample_aspect_ratio.replace(":", "/")) if sample_aspect_ratio not in (None, "0:1", "N/A") else Fraction(1)
    display_w = width * sar
    scale = Fraction(short_side) / min(display_w, height)

    def even(x: Fraction) -> int:
        return max(2, 2 * round(x / 2))

    return even(display_w * scale), even(height * scale)


def cues_in_window(cues: list[subtitles.Cue], start: float, end: float) -> list[dict]:
    """Subtitle cues whose midpoint falls in the window, with times relative to the clip."""
    out = []
    for c in cues:
        if start <= (c.start + c.end) / 2 < end:
            out.append({"t": round(max(0.0, c.start - start), 2), "text": c.text})
    return out


def ffmpeg_command(exe: str, video: Path, out: Path, start: float, end: float, size: tuple[int, int],
                   audio_track: int, cc: dict) -> list[str]:
    return [exe, "-nostdin", "-v", "error", "-y",
            "-ss", f"{start:.3f}", "-i", str(video), "-t", f"{end - start:.3f}",
            "-map", "0:v:0", "-map", f"0:a:{audio_track}", "-sn", "-map_metadata", "-1",
            "-vf", f"fps={cc['fps']},scale={size[0]}:{size[1]},setsar=1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cc["video_crf"]), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", str(cc["audio_bitrate"]), "-ar", str(cc["audio_rate_hz"]),
            "-ac", str(cc["audio_channels"]), "-f", "mp4", str(out)]


def _probe_clip(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                          "stream=codec_type,nb_read_packets,duration,width,height,sample_rate", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    info = {}
    for s in json.loads(out)["streams"]:
        if s["codec_type"] == "video":
            info.update(frames=int(s["nb_read_packets"]), width=s["width"], height=s["height"],
                        video_duration=float(s["duration"]))
        elif s["codec_type"] == "audio":
            info.update(audio_duration=float(s["duration"]), audio_rate_hz=int(s["sample_rate"]))
    return info


def cut_clips(film: str, paths: FilmPaths, cfg: dict, force: bool = False, limit: int | None = None) -> dict:
    cc = cfg["clips"]
    exe = media.ffmpeg_exe(cfg)
    video = paths.video
    v = media.probe(video)["video"][0]
    size = clip_size(v["width"], v["height"], v["sample_aspect_ratio"], cc["short_side_px"])
    track = film_config(cfg, film).get("audio_track", 0)
    cues = subtitles.load_cues(paths.subtitles)
    scenes = scenes_io.read_scenes(paths.scenes_json)
    paths.clips_dir.mkdir(parents=True, exist_ok=True)

    todo = [(s, w) for s in scenes for w in s["windows"]]
    if limit:
        todo = todo[:limit]

    def one(item) -> tuple[dict, bool]:
        s, w = item
        out = paths.clips_dir / f"{w['window_id']}.mp4"
        made = False
        if force or not out.exists():
            tmp = out.with_suffix(".part.mp4")
            subprocess.run(ffmpeg_command(exe, video, tmp, w["start"], w["end"], size, track, cc),
                           check=True, capture_output=True, text=True)
            tmp.replace(out)
            made = True
        entry = {"window_id": w["window_id"], "scene_id": s["scene_id"], "file": out.name,
                 "start": w["start"], "end": w["end"], "tag": s.get("tag"),
                 **_probe_clip(out), "subtitles": cues_in_window(cues, w["start"], w["end"])}
        return entry, made

    with ThreadPoolExecutor(max_workers=cc["workers"]) as pool:
        results = list(pool.map(one, todo))
    entries = [e for e, _ in results]
    manifest = {"film": film, "source_video": video.name, "audio_track": track,
                "settings": {k: cc[k] for k in ("fps", "short_side_px", "audio_rate_hz", "audio_channels")},
                "clips": entries}
    if not limit:
        paths.clips_manifest.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"clips": len(entries), "cut_now": sum(m for _, m in results), "size": size, "entries": entries}


def clip_problems(entries: list[dict], cc: dict, tol_s: float = 1.5) -> list[str]:
    """Clips whose length does not match their window, or that lack audio."""
    problems = []
    for e in entries:
        want = e["end"] - e["start"]
        if abs(e.get("video_duration", 0) - want) > tol_s:
            problems.append(f"{e['window_id']}: video is {e.get('video_duration', 0):.1f} s, window is {want:.1f} s")
        if "audio_duration" not in e:
            problems.append(f"{e['window_id']}: no audio stream")
        elif abs(e["audio_duration"] - want) > tol_s:
            problems.append(f"{e['window_id']}: audio is {e['audio_duration']:.1f} s, window is {want:.1f} s")
    return problems
