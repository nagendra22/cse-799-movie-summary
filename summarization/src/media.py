"""ffprobe wrapper: basic facts about a video file."""
from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path


def probe(video: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    raw = json.loads(out)
    info: dict = {
        "file": video.name,
        "size_bytes": int(raw["format"]["size"]),
        "duration": float(raw["format"]["duration"]),
        "container": raw["format"]["format_long_name"],
        "video": [], "audio": [], "subtitles": [],
    }
    for s in raw["streams"]:
        tags = s.get("tags", {})
        base = {"codec": s.get("codec_name"), "language": tags.get("language"), "title": tags.get("title")}
        if s["codec_type"] == "video":
            info["video"].append({
                **base,
                "width": s["width"], "height": s["height"],
                "sample_aspect_ratio": s.get("sample_aspect_ratio"),
                "display_aspect_ratio": s.get("display_aspect_ratio"),
                "fps": float(Fraction(s["r_frame_rate"])),
            })
        elif s["codec_type"] == "audio":
            info["audio"].append({**base, "channels": s.get("channels"),
                                  "sample_rate": int(s.get("sample_rate", 0))})
        elif s["codec_type"] == "subtitle":
            info["subtitles"].append(base)
    return info


def ffmpeg_exe(cfg: dict) -> str:
    """Path of an ffmpeg that can decode and encode H.264/AAC and has the scale filter.

    Order: MOVIESUM_FFMPEG environment variable, `ffmpeg.binary` in config.yaml, then the
    static build shipped by the imageio-ffmpeg package, then whatever `ffmpeg` is on PATH.
    (The Thor's system ffmpeg is a cut-down NVIDIA build and cannot do this.)
    """
    import os

    chosen = os.environ.get("MOVIESUM_FFMPEG") or (cfg.get("ffmpeg") or {}).get("binary") or "auto"
    if chosen != "auto":
        return chosen
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"
