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
