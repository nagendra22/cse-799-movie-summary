"""Shot-change detection with PySceneDetect, cached to shots.json."""
from __future__ import annotations

import json
from pathlib import Path

from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video


def detect_shot_changes(video: Path, cfg: dict, end_time_s: float | None = None) -> list[float]:
    """Return the time (s) of every shot change, i.e. the first frame of each new shot."""
    sd = cfg["shot_detection"]
    if sd["detector"] == "adaptive":
        detector = AdaptiveDetector(min_scene_len=sd["min_shot_len_frames"])
    else:
        detector = ContentDetector(threshold=sd["threshold"], min_scene_len=sd["min_shot_len_frames"])
    stream = open_video(str(video))
    manager = SceneManager()
    manager.add_detector(detector)
    manager.detect_scenes(stream, end_time=end_time_s, show_progress=False)
    shots = manager.get_scene_list()
    # Each shot is (start, end); the start of every shot after the first is a cut.
    return [round(start.seconds, 3) for start, _ in shots[1:]]


def load_or_detect(video: Path, out: Path, cfg: dict, force: bool = False) -> list[float]:
    if out.exists() and not force:
        return json.loads(out.read_text())["shot_changes"]
    cuts = detect_shot_changes(video, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"video": video.name, "settings": cfg["shot_detection"], "shot_changes": cuts}
    out.write_text(json.dumps(payload, indent=1))
    return cuts
