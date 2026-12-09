import pytest

from src import keyframe_interp

SCENES = [{"scene_id": "film_s001", "start": 0.0, "end": 100.0}, {"scene_id": "film_s002", "start": 100.0, "end": 180.0}]


def test_scene_lookup_accepts_short_and_full_ids():
    assert keyframe_interp.scene_by_suffix(SCENES, "s002")["start"] == 100.0
    assert keyframe_interp.scene_by_suffix(SCENES, "film_s001")["end"] == 100.0
    with pytest.raises(SystemExit):
        keyframe_interp.scene_by_suffix(SCENES, "s009")
