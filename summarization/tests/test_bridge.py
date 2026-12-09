import pytest

from src import bridge

SCENES = [{"scene_id": "film_s001", "start": 0.0, "end": 100.0}, {"scene_id": "film_s002", "start": 100.0, "end": 180.0}]


def test_scene_lookup_accepts_short_and_full_ids():
    assert bridge.scene_by_suffix(SCENES, "s002")["start"] == 100.0
    assert bridge.scene_by_suffix(SCENES, "film_s001")["end"] == 100.0
    with pytest.raises(SystemExit):
        bridge.scene_by_suffix(SCENES, "s009")


def test_anchor_seek_times_select_last_frame_of_a_and_first_frame_of_b():
    fps = 25
    ta, tb = bridge.anchor_times(SCENES[0], SCENES[1], fps)
    frames = [i / fps for i in range(0, 180 * fps)]
    first_at_or_after = lambda t: min(f for f in frames if f >= t - 1e-9)  # noqa: E731
    assert first_at_or_after(ta) == pytest.approx(100.0 - 1 / fps)   # last frame inside scene 1
    assert first_at_or_after(tb) == pytest.approx(100.0)             # first frame of scene 2


def test_prompt_names_both_locations_and_survives_missing_descriptions():
    p = bridge.build_prompt({"location": "a kitchen"}, {"location": "a lake shore", "events": "A man waits. He leaves."})
    assert "a kitchen" in p and "a lake shore" in p and "A man waits." in p and "He leaves" not in p
    assert bridge.build_prompt(None, None)
