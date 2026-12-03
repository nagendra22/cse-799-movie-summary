from src.alignment import SceneMatch
from src.boundaries import place_scenes
from src.scenes import scene_id, tiling_problems
from src.script_parser import ScriptScene, Utterance
from src.subtitles import Cue


def scene(number, n_lines=10, dialogue=True):
    utts = [Utterance("A", "line", 5)] if dialogue else []
    return ScriptScene(number=number, heading=f"INT. PLACE {number}", n_lines=n_lines, utterances=utts)


def match(idx, cue_indices, first_line=5, last_line=5):
    found = bool(cue_indices)
    return SceneMatch(scene_idx=idx, cue_indices=cue_indices, matched_units=int(found), total_units=1,
                      matched_chars=30.0 if found else 0.0,
                      first_line=first_line if found else None, last_line=last_line if found else None)


def as_entries(placed):
    return [{"scene_id": scene_id("t", n), "start": p.start, "end": p.end} for n, p in enumerate(placed, 1)]


CUES = [Cue(0, 10, 12, "a"), Cue(1, 40, 45, "b"), Cue(2, 60, 62, "c"), Cue(3, 90, 95, "d")]


def test_boundary_snaps_to_shot_change_inside_gap(cfg):
    scenes = [scene(1), scene(2)]
    matches = [match(0, [0, 1]), match(1, [2, 3])]
    placed, dropped = place_scenes(scenes, matches, CUES, [20.0, 50.0, 70.0], 120.0, 25.0, cfg)
    assert dropped == []
    assert [(p.start, p.end) for p in placed] == [(0.0, 50.0), (50.0, 120.0)]   # 50 is the only cut in 45-60
    assert placed[1].start_snapped
    assert tiling_problems(as_entries(placed), 120.0) == []


def test_no_shot_change_in_gap_keeps_interpolated_time_on_frame_grid(cfg):
    scenes = [scene(1), scene(2)]
    matches = [match(0, [0, 1]), match(1, [2, 3])]
    placed, _ = place_scenes(scenes, matches, CUES, [20.0, 70.0], 120.0, 25.0, cfg)
    boundary = placed[1].start
    assert 45.0 <= boundary <= 60.0 and not placed[1].start_snapped
    assert abs(boundary * 25 - round(boundary * 25)) < 1e-6
    assert tiling_problems(as_entries(placed), 120.0) == []


def test_dialogue_free_scene_is_interpolated_between_neighbours(cfg):
    scenes = [scene(1), scene(2, n_lines=10, dialogue=False), scene(3)]
    matches = [match(0, [0]), match(1, []), match(2, [3])]
    placed, dropped = place_scenes(scenes, matches, CUES, [], 120.0, 25.0, cfg)
    assert dropped == []
    assert [p.anchored for p in placed] == [True, False, True]
    assert 12.0 < placed[1].start < placed[1].end < 90.0
    assert tiling_problems(as_entries(placed), 120.0) == []


def test_scene_with_unmatched_dialogue_is_dropped_and_film_still_tiles(cfg):
    scenes = [scene(1), scene(2), scene(3)]
    matches = [match(0, [0, 1]), match(1, []), match(2, [2, 3])]
    placed, dropped = place_scenes(scenes, matches, CUES, [50.0], 120.0, 25.0, cfg)
    assert [idx for idx, _ in dropped] == [1]
    assert [p.scene_idx for p in placed] == [0, 2]
    assert tiling_problems(as_entries(placed), 120.0) == []


def test_dialogue_free_scene_without_room_is_dropped(cfg):
    cues = [Cue(0, 10, 12, "a"), Cue(1, 13, 15, "b")]
    scenes = [scene(1), scene(2, dialogue=False), scene(3)]
    matches = [match(0, [0]), match(1, []), match(2, [1])]
    placed, dropped = place_scenes(scenes, matches, cues, [12.5], 60.0, 25.0, cfg)
    assert [idx for idx, _ in dropped] == [1]
    assert [(p.start, p.end) for p in placed] == [(0.0, 12.5), (12.5, 60.0)]


def test_leading_and_trailing_dialogue_free_scenes(cfg):
    scenes = [scene(1, dialogue=False), scene(2), scene(3, dialogue=False)]
    matches = [match(0, []), match(1, [1, 2]), match(2, [])]
    placed, _ = place_scenes(scenes, matches, CUES, [30.0, 80.0], 120.0, 25.0, cfg)
    assert [(p.start, p.end) for p in placed] == [(0.0, 30.0), (30.0, 80.0), (80.0, 120.0)]


def test_tiling_problems_detects_gap_overlap_and_ends():
    good = [{"scene_id": "a", "start": 0.0, "end": 5.0}, {"scene_id": "b", "start": 5.0, "end": 9.0}]
    assert tiling_problems(good, 9.0) == []
    gap = [{"scene_id": "a", "start": 0.0, "end": 5.0}, {"scene_id": "b", "start": 6.0, "end": 9.0}]
    overlap = [{"scene_id": "a", "start": 0.0, "end": 5.0}, {"scene_id": "b", "start": 4.0, "end": 9.0}]
    assert any("gap" in p for p in tiling_problems(gap, 9.0))
    assert any("overlap" in p for p in tiling_problems(overlap, 9.0))
    assert tiling_problems(good, 10.0) and tiling_problems([{"scene_id": "a", "start": 1.0, "end": 9.0}], 9.0)
