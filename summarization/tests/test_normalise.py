import random

from src import normalise as norm
from src.scenes import tiling_problems

NC = {"min_scene_s": 10, "max_scene_s": 75, "max_window_s": 60, "window_overlap_s": 5, "window_snap_s": 8}


def make_scenes(lengths, credits_last=False):
    scenes, t = [], 0.0
    for i, length in enumerate(lengths, start=1):
        scenes.append({"scene_id": f"film_s{i:03d}", "start": t, "end": t + length, "source": "script_alignment",
                       "script_heading": f"H{i}", "match_confidence": 0.5, "script_scene_number": i,
                       "tag": "credits" if credits_last and i == len(lengths) else None, "interpolated": False})
        t += length
    return scenes


def parts(scenes):
    return [[p["segmented_id"].rsplit("_s", 1)[1] for p in s["parts"]] for s in scenes]


def test_short_scene_joins_its_shorter_neighbour():
    out = norm.build_scenes("film", make_scenes([100, 4, 30, 50]), [], NC)
    assert parts(out) == [["001"], ["002", "003"], ["004"]]
    assert out[1]["script_heading"] == "H3"  # heading of the longest part


def test_run_of_short_scenes_is_merged_until_long_enough():
    out = norm.build_scenes("film", make_scenes([40, 3, 3, 3, 80]), [], NC)
    assert all(s["end"] - s["start"] >= NC["min_scene_s"] for s in out)
    assert [p for group in parts(out) for p in group] == ["001", "002", "003", "004", "005"]


def test_merging_keeps_the_tiling_and_renumbers_ids():
    rng = random.Random(1)
    for _ in range(50):
        segmented = make_scenes([rng.choice([2, 5, 9, 12, 40, 90, 300]) for _ in range(rng.randint(1, 30))])
        out = norm.build_scenes("film", segmented, [], NC)
        assert tiling_problems(out, segmented[-1]["end"]) == []
        assert [s["scene_id"] for s in out] == [f"film_s{i:03d}" for i in range(1, len(out) + 1)]
        assert len(out) == 1 or all(s["end"] - s["start"] >= NC["min_scene_s"] for s in out)


def test_short_scene_avoids_merging_into_credits():
    out = norm.build_scenes("film", make_scenes([200, 5, 20], credits_last=True), [], NC)
    assert parts(out) == [["001", "002"], ["003"]]
    assert out[0]["tag"] is None and out[1]["tag"] == "credits"


def test_scene_at_the_limit_is_one_window():
    assert norm.split_into_windows(10.0, 85.0, [], NC) == [(10.0, 85.0)]


def test_long_scene_windows_overlap_and_respect_the_maximum():
    rng = random.Random(2)
    for _ in range(200):
        start = rng.uniform(0, 500)
        end = start + rng.uniform(75.1, 900)
        shots = sorted(rng.uniform(start, end) for _ in range(rng.randint(0, 80)))
        ws = norm.split_into_windows(start, end, shots, NC)
        assert ws[0][0] == start and ws[-1][1] == end
        assert all(b - a <= NC["max_window_s"] + 1e-3 for a, b in ws)
        assert all(b - a >= NC["min_scene_s"] for a, b in ws)
        for (_, a_end), (b_start, _) in zip(ws, ws[1:]):
            assert abs((a_end - b_start) - NC["window_overlap_s"]) < 1e-3


def test_window_end_snaps_to_a_nearby_shot_change():
    # 100 s scene: two windows, ideal first end at 52.5 s; a cut at 50 s is within reach.
    assert norm.split_into_windows(0.0, 100.0, [20.0, 50.0, 90.0], NC) == [(0.0, 50.0), (45.0, 100.0)]
    # No cut near the ideal end: fall back to the ideal end.
    assert norm.split_into_windows(0.0, 100.0, [20.0, 90.0], NC) == [(0.0, 52.5), (47.5, 100.0)]


def test_window_problems_reports_a_window_that_does_not_span_the_scene():
    scenes = norm.build_scenes("film", make_scenes([200]), [], NC)
    assert norm.window_problems(scenes, NC) == []
    scenes[0]["windows"][-1]["end"] -= 2
    assert norm.window_problems(scenes, NC)
