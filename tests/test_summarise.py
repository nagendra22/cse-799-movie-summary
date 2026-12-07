import pytest

from src import summarise as sm


def scenes(lengths, credits_last=False):
    out, t = [], 0.0
    for i, n in enumerate(lengths, start=1):
        out.append({"scene_id": f"film_s{i:03d}", "start": t, "end": t + n,
                    "tag": "credits" if credits_last and i == len(lengths) else None})
        t += n
    return out


def test_budget_takes_highest_scores_first_and_returns_story_order():
    sc = scenes([100, 100, 100, 100])
    chosen = sm.fill_budget(sc, {"s001": 3, "s002": 9, "s003": 5, "s004": 8}, 200)
    assert [sm.short(s["scene_id"]) for s in chosen] == ["s002", "s004"]


def test_scene_that_does_not_fit_is_skipped_and_credits_never_taken():
    sc = scenes([300, 50, 60, 40], credits_last=True)
    chosen = sm.fill_budget(sc, {"s001": 10, "s002": 5, "s003": 4, "s004": 10}, 120)
    assert [sm.short(s["scene_id"]) for s in chosen] == ["s002", "s003"]
    assert sum(s["end"] - s["start"] for s in chosen) <= 120


def test_plan_round_trip_and_validation(tmp_path):
    sc = scenes([100, 100, 100])
    by = {sm.short(s["scene_id"]): s for s in sc}
    p = tmp_path / "plan.txt"
    sm.write_plan(p, [("s001", 0.0, 100.0), ("s003", 220.0, 260.5)], by, ["test"], {"s001": "score 9: x"})
    assert sm.read_plan(p, by) == [("s001", 0.0, 100.0), ("s003", 220.0, 260.5)]
    for bad in ["s009\n", "s001 50-150\n", "s002\ns001\n"]:
        p.write_text(bad)
        with pytest.raises(ValueError):
            sm.read_plan(p, by)


def test_must_keep_scenes_are_taken_first_whatever_their_score():
    sc = scenes([100, 100, 100, 100])
    chosen = sm.fill_budget(sc, {"s001": 9, "s002": 1, "s003": 8, "s004": 7}, 200, must_keep=["s002"])
    assert [sm.short(s["scene_id"]) for s in chosen] == ["s001", "s002"]
    over = sm.fill_budget(sc, {"s001": 9, "s002": 1, "s003": 8, "s004": 7}, 150, must_keep=["s002", "s004"])
    assert [sm.short(s["scene_id"]) for s in over] == ["s002", "s004"]      # kept even when over budget


def windows(lengths):
    out, t = [], 0.0
    for n in lengths:
        out.append({"start": t, "end": t + n})
        t += n
    return out


def test_shrink_keeps_the_key_part_and_drops_the_far_end_first():
    w = windows([60] * 6)
    assert sm.shrink_to_limit(w, 0, 5, 4, 180) == (3, 5)        # key near the end: drop from the start
    assert sm.shrink_to_limit(w, 0, 5, 1, 180) == (0, 2)        # key near the start: drop from the end
    assert sm.shrink_to_limit(w, 2, 3, 2, 180) == (2, 3)        # already fits
    assert sm.shrink_to_limit(w, 3, 4, 0, 60) == (0, 0)         # key outside the choice: the key wins


def test_trimmed_lengths_are_used_when_filling_the_budget():
    sc = scenes([600, 100, 100])
    chosen = sm.fill_budget(sc, {"s001": 9, "s002": 5, "s003": 4}, 250, lengths={"s001": 120})
    assert [sm.short(s["scene_id"]) for s in chosen] == ["s001", "s002"]


def curve(levels, step=30):
    return [{"start": i * step, "end": (i + 1) * step} for i in range(len(levels))], levels


def test_mean_level_weights_windows_by_overlap():
    w, x = curve([0.0, 2.0, 4.0])
    assert sm.mean_level(w, x, 15, 60) == pytest.approx((15 * 0 + 30 * 2) / 45)
    assert sm.mean_level(w, x, 200, 300) is None


def test_best_stretch_has_the_limit_length_and_the_highest_level():
    w, x = curve([0, 0, 5, 5, 0, 1, 1, 1])
    assert sm.best_stretch(w, x, 0, 240, 60) == (60, 120)
    assert sm.best_stretch(w, x, 10, 50, 60) == (10, 50)          # shorter than the limit: whole
    a, b = sm.best_stretch(w, x, 130, 240, 90)
    assert b - a == 90 and 130 <= a and b <= 240


def test_snap_moves_only_to_a_shot_change_nearby():
    assert sm.snap(100.0, [98.5, 110.0], 0, 200) == 98.5
    assert sm.snap(100.0, [90.0, 110.0], 0, 200) == 100.0
    assert sm.snap(100.0, [98.5], 99, 200) == 100.0


def test_rank_share_runs_from_0_to_1_and_ties_share_a_rank():
    assert sm.rank_share({"a": 5, "b": 9, "c": 5, "d": 1}) == {"d": 0.0, "a": 0.5, "c": 0.5, "b": 1.0}


def test_mix_uses_ranks_so_the_scale_of_the_emotion_values_does_not_matter():
    story = {"a": 9, "b": 5, "c": 1}
    small, large = {"a": 0.2, "b": 0.3, "c": 0.1}, {"a": 20, "b": 300, "c": 1}
    assert sm.mix_scores(story, small, 2 / 3) == sm.mix_scores(story, large, 2 / 3)
    m = sm.mix_scores(story, small, 2 / 3)
    assert m["a"] > m["b"] > m["c"]                      # story leads
    assert sm.mix_scores(story, small, 0.0)["b"] == 1.0   # emotion only


def test_script_scene_split_over_several_scenes_maps_to_all_of_them():
    from src.summarise import scenes_by_script_number
    scenes = [{"scene_id": "f_s001", "parts": [{"script_scene_number": 1, "script_scene_numbers": [1]}]},
              {"scene_id": "f_s002", "parts": [{"script_scene_number": None, "script_scene_numbers": [2, 3]}]},
              {"scene_id": "f_s003", "parts": [{"script_scene_number": 3, "script_scene_numbers": [3]}]},
              {"scene_id": "f_s004", "parts": [{"script_scene_number": 4}]}]      # older scenes.json
    got = {n: [s["scene_id"] for s in ss] for n, ss in scenes_by_script_number(scenes).items()}
    assert got == {1: ["f_s001"], 2: ["f_s002"], 3: ["f_s002", "f_s003"], 4: ["f_s004"]}
