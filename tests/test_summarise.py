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
