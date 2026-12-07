import pytest

from src.scenes import tiling_problems
from src.segment import manual_entries, read_manual_rows


def rows(*starts):
    return [{"start": s, "label": f"scene {i}", "tag": None, "script_scenes": [i]} for i, s in enumerate(starts, 1)]


def test_manual_scenes_tile_the_film():
    entries = manual_entries("film", rows(0.0, 25.0, 45.5, 300.0), 734.167)
    assert tiling_problems(entries, 734.167) == []
    assert [e["scene_id"] for e in entries] == ["film_s001", "film_s002", "film_s003", "film_s004"]
    assert entries[-1]["end"] == 734.167 and all(e["source"] == "manual" for e in entries)


def test_manual_scenes_must_start_at_zero_and_increase():
    with pytest.raises(ValueError):
        manual_entries("film", rows(3.0, 25.0), 100.0)
    with pytest.raises(ValueError):
        manual_entries("film", rows(0.0, 50.0, 40.0), 100.0)
    with pytest.raises(ValueError):
        manual_entries("film", rows(0.0, 120.0), 100.0)


def test_manual_list_file_keeps_tags_and_script_scenes(tmp_path):
    f = tmp_path / "scenes.csv"
    f.write_text("# comment\nstart,label,tag,script_scenes\n0.0,Opening,,1\n"
                 "25.0,\"Talk, then a fight\",,5 6 7\n90.0,End credits,credits,\n", encoding="utf-8")
    got = read_manual_rows(f)
    assert [r["start"] for r in got] == [0.0, 25.0, 90.0]
    assert got[1]["label"] == "Talk, then a fight" and got[1]["script_scenes"] == [5, 6, 7]
    assert got[2]["tag"] == "credits" and got[2]["script_scenes"] == []
