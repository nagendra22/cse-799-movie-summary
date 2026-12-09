import json

import numpy as np

from src import merge_windows as mw, synopsis as syn
from src.config import FilmPaths


def window(wid, start, end, events="e"):
    return {"window_id": wid, "start": start, "end": end, "characters": ["a man"], "location": "loc",
            "events": events, "state_change": "No change.", "tone": "calm", "dialogue_summary": "No dialogue."}


def scene(sid, bounds):
    return {"scene_id": sid, "start": bounds[0][0], "end": bounds[-1][1],
            "windows": [{"window_id": f"{sid}_w{i}", "start": a, "end": b} for i, (a, b) in enumerate(bounds)]}


def test_single_window_scene_is_copied_without_calling_the_model():
    s = scene("film_s001", [(0, 40)])
    win = {"film_s001_w0": window("film_s001_w0", 0, 40, "only part")}

    def ask(prompt):
        raise AssertionError("model must not be called")

    desc, how = mw.merge_scene(s, win, "Film", ask)
    assert how == "single" and desc["events"] == "only part"
    assert list(desc) == ["scene_id", *mw.FIELDS]


def test_multi_window_scene_sends_every_part_in_order():
    s = scene("film_s002", [(0, 60), (55, 110)])
    win = {"film_s002_w0": window("film_s002_w0", 0, 60, "first half"),
           "film_s002_w1": window("film_s002_w1", 55, 110, "second half")}
    seen = {}

    def ask(prompt):
        seen["prompt"] = prompt
        return {**{k: "x" for k in mw.FIELDS}, "characters": ["a man"], "events": "both halves"}

    desc, how = mw.merge_scene(s, win, "Film", ask)
    assert how == "merged" and desc["events"] == "both halves"
    assert seen["prompt"].index("first half") < seen["prompt"].index("second half")


def test_windows_without_a_valid_description_are_left_out():
    s = scene("film_s003", [(0, 60), (55, 110)])
    bad = window("film_s003_w1", 55, 110)
    bad["events"] = None
    win = {"film_s003_w0": window("film_s003_w0", 0, 60, "good part"), "film_s003_w1": bad}
    desc, how = mw.merge_scene(s, win, "Film", lambda p: 1 / 0)
    assert how == "single" and desc["events"] == "good part"
    assert mw.merge_scene(s, {}, "Film", lambda p: 1 / 0)[1] == "missing"


def test_scene_embedding_is_the_mean_of_its_windows(tmp_path):
    paths = FilmPaths(film="film", data_root=tmp_path, notes=tmp_path)
    wdir = paths.outputs_dir / "embeddings" / "windows"
    wdir.mkdir(parents=True)
    np.savez(wdir / "film_s001_w0.npz", media_mean=np.array([1.0, 3.0], dtype=np.float32))
    np.savez(wdir / "film_s001_w1.npz", media_mean=np.array([3.0, 5.0], dtype=np.float32))
    assert mw.average_embeddings(paths, [scene("film_s001", [(0, 60), (55, 110)])]) == 1
    got = np.load(paths.outputs_dir / "embeddings" / "scenes" / "film_s001.npz")["media_mean"]
    assert got.tolist() == [2.0, 4.0]
    assert (wdir / "film_s001_w0.npz").exists()


def test_citation_check_finds_missing_and_unknown_scene_ids():
    sentences = [{"paragraph": 1, "text": "A.", "scenes": ["s001"]},
                 {"paragraph": 1, "text": "B.", "scenes": []},
                 {"paragraph": 2, "text": "C.", "scenes": ["s099"]}]
    problems = syn.citation_problems(sentences, {"s001", "s002"})
    assert len(problems) == 2 and "sentence 2" in problems[0] and "s099" in problems[1]
    assert syn.citation_problems(sentences[:1], {"s001"}) == []


def test_synopsis_markdown_keeps_paragraphs_and_citations():
    sentences = [{"paragraph": 1, "text": "A man arrives.", "scenes": ["s001", "s002"]},
                 {"paragraph": 2, "text": "He leaves.", "scenes": ["s003"]}]
    assert syn.render_markdown(sentences) == "A man arrives. [s001, s002]\n\nHe leaves. [s003]"


def test_scene_block_lists_scenes_with_short_ids_and_marks_credits():
    d = [{"scene_id": "film_s001", **{k: "x" for k in mw.FIELDS}}, {"scene_id": "film_s002", **{k: "x" for k in mw.FIELDS}}]
    by_id = {"film_s001": {"start": 0, "end": 30, "tag": None}, "film_s002": {"start": 30, "end": 50, "tag": "credits"}}
    lines = syn.scenes_block(d, by_id).splitlines()
    assert lines[0].startswith("s001, 30 s: ") and lines[1].startswith("s002 (credits), 20 s: ")
    assert json.loads(lines[0].split(": ", 1)[1])["events"] == "x"
