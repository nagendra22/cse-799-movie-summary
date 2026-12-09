import numpy as np

from src.alignment import align, monotonic_matches, normalise, out_of_order_evidence, weight_matrix
from src.script_parser import Unit


def units_for(*scenes):
    return [Unit(scene_idx=i, line_no=n + 1, text=t) for i, texts in enumerate(scenes) for n, t in enumerate(texts)]


SCENE_A = ["Can I send an email tonight?", "I mean from your laptop."]
SCENE_B = ["Why don't you want to show me your poems?", "They are not finished yet."]
SCENE_C = ["Where is the old lighthouse keeper?", "He left for the north last winter."]


def test_normalise():
    assert normalise("Don’t  just—sneak UP!") == "dont just sneak up"


def test_fuzzy_match_tolerates_small_differences(cfg):
    w = weight_matrix(["I mean, from your laptop?", "Totally unrelated words here"], SCENE_A, cfg)
    assert w[0, 1] > 0
    assert not w[1].any()


def test_short_lines_are_ignored(cfg):
    assert not weight_matrix(["Yes."], ["Yes.", "Yes, of course I will."], cfg).any()


def test_monotonic_matches_drops_out_of_order_match():
    # cue0 fits unit2, cue1 fits unit0 (weaker), cue2 fits unit3: keeping cue1 would go backwards.
    w = np.zeros((3, 4), dtype=np.float32)
    w[0, 2], w[1, 0], w[2, 3] = 30, 10, 30
    assert [(c, u) for c, u, _ in monotonic_matches(w)] == [(0, 2), (2, 3)]


def test_align_assigns_cues_to_scenes_in_order(cfg):
    units = units_for(SCENE_A, SCENE_B, SCENE_C)
    cues = ["Can I send an email tonight?", "I mean from your laptop?", "Something improvised on set",
            "Where is the old lighthouse keeper?", "He left for the north last winter."]
    cue_scene, matches, _ = align(cues, units, 3, cfg)
    assert cue_scene.tolist() == [0, 0, -1, 2, 2]
    assert matches[0].confidence == 1.0
    assert matches[1].cue_indices == [] and matches[1].total_units == 2     # scene B was cut
    assert matches[2].first_line == 1 and matches[2].last_line == 2


def test_scene_needs_enough_evidence(cfg):
    units = units_for(SCENE_A, ["Good morning.", "A much longer line that never appears in the film."], SCENE_C)
    cues = ["Can I send an email tonight?", "Good morning.", "Where is the old lighthouse keeper?"]
    cue_scene, matches, _ = align(cues, units, 3, cfg)
    assert cue_scene.tolist() == [0, -1, 2]            # 12 matched characters is under the minimum
    assert matches[1].cue_indices == []


def test_moved_scene_is_reported(cfg):
    units = units_for(SCENE_A, SCENE_B, SCENE_C)
    # Scene B's dialogue is spoken after scene C's: the in-order alignment cannot keep both.
    cues = SCENE_A + SCENE_C + SCENE_B
    cue_scene, matches, weights = align(cues, units, 3, cfg)
    lost = [m.scene_idx for m in matches if not m.cue_indices]
    assert len(lost) == 1
    evidence = out_of_order_evidence(weights, units, [float(i * 10) for i in range(6)], lost[0], cfg)
    assert evidence is not None and evidence["cues"] == 2
