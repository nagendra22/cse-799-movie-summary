from src.script_parser import Line, dialogue_units, parse_lines

HEAD, ACTION, DIALOGUE, PAREN, CUE = 86, 108, 180, 216, 252


def sample_lines():
    return [
        Line(200, "VALKAAMA"),                                # title page, before any scene
        Line(HEAD, "1) EXT. PARK – DAY"),
        Line(ACTION, "Runa walks through the park."),
        Line(CUE, "RUNA"),
        Line(DIALOGUE, "Hey! Don't just sneak up behind"),
        Line(DIALOGUE, "me!"),
        Line(CUE, "LASSE (CONT'D)"),
        Line(PAREN, "(smiles)"),
        Line(DIALOGUE, "You were miles away."),
        Line(513, "2"),                                       # page number
        Line(HEAD, "2) * VARIOUS SCENES"),
        Line(ACTION, "A montage with no dialogue."),
        Line(HEAD, "3) *CREDITS"),
    ]


def test_scenes_and_headings(cfg):
    scenes = parse_lines(sample_lines(), cfg)
    assert [s.number for s in scenes] == [1, 2, 3]
    assert scenes[0].heading == "EXT. PARK – DAY"
    assert scenes[1].heading == "* VARIOUS SCENES"
    assert [s.is_credits for s in scenes] == [False, False, True]


def test_dialogue_is_joined_per_speaker(cfg):
    scene = parse_lines(sample_lines(), cfg)[0]
    assert [(u.speaker, u.text) for u in scene.utterances] == [
        ("RUNA", "Hey! Don't just sneak up behind me!"),
        ("LASSE", "You were miles away."),
    ]


def test_parentheticals_action_and_page_numbers_are_not_dialogue(cfg):
    scenes = parse_lines(sample_lines(), cfg)
    text = " ".join(u.text for s in scenes for u in s.utterances)
    assert "smiles" not in text and "walks" not in text and "montage" not in text
    assert scenes[1].utterances == []
    assert scenes[0].n_lines == 7          # the page number is not counted


def test_dialogue_units_split_into_sentences(cfg):
    scenes = parse_lines(sample_lines(), cfg)
    units = dialogue_units(scenes)
    assert [u.text for u in units] == ["Hey!", "Don't just sneak up behind me!", "You were miles away."]
    assert {u.scene_idx for u in units} == {0}
