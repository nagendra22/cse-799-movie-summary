from src import describe_memory as dm

MC = {"max_cast": 12, "story_words": 250}
NOTES = {"cast": [{"id": "P1", "name": "Lasse", "appearance": "curly hair", "about": "a poet"},
                  {"id": "P2", "name": "", "appearance": "long dark hair, leather jacket", "about": "unknown"}],
         "story": "Lasse sits in a cafe."}


def test_first_clip_has_no_notes():
    assert "No notes yet" in dm.build_prompt("Film", [], dm.EMPTY_NOTES)


def test_notes_are_rendered_with_labels_named_or_not():
    text = dm.render_notes(NOTES)
    assert "- P1 (Lasse): curly hair. a poet" in text and "- P2: long dark hair" in text
    assert "Story so far: Lasse sits in a cafe." in text


def test_clip_prompt_carries_subtitles_and_notes():
    prompt = dm.build_prompt("Film", [{"t": 2.0, "text": "Hello."}], NOTES)
    assert "[2 s] Hello." in prompt and "P1 (Lasse)" in prompt


def test_notes_prompt_has_only_past_notes_the_new_description_and_its_subtitles():
    prompt = dm.notes_prompt("Film", NOTES, {"events": "They leave."}, [{"t": 1.0, "text": "Come on, Runa."}], MC)
    assert "They leave." in prompt and "Come on, Runa." in prompt and "P1 (Lasse)" in prompt
    assert "at most 250 words" in prompt and "At most 12 entries" in prompt
