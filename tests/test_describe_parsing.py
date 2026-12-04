import json

import numpy as np
import pytest

from src import describe

GOOD = {"characters": ["a man", "a man", "Runa"], "location": "kitchen", "events": "They talk.",
        "state_change": "No change.", "tone": "calm", "dialogue_summary": "Small talk."}


def test_reply_with_text_around_the_json_is_parsed_and_characters_deduplicated():
    got = describe.parse_description("Here you go:\n```json\n" + json.dumps(GOOD) + "\n```")
    assert got["characters"] == ["a man", "Runa"] and got["location"] == "kitchen"


def test_reply_with_escaped_quotes_is_parsed():
    assert describe.parse_description(json.dumps(GOOD).replace('"', '\\"'))["tone"] == "calm"


@pytest.mark.parametrize("reply", ["no json here", '{"characters": ["a"]}', '{"characters": ["a", "b"'])
def test_incomplete_replies_are_rejected(reply):
    assert describe.parse_description(reply) is None


def test_pooling_uses_only_the_right_positions():
    hidden = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 4.0], [0.0, 8.0]], dtype=np.float32)
    ids = np.array([7, 5, 6, 9])  # 5 = video token, 6 = audio token
    p = describe.pool(hidden, ids, video_id=5, audio_id=6)
    assert p["video_mean"].tolist() == [3.0, 0.0] and p["audio_mean"].tolist() == [0.0, 4.0]
    assert p["media_mean"].tolist() == [1.5, 2.0] and p["all_mean"].tolist() == [1.0, 3.0]
    assert p["last_token"].tolist() == [0.0, 8.0]


def test_prompt_includes_subtitles_with_clip_times():
    prompt = describe.build_prompt("Film", [{"t": 4.6, "text": "Hello there."}])
    assert "[5 s] Hello there." in prompt
    assert "no subtitles" in describe.build_prompt("Film", [])
