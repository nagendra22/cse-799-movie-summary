"""Tests for reelmo.zero_shot (no language model needed; fast)."""
import numpy as np

import pytest

from reelmo.zero_shot import EARLIER_WORDS, build_question, chatml, rate

LABELS = ("joy", "fear", "sadness")


def test_question_shows_the_window_and_the_most_recent_earlier_dialogue():
    earlier = [f"line {i} " + "word " * 99 for i in range(20)]           # 101 words each
    q = build_question(earlier, ["Hello.", "Run!"], LABELS)
    assert "Hello.\nRun!" in q and q.rstrip().endswith("joy\nfear\nsadness")
    shown = [l.strip() for l in q.splitlines() if l.startswith("line ")]
    assert shown == [l.strip() for l in earlier[-(EARLIER_WORDS // 101):]]  # the latest ones, in film order
    assert "a clip from a film" not in q and "a clip from a film" in build_question([], [], LABELS, watching=True)


def test_question_says_so_when_there_is_no_dialogue():
    q = build_question([], [], LABELS)
    assert "(nobody speaks)" in q and "(none: the film has just started)" in q


def test_chatml_ends_where_the_model_starts_to_answer():
    assert chatml("Q?").endswith("<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\n")


class Tok:
    """One token per character."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class Model:
    """Finds digit d ten times as likely as the others, d = number of tokens read so far, modulo 10."""
    def __init__(self):
        self.read = []

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        import torch
        seen = (past_key_values or 0) + input_ids.shape[1]
        self.read.append("".join(chr(int(c)) for c in input_ids[0]))
        logits = torch.zeros(1, input_ids.shape[1], 128)
        logits[0, -1, ord(str(seen % 10))] = float(np.log(10))
        return type("Out", (), {"logits": logits, "past_key_values": seen})()


def test_rate_asks_one_emotion_at_a_time_and_writes_the_likeliest_digit_into_the_answer():
    pytest.importorskip("torch")
    model = Model()
    got = rate(model, Tok(), "Q", ("joy", "fear"), device="cpu")
    start = len(chatml("Q") + "joy: ")
    d1, d2 = start % 10, (start + len("1\nfear: ")) % 10
    assert model.read == [chatml("Q") + "joy: ", f"{d1}\nfear: "]
    for value, d in zip(got, (d1, d2)):
        assert np.isclose(value, (10 * d + (45 - d)) / 19)       # ten parts on d, one on each other digit


def test_with_a_clip_the_first_step_gets_the_clip_and_later_steps_do_not():
    pytest.importorskip("torch")
    from reelmo.zero_shot import chatml_ids

    class ClipModel(Model):
        def __init__(self):
            super().__init__()
            self.extras = []

        def __call__(self, input_ids, past_key_values=None, use_cache=True, **extra):
            self.extras.append(extra)
            return super().__call__(input_ids, past_key_values, use_cache)

    ids = chatml_ids(Tok(), "Q", clip_ids=[7, 7, 7])
    text = "".join(chr(c) for c in ids)
    assert text.index("<|vision_bos|>") < text.index("\x07\x07\x07") < text.index("<|vision_eos|>Q<|im_end|>")
    model = ClipModel()
    rate(model, Tok(), "Q", ("joy", "fear"), device="cpu", clip_ids=[7, 7, 7], clip_kwargs={"use_audio_in_video": True})
    assert model.extras[0]["use_audio_in_video"] and model.extras[0]["attention_mask"].shape == (1, len(ids) + len("joy: "))
    assert model.extras[1] == {}
