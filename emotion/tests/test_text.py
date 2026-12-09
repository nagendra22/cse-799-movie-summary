"""Tests for reelmo.subtitles and reelmo.text_features (no language model needed; fast)."""
import numpy as np
import pytest

from reelmo.subtitles import cue_seconds, parse_srt, per_second
from reelmo.text_features import embed_cues, pieces, tokenize_cues

SRT = ("﻿1\r\n00:00:03,540 --> 00:00:04,950\r\nThe News <i>Never</i> Ends.\r\n\r\n"
       "2\r\n00:00:05,120 --> 00:00:07,040\r\n- Two lines\r\n- of text\r\n\r\n"
       "3\r\n00:00:08,000 --> 00:00:08,000\r\nno duration\r\n\r\n"
       "4\r\n00:01:00,5 --> 00:01:02,000\r\n{\\an8}\r\n\r\n"
       "5\r\n01:00:00,000 --> 01:00:01,500\r\nLate.\r\n")


def test_parse_srt_reads_times_and_cleans_text(tmp_path):
    p = tmp_path / "a.srt"
    p.write_bytes(SRT.encode("utf-8"))
    assert parse_srt(p) == [(3.54, 4.95, "The News Never Ends."), (5.12, 7.04, "- Two lines - of text"),
                            (3600.0, 3601.5, "Late.")]


def test_parse_srt_without_blank_lines_and_in_latin1(tmp_path):
    p = tmp_path / "b.srt"
    p.write_bytes("1\n00:00:01,000 --> 00:00:02,000\ncaf\xe9\n2\n00:00:03,000 --> 00:00:04,000\nsecond\n".encode("latin-1"))
    assert parse_srt(p) == [(1.0, 2.0, "caf\xe9"), (3.0, 4.0, "second")]


def test_cue_seconds_first_second_always_and_later_ones_with_enough_overlap():
    assert list(cue_seconds(3.54, 4.95, 100)) == [3, 4]
    assert list(cue_seconds(5.12, 7.04, 100)) == [5, 6]          # 0.04 s in second 7 is not enough
    assert list(cue_seconds(12.13, 15.26, 100)) == [12, 13, 14, 15]
    assert list(cue_seconds(10.96, 11.10, 100)) == [10]          # the second it starts in
    assert list(cue_seconds(98.5, 105.0, 100)) == [98, 99]       # cut at the end of the timeline
    assert list(cue_seconds(200.0, 201.0, 100)) == []


def test_per_second_means_overlapping_cues_and_leaves_silence_at_zero():
    cues = [(0.0, 2.0, "a"), (1.0, 3.0, "b")]
    got = per_second(cues, [[2.0, 0.0], [0.0, 4.0]], 5)
    assert got.dtype == np.float32
    assert np.array_equal(got, [[2, 0], [1, 2], [0, 4], [0, 0], [0, 0]])
    with pytest.raises(ValueError):
        per_second(cues, [[1.0, 2.0]], 5)


def test_pieces_keep_every_token_once_with_the_asked_context():
    got = pieces(10, context=3, step=4)
    assert got == [(0, 0, 4), (1, 4, 8), (5, 8, 10)]
    assert pieces(0, 3, 4) == []
    with pytest.raises(ValueError):
        pieces(10, 3, 0)


class Tok:
    """One token per character."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class Model:
    """Hidden state of a token = (its id, how many tokens came before it in this piece)."""
    def __call__(self, input_ids, output_hidden_states=True):
        import torch
        n = input_ids.shape[1]
        h = torch.stack([input_ids[0].float(), torch.arange(n).float()], dim=1)[None]
        return type("Out", (), {"hidden_states": (h * 0, h)})()


def test_tokenize_cues_puts_the_line_break_with_the_cue_that_follows():
    ids, owner = tokenize_cues(Tok(), ["ab", "c"])
    assert ids.tolist() == [97, 98, 10, 99] and owner.tolist() == [0, 0, 1, 1]


def test_embed_cues_averages_the_tokens_of_each_cue_and_respects_the_context():
    pytest.importorskip("torch")
    texts = ["ab", "cd", "e"]                                  # tokens: a b \n c d \n e
    got = embed_cues(Model(), Tok(), texts, layer=1, context=100, step=100, device="cpu")
    assert got.dtype == np.float32
    assert np.allclose(got[:, 0], [97.5, (10 + 99 + 100) / 3, (10 + 101) / 2])
    assert np.allclose(got[:, 1], [0.5, 3.0, 5.5])            # every token saw all the earlier ones
    short = embed_cues(Model(), Tok(), texts, layer=1, context=1, step=2, device="cpu")
    assert np.allclose(short[:, 0], got[:, 0])                # same tokens, whatever the pieces
    assert np.allclose(short[:, 1], [0.5, (1 + 2 + 1) / 3, (2 + 1) / 2])   # at most 1 + 2 tokens per piece
