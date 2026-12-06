"""Tests for reelmo.clips (no film, no language model; fast)."""
import numpy as np

import pytest

from reelmo.clips import CLIP_MEAN, CLIP_STD, chunks, cut, interleave, n_audio_tokens, patchify


def test_patchify_keeps_every_pixel_and_groups_patches_two_by_two():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (4, 56, 84, 3), dtype=np.uint8)
    patches, grid = patchify(frames)
    assert grid == [2, 4, 6] and patches.shape == (2 * 4 * 6, 3 * 2 * 14 * 14)
    v = (frames / 255.0 - np.array(CLIP_MEAN)) / np.array(CLIP_STD)
    # patch 0: frames 0 and 1, rows 0-13, columns 0-13, stored as (colour, frame, row, column)
    assert np.allclose(patches[0].reshape(3, 2, 14, 14), v[:2, :14, :14].transpose(3, 0, 1, 2), atol=1e-5)
    # patches 0-3 are one 2x2 block: the patch after the one at (row 0, column 0) is (row 0, column 1), then row 1
    assert np.allclose(patches[1].reshape(3, 2, 14, 14), v[:2, :14, 14:28].transpose(3, 0, 1, 2), atol=1e-5)
    assert np.allclose(patches[2].reshape(3, 2, 14, 14), v[:2, 14:28, :14].transpose(3, 0, 1, 2), atol=1e-5)
    assert np.allclose(patches[4].reshape(3, 2, 14, 14), v[:2, :14, 28:42].transpose(3, 0, 1, 2), atol=1e-5)


def test_patchify_repeats_the_last_frame_of_an_odd_clip_and_refuses_odd_sizes():
    frames = np.zeros((3, 28, 28, 3), np.uint8)
    frames[2] = 255
    patches, grid = patchify(frames)
    assert grid == [2, 2, 2]
    last = patches[-1].reshape(3, 2, 14, 14)
    assert np.allclose(last[:, 0], last[:, 1])
    with pytest.raises(ValueError):
        patchify(np.zeros((2, 30, 28, 3), np.uint8))


def test_thirty_seconds_of_sound_make_750_tokens():
    assert n_audio_tokens(3000) == 750 and n_audio_tokens(100) == 25


def test_chunks_cut_where_the_position_passes_a_multiple():
    assert chunks([0, 0, 25, 25, 50, 50, 75], 50) == [(0, 4), (4, 7)]
    assert chunks(np.arange(120), 50) == [(0, 50), (50, 100), (100, 120)]


def test_interleave_alternates_two_seconds_of_picture_and_two_seconds_of_sound():
    # 4 s clip at 2 frames per second: 4 picture steps of 1 s, each 2x3 merged tokens; 100 sound tokens
    got = interleave([4, 4, 6], 100, seconds_per_grid=1.0, video_token="V", audio_token="A")
    assert "".join(got) == ("V" * 12 + "A" * 50) * 2
    # sound longer than the picture: the remaining sound follows
    assert "".join(interleave([2, 2, 2], 60, 1.0, "V", "A")) == "VV" + "A" * 50 + "A" * 10


def test_cut_takes_the_frames_and_the_sound_of_the_same_stretch():
    frames = np.arange(20)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    audio = np.arange(10 * 16000, dtype=np.float32)
    f, a = cut(frames, audio, start=3, seconds=2, fps=2)
    assert f[:, 0, 0, 0].tolist() == [6, 7, 8, 9] and a[0] == 3 * 16000 and len(a) == 2 * 16000
