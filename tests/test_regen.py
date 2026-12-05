import random

from src.regen import plan_pieces


def test_pieces_stay_inside_shots_and_have_4k_plus_1_frames():
    rng = random.Random(3)
    for _ in range(200):
        start = round(rng.uniform(0, 5000) / 0.04) * 0.04
        end = start + rng.uniform(1, 200)
        cuts = sorted(start + rng.uniform(0, end - start) for _ in range(rng.randint(0, 40)))
        fps = rng.choice([16, 24])
        total, pieces = plan_pieces(start, end, cuts, fps, 33, 5)
        assert total == int((end - start) * fps + 1e-6)
        bounds = [start, *cuts, end]
        for a, b in pieces:
            assert 0 <= a < b < total and (b - a) % 4 == 0 and 4 <= b - a <= 32
            ta, tb = start + a / fps, start + b / fps
            assert any(lo - 1e-6 <= ta and tb < hi + 1e-6 for lo, hi in zip(bounds, bounds[1:]))  # one shot
        for (_, b1), (a2, _) in zip(pieces, pieces[1:]):
            assert a2 >= b1                                                # in order, sharing at most an end frame


def test_single_long_shot_is_chained_with_shared_end_frames():
    total, pieces = plan_pieces(0.0, 10.0, [], 16, 33, 5)
    assert total == 160
    assert pieces == [(0, 32), (32, 64), (64, 96), (96, 128), (128, 156)]   # frames 157-159 stay real


def test_very_short_shot_is_left_real():
    total, pieces = plan_pieces(0.0, 4.0, [2.0, 2.2], 16, 33, 5)
    assert all(not (32 <= a < 36) for a, _ in pieces)          # the 0.2 s shot has no piece
    assert pieces[0] == (0, 28) and pieces[-1][0] >= 36


def test_piece_does_not_end_on_a_grid_frame_that_shows_the_next_shot():
    # Cut at 9.99 s: grid frame 159 (9.9375 s) is fine, but with a cut at 9.95 s the nearest
    # 25 fps source frame to 9.9375 s is 9.96 s, which belongs to the next shot.
    _, pieces = plan_pieces(0.0, 20.0, [9.95], 16, 33, 5, source_fps=25)
    last_in_first_shot = max(b for a, b in pieces if a < 159)
    assert last_in_first_shot / 16 < 9.95 - 0.02
    for a, b in pieces:
        for g in (a, b):
            nearest = round(g / 16 * 25) / 25
            assert (nearest < 9.95) == (g / 16 < 9.95 - 0.02 + 1e-9) or g / 16 >= 9.95
