"""Turn an alignment into scene boundaries that tile the film.

Scenes whose dialogue was found are "anchored": their first and last matched
subtitle give a time span. The boundary between two anchored scenes must lie
in the gap between them. Dialogue-free scenes in that gap share it in
proportion to their length on the page. Every boundary is then moved to a
shot change inside the gap when there is one.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass


@dataclass
class Placed:
    scene_idx: int
    start: float
    end: float
    anchored: bool
    start_snapped: bool = True      # False if no shot change was available for the start boundary
    start_gap_s: float = 0.0        # width of the gap the start boundary was chosen from


def _snap(raw: float, lo: float, hi: float, floor: float, shot_changes: list[float], slack: float):
    """Nearest shot change to `raw` within [lo - slack, hi + slack] and after `floor`."""
    a = bisect.bisect_left(shot_changes, max(lo - slack, floor + 1e-6))
    b = bisect.bisect_right(shot_changes, hi + slack)
    if a < b:
        return min(shot_changes[a:b], key=lambda t: abs(t - raw)), True
    return raw, False


def place_scenes(scenes: list, scene_matches: list, cues: list, shot_changes: list[float],
                 duration: float, fps: float, cfg: dict):
    """Returns (placed scenes in film order, list of dropped scene indices with a reason)."""
    bc = cfg["boundaries"]
    frame = 1.0 / fps
    dropped: list[tuple[int, str]] = []

    anchors: dict[int, tuple[float, float]] = {}
    for sm in scene_matches:
        if sm.cue_indices:
            anchors[sm.scene_idx] = (cues[sm.cue_indices[0]].start, cues[sm.cue_indices[-1]].end)
    if not anchors:
        raise ValueError("No script scene could be matched to the subtitles.")

    present: list[int] = []
    for idx, scene in enumerate(scenes):
        if idx in anchors:
            present.append(idx)
        elif not scene.utterances:
            present.append(idx)                    # dialogue-free: interpolate
        else:
            dropped.append((idx, "dialogue not found in subtitles"))

    def head_lines(idx: int) -> int:
        return max(0, (scene_matches[idx].first_line or 1) - 1)

    def tail_lines(idx: int) -> int:
        sm = scene_matches[idx]
        return max(0, scenes[idx].n_lines - (sm.last_line or scenes[idx].n_lines))

    anchored_order = [i for i in present if i in anchors]
    # Each gap: (lo, hi, left anchor or None, silent scenes inside, right anchor or None)
    gaps = []
    first, last = anchored_order[0], anchored_order[-1]
    gaps.append((0.0, anchors[first][0], None, [i for i in present if i < first], first))
    for a, b in zip(anchored_order, anchored_order[1:]):
        lo, hi = anchors[a][1], anchors[b][0]
        if hi < lo:                                # overlapping subtitles
            lo = hi = (lo + hi) / 2
        gaps.append((lo, hi, a, [i for i in present if a < i < b], b))
    gaps.append((anchors[last][1], duration, last, [i for i in present if i > last], None))

    boundaries: list[tuple[int, float, bool, float]] = []   # (scene starting here, time, snapped, gap width)
    floor = 0.0
    for lo, hi, left, silent, right in gaps:
        silent = list(silent)
        span = hi - lo
        while True:
            # The gap is shared, in page-length proportion, between: the end of the
            # left scene, each dialogue-free scene, and the opening of the right scene.
            # Each part is (scene it belongs to, lines, is a dialogue-free scene).
            parts = []
            if left is not None:
                parts.append((left, tail_lines(left), False))
            parts += [(i, max(1, scenes[i].n_lines), True) for i in silent]
            if right is not None:
                parts.append((right, head_lines(right), False))
            total = sum(n for _, n, _ in parts)
            too_small = [i for i, n, is_silent in parts
                         if is_silent and span * n / total < bc["min_interpolated_scene_s"]]
            if not too_small:
                break
            smallest = min(too_small, key=lambda i: scenes[i].n_lines)
            silent.remove(smallest)
            dropped.append((smallest, "dialogue-free scene with no room between its neighbours"))

        # One boundary between each pair of consecutive parts; it starts the later part's scene.
        cum = 0
        for (_, n, _), (next_scene, _, _) in zip(parts, parts[1:]):
            cum += n
            raw = lo + span * (cum / total) if total else (lo + hi) / 2
            t, snapped = _snap(raw, lo, hi, floor, shot_changes, bc["snap_slack_s"])
            if not snapped:
                t = max(round(raw / frame) * frame, floor + frame)
            t = round(min(t, duration - frame), 3)
            boundaries.append((next_scene, t, snapped, round(span, 2)))
            floor = t

    kept = [i for i in present if i not in {d for d, _ in dropped}]
    starts = {kept[0]: (0.0, True, 0.0)}
    for scene_idx, t, snapped, width in boundaries:
        starts[scene_idx] = (t, snapped, width)
    placed = []
    for pos, idx in enumerate(kept):
        start, snapped, width = starts[idx]
        end = starts[kept[pos + 1]][0] if pos + 1 < len(kept) else round(duration, 3)
        placed.append(Placed(scene_idx=idx, start=start, end=end, anchored=idx in anchors,
                             start_snapped=snapped, start_gap_s=width))
    return placed, sorted(dropped)
