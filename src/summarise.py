"""Summary framework: scene scores -> plan -> summary cut.

1. A SCORER gives every scene a weight (0-10). Scorers are interchangeable; each writes
   scores_<name>.json in the same format. The only scorer so far is `text_model`: an UNTRAINED
   placeholder in which a text model rates each scene from its description. Trained scorers
   (turning points, viewer emotion) are meant to replace or be combined with it.
2. The BUDGET FILLER turns scores into a plan that fits the target length.
3. The RENDERER cuts the plan's ranges from the ORIGINAL film and joins them, and a text model
   writes a synopsis from the selected scenes only.

A plan is a text file, one line per kept range, in story order:
    s009                    whole scene
    s009 1322.0-1410.5      part of a scene (seconds in the film)
    # comment
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from . import scenes as scenes_io, synopsis, textmodel
from .config import FilmPaths
from .media import ffmpeg_exe
from .merge_windows import model_dir

SCORE_SCHEMA = {"type": "object",
                "properties": {"scenes": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"scene": {"type": "string"}, "score": {"type": "integer"},
                                   "reason": {"type": "string"}},
                    "required": ["scene", "score", "reason"]}}},
                "required": ["scenes"]}

SCORE_SYSTEM = "You judge how much each scene of a film matters to its story. Reply with JSON only."

SCORE_PROMPT = """Below are descriptions of every scene of the film "{title}", in story order. Each was written by a model that watched only that scene, so the same character may be described differently from scene to scene.

{scenes}

A summary of the film will keep only some scenes. Rate EVERY scene from 0 to 10 for how much a viewer needs it to follow the story:
- 9-10: a turning point; the story cannot be followed without it.
- 6-8: an important development (a decision, a revelation, a change in a relationship or in what someone knows).
- 3-5: supporting material; helpful but can be skipped.
- 0-2: nothing changes; travel, atmosphere, credits.
Give most weight to each scene's "state_change". Use the whole range; do not rate most scenes the same.

Return a JSON object {{"scenes": [{{"scene": "s001", "score": <0-10>, "reason": "<one short sentence>"}}, ...]}} with one item for every scene, in order."""


def short(scene_id: str) -> str:
    return scene_id.rsplit("_", 1)[1]


def summary_dir(paths: FilmPaths) -> Path:
    return paths.outputs_dir / "summary"


def score_scenes_text_model(film: str, paths: FilmPaths, cfg: dict, model: str) -> dict:
    """Placeholder scorer (untrained): a text model rates each scene from its description."""
    descriptions = [json.loads(x) for x in
                    (model_dir(paths, model) / "descriptions.jsonl").read_text(encoding="utf-8").splitlines()]
    scenes_by_id = {s["scene_id"]: s for s in scenes_io.read_scenes(paths.scenes_json)}
    prompt = SCORE_PROMPT.format(title=cfg["films"][film]["title"],
                                 scenes=synopsis.scenes_block(descriptions, scenes_by_id))
    valid = {short(d["scene_id"]) for d in descriptions}
    usage_total = {"seconds": 0.0, "attempts": 0}
    for _ in range(3):
        obj, usage = textmodel.chat_json(cfg["text_models"], model, SCORE_SYSTEM, prompt, SCORE_SCHEMA)
        usage_total["seconds"] += usage["seconds"]
        usage_total["attempts"] += 1
        got = {x["scene"]: x for x in obj["scenes"] if x["scene"] in valid}
        if set(got) == valid:
            break
    missing = sorted(valid - set(got))
    scores = {sid: {"score": max(0, min(10, int(got[sid]["score"]))), "reason": got[sid]["reason"]} for sid in sorted(got)}
    out = {"scorer": "text_model", "trained": False, "model": model, "film": film, "scale": "0-10",
           "missing": missing, "seconds": round(usage_total["seconds"], 1), "attempts": usage_total["attempts"],
           "scores": scores}
    d = summary_dir(paths)
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores_text_model.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def scenes_by_script_number(scenes: list[dict]) -> dict[int, list[dict]]:
    """Screenplay scene number -> our scenes that contain it (more than one if it was split)."""
    out: dict[int, list[dict]] = {}
    for s in scenes:
        for part in s.get("parts") or [s]:
            numbers = part.get("script_scene_numbers") or (
                [part["script_scene_number"]] if part.get("script_scene_number") is not None else [])
            for number in numbers:
                if s not in out.setdefault(number, []):
                    out[number].append(s)
    return out


def turning_point_scores(film: str, paths: FilmPaths, cfg: dict) -> dict:
    """Turning points predicted by the separate turning-point project FROM THE SCREENPLAY.

    Reads that project's result file for the film (five picks, as screenplay scene numbers) and
    maps each pick to this pipeline's scene through the script alignment in scenes.json. A pick
    whose screenplay scene was not found in the film maps to no scene and is reported, not guessed.
    Not derived from the video: usable only for films with a screenplay.
    """
    tc = cfg["turning_points"]
    root = Path(tc["results_dir"]).expanduser()
    src = root / tc["model"].replace(":", "_") / f"{film}.json"
    if not src.exists():
        raise SystemExit(f"no turning-point result for {film}: {src} is missing. Run the turning-point project "
                         f"on this film's screenplay first, or set summary.must_keep to null.")
    data = json.loads(src.read_text(encoding="utf-8"))
    by_script = scenes_by_script_number(scenes_io.read_scenes(paths.scenes_json))
    picks, scores = [], {}
    for p in data["picks"]:
        sids = [short(s["scene_id"]) for s in by_script.get(p["script_scene"], [])]
        # A screenplay scene that was split over several of our scenes does not say which one
        # holds the turning point: all are recorded as candidates and none is scored.
        sid = sids[0] if len(sids) == 1 else None
        picks.append({"turning_point": p["turning_point"], "script_scene": p["script_scene"],
                      "heading": p.get("heading"), "scene": sid, "candidate_scenes": sids,
                      "reason": p.get("reason")})
        if sid:
            label = p["turning_point"].replace("_", " ")
            reason = f"turning point ({label}): {p.get('reason')}"
            if sid in scores:                      # two turning points in one of our scenes
                reason = scores[sid]["reason"] + " | " + reason
            scores[sid] = {"score": 10, "reason": reason}
    repo = root.parent.parent
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", str(src)], capture_output=True).returncode == 0
    out = {"scorer": "turning_points", "trained": False, "source": "screenplay", "model": data.get("model"),
           "film": film, "source_file": str(src), "source_repo_commit": commit, "source_file_committed": tracked,
           "unmapped": [p["turning_point"] for p in picks if not p["candidate_scenes"]],
           "ambiguous": [p["turning_point"] for p in picks if len(p["candidate_scenes"]) > 1],
           "picks": picks, "scores": scores}
    d = summary_dir(paths)
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores_turning_points.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


TRIM_SCHEMA = {"type": "object",
               "properties": {"first": {"type": "string"}, "last": {"type": "string"}, "key": {"type": "string"},
                              "reason": {"type": "string"}},
               "required": ["first", "last", "key", "reason"]}

TRIM_SYSTEM = "You choose which part of a film scene to keep in a summary. Reply with JSON only."

TRIM_PROMPT = """One scene of the film "{title}" is too long for the summary ({length:.0f} s). It was described in consecutive parts; each part was written by a model that watched only that part:

{parts}

Choose the run of CONSECUTIVE parts to keep: the stretch in which the scene's most important event happens (what changes for the characters: a decision, a revelation, an irreversible act). The kept parts should total at most about {limit:.0f} s. Leave out parts in which nothing changes, parts that show other people or places unrelated to that event, and titles or credits.

Return a JSON object {{"first": "<id of the first kept part>", "last": "<id of the last kept part>", "key": "<id of the single most important part>", "reason": "<one short sentence>"}}."""


def shrink_to_limit(windows: list[dict], first: int, last: int, key: int, limit_s: float) -> tuple[int, int]:
    """Drop parts from the end farther from the key part until the kept stretch fits the limit
    (or only the key part is left)."""
    first, last = min(first, key), max(last, key)
    while first < last and windows[last]["end"] - windows[first]["start"] > limit_s + 1e-6:
        if key - first >= last - key:
            first += 1
        else:
            last -= 1
    return first, last


def trim_scene(cfg: dict, model: str, title: str, scene: dict, wdesc: dict[str, dict], limit_s: float) -> dict:
    """Ask the text model which consecutive windows of a long scene to keep (untrained placeholder)."""
    windows = scene["windows"]
    ids = [f"p{i + 1}" for i in range(len(windows))]
    parts = []
    for pid, w in zip(ids, windows):
        d = wdesc.get(w["window_id"], {})
        parts.append(f"{pid} ({w['end'] - w['start']:.0f} s)\n  events: {d.get('events')}\n  state_change: "
                     f"{d.get('state_change')}\n  dialogue: {d.get('dialogue_summary')}")
    prompt = TRIM_PROMPT.format(title=title, length=scene["end"] - scene["start"], limit=limit_s,
                                parts="\n".join(parts))
    seconds, attempts, obj = 0.0, 0, None
    for _ in range(3):
        obj, usage = textmodel.chat_json(cfg["text_models"], model, TRIM_SYSTEM, prompt, TRIM_SCHEMA)
        seconds += usage["seconds"]
        attempts += 1
        if all(obj[k] in ids for k in ("first", "last", "key")) and ids.index(obj["first"]) <= ids.index(obj["last"]):
            break
    else:
        raise RuntimeError(f"{scene['scene_id']}: no valid trim from {model}: {obj}")
    f0, l0, k = (ids.index(obj[x]) for x in ("first", "last", "key"))
    f, l = shrink_to_limit(windows, f0, l0, k, limit_s)
    return {"start": windows[f]["start"], "end": windows[l]["end"], "kept_parts": [f + 1, l + 1],
            "model_choice": [f0 + 1, l0 + 1], "key_part": k + 1, "parts": len(windows), "reason": obj["reason"],
            "scene_seconds": scene["end"] - scene["start"], "seconds": round(seconds, 1), "attempts": attempts}


def trim_long_scenes(film: str, paths: FilmPaths, cfg: dict, model: str, limit_s: float, force: bool = False) -> dict:
    """Trim every non-credits scene longer than the limit; cached in trims_text_model.json."""
    from .merge_windows import load_window_descriptions
    f = summary_dir(paths) / "trims_text_model.json"
    if f.exists() and not force:
        cached = json.loads(f.read_text(encoding="utf-8"))
        if cached.get("limit_s") == limit_s and cached.get("model") == model:
            return cached
    wdesc = load_window_descriptions(paths)
    title = cfg["films"][film]["title"]
    trims = {}
    for s in scenes_io.read_scenes(paths.scenes_json):
        if s.get("tag") != "credits" and s["end"] - s["start"] > limit_s and len(s.get("windows", [])) > 1:
            trims[short(s["scene_id"])] = trim_scene(cfg, model, title, s, wdesc, limit_s)
    out = {"trimmer": "text_model", "trained": False, "model": model, "film": film, "limit_s": limit_s, "trims": trims}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def mean_level(windows: list[dict], levels: list[float], a: float, b: float) -> float | None:
    """Time-weighted mean of the per-window levels over [a, b); None where no window overlaps."""
    total = weight = 0.0
    for w, x in zip(windows, levels):
        o = min(b, w["end"]) - max(a, w["start"])
        if o > 0:
            total += o * x
            weight += o
    return total / weight if weight else None


def best_stretch(windows: list[dict], levels: list[float], start: float, end: float, limit_s: float) -> tuple[float, float]:
    """The stretch of exactly `limit_s` inside [start, end) with the highest mean level. Candidates
    start at the scene start, at every curve-window start inside the scene, or end at the scene end."""
    if end - start <= limit_s:
        return start, end
    starts = {start, end - limit_s} | {w["start"] for w in windows if start < w["start"] <= end - limit_s}
    a = max(sorted(starts), key=lambda s: mean_level(windows, levels, s, s + limit_s) or float("-inf"))
    return a, a + limit_s


def snap(t: float, cuts: list[float], lo: float, hi: float, within_s: float = 3.0) -> float:
    """t moved to the nearest shot change inside [lo, hi] if one lies within `within_s`."""
    near = [c for c in cuts if lo <= c <= hi and abs(c - t) <= within_s]
    return min(near, key=lambda c: abs(c - t)) if near else t


PEAK_S = 60.0     # a scene's emotional peak is its most emotional stretch of this length


def rank_share(values: dict[str, float]) -> dict[str, float]:
    """Each value's rank within the set as a share from 0 (lowest) to 1 (highest); ties share the mean rank."""
    order = sorted(values, key=values.get)
    out, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            out[k] = ((i + j) / 2) / (len(order) - 1) if len(order) > 1 else 1.0
        i = j + 1
    return out


def mix_scores(story: dict[str, float], emotion: dict[str, float], story_weight: float) -> dict[str, float]:
    """story_weight x story rank + (1 - story_weight) x emotion rank, over the scenes that have both.
    Ranks (not raw values) are mixed, so curves with different scales get the same say."""
    both = sorted(set(story) & set(emotion))
    rs, re_ = rank_share({k: story[k] for k in both}), rank_share({k: emotion[k] for k in both})
    return {k: round(story_weight * rs[k] + (1 - story_weight) * re_[k], 4) for k in both}


def emotion_scores(film: str, paths: FilmPaths, cfg: dict, method: str, limit_s: float | None) -> dict:
    """Scene scores from a predicted viewer-emotion curve of the separate emotion project.

    The level of a curve window is the sum of its 20 emotion values, in standard deviations from
    the film's mean (so the curve's constant offsets drop out). A scene's score is its mean level;
    a scene longer than `limit_s` is cut to the stretch of that length with the highest mean level
    (ends moved to a shot change within 3 s) and scored on that stretch. No judgement of story
    importance is involved. Writes scores_emotion_<method>.json.
    """
    src = Path(cfg["emotion"]["curves_dir"]).expanduser() / method / f"{film}.json"
    if not src.exists():
        raise SystemExit(f"no emotion curve for {film}: {src} is missing (exported by the emotion project)")
    data = json.loads(src.read_text(encoding="utf-8"))
    windows, names = data["windows"], data["emotions"]
    sums = [sum(w["values"]) for w in windows]
    mean = sum(sums) / len(sums)
    sd = (sum((x - mean) ** 2 for x in sums) / len(sums)) ** 0.5
    levels = [(x - mean) / sd for x in sums]
    film_mean = [sum(w["values"][i] for w in windows) / len(windows) for i in range(len(names))]
    cuts = json.loads(paths.shots_json.read_text(encoding="utf-8"))["shot_changes"]
    scores, trims = {}, {}
    for s in scenes_io.read_scenes(paths.scenes_json):
        sid, a, b = short(s["scene_id"]), s["start"], s["end"]
        if limit_s and b - a > limit_s and s.get("tag") != "credits":
            a, b = best_stretch(windows, levels, a, b, limit_s)
            a, b = snap(a, cuts, s["start"], b - 1.0), snap(b, cuts, a + 1.0, s["end"])
            trims[sid] = {"start": a, "end": b, "scene_seconds": s["end"] - s["start"]}
        level = mean_level(windows, levels, a, b)
        if level is None:
            continue
        rel = [(mean_level(windows, [w["values"][i] for w in windows], a, b) - film_mean[i], n) for i, n in enumerate(names)]
        top = ", ".join(n for _, n in sorted(rel, reverse=True)[:3])
        pa, pb = best_stretch(windows, levels, s["start"], s["end"], PEAK_S)
        peak = mean_level(windows, levels, pa, pb)
        scores[sid] = {"score": round(level, 3), "peak": round(peak, 3), "peak_start": pa,
                       "reason": f"emotion level {level:+.2f} sd; most above the film's average: {top}"}
    out = {"scorer": f"emotion_{method}", "trained": method.endswith("trained"), "source": "emotion project curve",
           "model": data.get("model"), "film": film, "source_file": str(src), "curve_scale": data.get("scale"),
           "window_seconds": data.get("window_seconds"), "limit_s": limit_s, "trims": trims, "scores": scores}
    d = summary_dir(paths)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"scores_emotion_{method}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def fill_budget(scenes: list[dict], scores: dict[str, float], budget_s: float,
                must_keep: list[str] | None = None, lengths: dict[str, float] | None = None) -> list[dict]:
    """`must_keep` scenes are taken first, whatever their score (and even if together they exceed
    the budget). The rest of the budget is filled with whole scenes in order of score (highest
    first; earlier scene on a tie). A scene that does not fit is skipped and smaller ones may
    still be taken. Credits are never taken. `lengths` gives the kept length of trimmed scenes.
    Returns the chosen scenes in story order."""
    def length_of(s: dict) -> float:
        return (lengths or {}).get(short(s["scene_id"]), s["end"] - s["start"])

    keep = set(must_keep or [])
    chosen = [s for s in scenes if short(s["scene_id"]) in keep]
    used = sum(length_of(s) for s in chosen)
    candidates = [s for s in scenes if s.get("tag") != "credits" and short(s["scene_id"]) in scores
                  and short(s["scene_id"]) not in keep]
    order = sorted(candidates, key=lambda s: (-scores[short(s["scene_id"])], s["start"]))
    for s in order:
        length = length_of(s)
        if used + length <= budget_s + 1e-6:
            chosen.append(s)
            used += length
    return sorted(chosen, key=lambda s: s["start"])


def write_plan(path: Path, ranges: list[tuple[str, float, float]], scenes_by_short: dict[str, dict],
               header: list[str], notes: dict[str, str] | None = None) -> None:
    lines = [f"# {h}" for h in header]
    for sid, a, b in ranges:
        s = scenes_by_short[sid]
        whole = abs(a - s["start"]) < 1e-3 and abs(b - s["end"]) < 1e-3
        entry = sid if whole else f"{sid} {a:.2f}-{b:.2f}"
        note = f"{b - a:.0f} s" + (f"; {notes[sid]}" if notes and sid in notes else "")
        lines.append(f"{entry:<28}# {note}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_plan(path: Path, scenes_by_short: dict[str, dict]) -> list[tuple[str, float, float]]:
    """[(scene, start, end)] in file order. Ranges must lie inside their scene and not go backwards."""
    ranges = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] not in scenes_by_short:
            raise ValueError(f"{path.name} line {n}: unknown scene '{parts[0]}'")
        s = scenes_by_short[parts[0]]
        a, b = s["start"], s["end"]
        if len(parts) > 1:
            a, b = (float(x) for x in parts[1].split("-"))
        if not (s["start"] - 1e-3 <= a < b <= s["end"] + 1e-3):
            raise ValueError(f"{path.name} line {n}: range {a}-{b} is not inside {parts[0]} "
                             f"({s['start']}-{s['end']})")
        if ranges and a < ranges[-1][2] - 1e-3:
            raise ValueError(f"{path.name} line {n}: starts before the previous range ends (story order)")
        ranges.append((parts[0], a, b))
    return ranges


def render_plan(cfg: dict, video: Path, ranges: list[tuple[str, float, float]], out: Path, audio_track: int) -> dict:
    """Cut each range from the original (re-encoded, so cuts are frame-accurate) and join them."""
    rc = cfg["render"]
    parts_dir = out.parent / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ff, t0, files = ffmpeg_exe(cfg), time.time(), []
    for i, (sid, a, b) in enumerate(ranges):
        part = parts_dir / f"{i:03d}_{sid}.mkv"
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}",
               "-map", "0:v:0", "-map", f"0:a:{audio_track}", "-vf", f"scale=trunc({rc['height']}*dar/2)*2:{rc['height']},setsar=1",
               "-c:v", "libx264", "-preset", rc["preset"], "-crf", str(rc["crf"]),
               "-c:a", "aac", "-b:a", rc["audio_bitrate"], "-ar", "48000", str(part)]
        subprocess.run(cmd, check=True)
        files.append(part)
    listing = parts_dir / "list.txt"
    listing.write_text("".join(f"file '{f.name}'\n" for f in files), encoding="utf-8")
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(out)], check=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True)
    for f in files:
        f.unlink()
    listing.unlink()
    parts_dir.rmdir()
    planned = sum(b - a for _, a, b in ranges)
    actual = float(probe.stdout.strip())
    return {"planned_seconds": planned, "rendered_seconds": actual, "difference_seconds": actual - planned,
            "render_wall_seconds": round(time.time() - t0, 1)}


def summary_synopsis(film: str, paths: FilmPaths, cfg: dict, model: str, scene_ids: list[str]) -> str:
    """A short synopsis written only from the selected scenes' descriptions."""
    descriptions = [json.loads(x) for x in
                    (model_dir(paths, model) / "descriptions.jsonl").read_text(encoding="utf-8").splitlines()]
    keep = [d for d in descriptions if short(d["scene_id"]) in set(scene_ids)]
    scenes_by_id = {s["scene_id"]: s for s in scenes_io.read_scenes(paths.scenes_json)}
    sentences, _ = synopsis.write_synopsis(cfg, model, cfg["films"][film]["title"], keep, scenes_by_id,
                                           whole_film=False, words=cfg["summary"]["synopsis_words"])
    return synopsis.render_markdown(sentences)
