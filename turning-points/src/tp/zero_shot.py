"""Zero-shot turning-point prediction with a local LLM served by Ollama.

The model reads the whole screenplay, one numbered scene per block, and returns
one scene number per turning point. Nothing is trained.

Run from the repo root:
    PYTHONPATH=src python3 -m tp.zero_shot --model gemma4:31b                # all 38 test movies
    PYTHONPATH=src python3 -m tp.zero_shot --model gemma4:31b --movie "Juno (film)"
    PYTHONPATH=src python3 -m tp.zero_shot --model gemma4:31b --score-only   # rescore saved results

A full run skips movies that already have a saved result, so it can be stopped
and restarted. Results go to results/zero_shot/<model>/.
"""

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from tp import TP_NAMES
from tp.data import ROOT, load_gold, load_scene_info, load_scenes
from tp.metrics import evaluate, window

OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_CTX = 131072

# Definitions follow Table 1 of the TRIPOD paper (Papalampidi et al., 2019).
DEFINITIONS = {
    "Opportunity": "the introductory event that occurs after the setting and the "
    "background of the main characters have been presented",
    "Change of Plans": "the event where the main goal of the story is defined; from "
    "this point on the action begins to increase",
    "Point of No Return": "the event that pushes the main character(s) to fully "
    "commit to their goal",
    "Major Setback": "the event where everything falls apart, temporarily or permanently",
    "Climax": "the final event of the main story, the moment of resolution and the "
    "biggest spoiler",
}

KEYS = ["opportunity", "change_of_plans", "point_of_no_return", "major_setback", "climax"]

SYSTEM = (
    "You are an expert in screenwriting and narrative structure. "
    "You analyse screenplays and identify their turning points."
)


def build_prompt(scenes):
    last = len(scenes) - 1
    definitions = "\n".join(
        f"{i}. {name} ({key}): {DEFINITIONS[name]}."
        for i, (name, key) in enumerate(zip(TP_NAMES, KEYS), start=1)
    )
    body = "\n\n".join(f"[Scene {i}]\n{text}" for i, text in enumerate(scenes))
    return (
        f"Below is a full movie screenplay split into {len(scenes)} scenes, numbered "
        f"0 to {last}. The text is lowercased and has no punctuation.\n\n"
        "A movie has five turning points, which occur in this order:\n"
        f"{definitions}\n\n"
        "Read the whole screenplay, then identify the single scene that best "
        "represents each turning point. For each one, first give a one-sentence "
        "reason describing the event, then the scene number.\n\n"
        "=== SCREENPLAY ===\n\n"
        f"{body}\n\n"
        "=== END OF SCREENPLAY ===\n\n"
        f"Return the five turning points. Scene numbers must be between 0 and {last}."
    )


def response_schema(n_scenes):
    point = {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "scene": {"type": "integer", "minimum": 0, "maximum": n_scenes - 1},
        },
        "required": ["reason", "scene"],
    }
    return {"type": "object", "properties": {k: point for k in KEYS}, "required": KEYS}


def chat(model, prompt, schema, num_ctx=NUM_CTX, timeout=3600, max_output=None,
         think=None):
    """Send one prompt to Ollama and return its reply, with the wall time added."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "format": schema,
        "options": {"num_ctx": num_ctx, "temperature": 0},
        "stream": False,
    }
    if max_output:
        payload["options"]["num_predict"] = max_output
    if think is not None:  # None leaves the model's default reasoning behaviour
        payload["think"] = think
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    reply["wall_seconds"] = round(time.time() - started, 1)
    return reply


def ask(model, scenes, timeout=3600):
    return chat(model, build_prompt(scenes), response_schema(len(scenes)), timeout=timeout)


def parse(content, n_scenes):
    """Return five scene numbers, or raise ValueError if the reply is unusable."""
    answer = json.loads(content)
    scenes = []
    for key in KEYS:
        scene = answer[key]["scene"]
        if not isinstance(scene, int) or not 0 <= scene < n_scenes:
            raise ValueError(f"{key}: scene {scene!r} is outside 0..{n_scenes - 1}")
        scenes.append(scene)
    return scenes, [answer[key]["reason"] for key in KEYS]


def result_path(model, movie):
    safe = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return ROOT / "results" / "zero_shot" / safe(model) / f"{safe(movie)}.json"


SCENE_NUMBERING = (
    "scene_index counts scenes from 0 in the order given to the model, skipping "
    "headings with no text; script_scene is the scene's own number in the screenplay, "
    "counted from 1 over all headings"
)


def add_picks(record, movie):
    """For a film outside TRIPOD, name each picked scene by its place in the screenplay,
    so the result can be read without this repo's scene numbering."""
    info = load_scene_info(movie)
    if info is None or "scenes" not in record:
        return record
    record["scene_numbering"] = SCENE_NUMBERING
    record["picks"] = [
        {"turning_point": key, "scene_index": scene, **info[scene], "reason": reason}
        for key, scene, reason in zip(KEYS, record["scenes"], record["reasons"])
    ]
    return record


def run_movie(model, movie, out=None):
    """Ask the model about one movie and save the result (to `out`, or to results/zero_shot/)."""
    scenes = load_scenes(movie)
    reply = ask(model, scenes)
    record = {
        "movie": movie,
        "model": model,
        "n_scenes": len(scenes),
        "num_ctx": NUM_CTX,
        "prompt_tokens": reply.get("prompt_eval_count"),
        "output_tokens": reply.get("eval_count"),
        "wall_seconds": reply["wall_seconds"],
        "raw_content": reply["message"]["content"],
    }
    try:
        record["scenes"], record["reasons"] = parse(record["raw_content"], len(scenes))
    except (ValueError, KeyError, TypeError) as error:
        record["error"] = str(error)
    add_picks(record, movie)
    path = Path(out) if out else result_path(model, movie)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record, scenes


def load_result(model, movie):
    """Return a saved result with usable scene numbers, or None."""
    path = result_path(model, movie)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    return record if "scenes" in record else None


def saved_summaries():
    """Summaries of every model that has been scored, best TA first."""
    paths = (ROOT / "results" / "zero_shot").glob("*/summary.json")
    summaries = [json.loads(path.read_text()) for path in paths]
    return sorted(summaries, key=lambda s: -s["TA"])


def to_prediction(record):
    return [window(scene, record["n_scenes"]) for scene in record["scenes"]]


def bootstrap_interval(predictions, gold, n_scenes, metric, runs=2000, seed=0):
    """95% interval for a metric, resampling movies with replacement."""
    rng = random.Random(seed)
    movies = sorted(predictions)
    values = []
    for _ in range(runs):
        sample = [rng.choice(movies) for _ in movies]
        # Repeated movies need distinct keys so each draw is counted.
        keys = [f"{m}#{j}" for j, m in enumerate(sample)]
        values.append(
            evaluate(
                {k: predictions[m] for k, m in zip(keys, sample)},
                {k: gold[m] for k, m in zip(keys, sample)},
                {k: n_scenes[m] for k, m in zip(keys, sample)},
            )[metric]
        )
    values.sort()
    return values[int(0.025 * runs)], values[int(0.975 * runs) - 1]


def summarise(model, movies, gold):
    """Score every saved result for `model` and write summary.json."""
    records = {m: load_result(model, m) for m in movies}
    done = {m: r for m, r in records.items() if r}
    missing = [m for m in movies if m not in done]
    if not done:
        print("no usable results yet")
        return None
    predictions = {m: to_prediction(r) for m, r in done.items()}
    n_scenes = {m: r["n_scenes"] for m, r in done.items()}
    scored_gold = {m: gold[m] for m in done}
    summary = evaluate(predictions, scored_gold, n_scenes)
    summary["model"] = model
    summary["missing"] = missing
    for metric in ("TA", "PA", "D"):
        summary[f"{metric}_ci95"] = bootstrap_interval(predictions, scored_gold, n_scenes, metric)
    summary["per_movie"] = {
        m: evaluate({m: predictions[m]}, {m: gold[m]}, {m: n_scenes[m]}) for m in sorted(done)
    }
    summary["total_seconds"] = round(sum(r["wall_seconds"] for r in done.values()), 1)
    path = result_path(model, "summary")
    path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n{model}: {len(done)} of {len(movies)} movies scored")
    for metric in ("TA", "PA", "D"):
        low, high = summary[f"{metric}_ci95"]
        print(f"  {metric:2s} {summary[metric]:6.2f}   95% interval {low:.2f} to {high:.2f}")
    if missing:
        print(f"  missing or unparseable: {len(missing)}: {', '.join(missing)}")
    print(f"  saved {path.relative_to(ROOT)}")
    return summary


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


def run_all(model, movies, gold):
    """Run every movie that has no usable saved result, then score the lot."""
    todo = sum(1 for m in movies if not load_result(model, m))
    print(
        f"\n===== {model} | started {time.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"{len(movies)} movies, {todo} to run, {len(movies) - todo} already done =====",
        flush=True,
    )
    started = time.time()
    ran = 0
    predictions, n_scenes = {}, {}

    for index, movie in enumerate(movies, start=1):
        prefix = f"{model} [{index}/{len(movies)}] {movie}"
        record = load_result(model, movie)
        status = "already done"
        if record is None:
            print(f"{prefix}: running...", flush=True)
            try:
                record, _ = run_movie(model, movie)
            except Exception as error:  # keep going; the movie is retried on the next run
                ran += 1
                print(f"{prefix}: FAILED ({error})", flush=True)
                continue
            ran += 1
            if "error" in record:
                print(f"{prefix}: unparseable reply ({record['error']})", flush=True)
                continue
            status = f"{record['prompt_tokens']} tokens, {record['wall_seconds']}s"

        predictions[movie] = to_prediction(record)
        n_scenes[movie] = record["n_scenes"]
        score = evaluate({movie: predictions[movie]}, {movie: gold[movie]},
                         {movie: n_scenes[movie]})
        running = evaluate(predictions, {m: gold[m] for m in predictions}, n_scenes)
        elapsed = time.time() - started
        left = (elapsed / ran) * (todo - ran) if ran else 0
        print(
            f"{prefix}: scenes {record['scenes']} | TA {score['TA']:.0f} PA {score['PA']:.0f} "
            f"| {status}\n"
            f"    so far: TA {running['TA']:.2f} PA {running['PA']:.2f} over "
            f"{len(predictions)} movies | elapsed {_clock(elapsed)}, "
            f"about {_clock(left)} left",
            flush=True,
        )
    print(f"===== {model} | finished {time.strftime('%Y-%m-%d %H:%M:%S')} | "
          f"took {_clock(time.time() - started)} =====", flush=True)
    return summarise(model, movies, gold)


def show_movie(model, movie, out=None):
    record, scenes = run_movie(model, movie, out)
    print(
        f"{movie} | {model} | {record['n_scenes']} scenes | "
        f"{record['prompt_tokens']} prompt tokens | {record['wall_seconds']}s"
    )
    if "error" in record:
        print("could not parse reply:", record["error"])
        print(record["raw_content"][:1000])
        return

    gold = load_gold().get(movie)
    for k, name in enumerate(TP_NAMES):
        picked = window(record["scenes"][k], len(scenes))
        line = f"\n{name}: scene {record['scenes'][k]} (scored as {picked})"
        if gold:
            line += f" | gold {gold[k]}"
        print(line)
        print("  reason:", record["reasons"][k])
    if gold:
        score = evaluate({movie: to_prediction(record)}, {movie: gold}, {movie: len(scenes)})
        print(f"\nthis movie: TA {score['TA']:.1f}  PA {score['PA']:.1f}  D {score['D']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--movie", help="run one movie and print its answer in detail")
    parser.add_argument("--score-only", action="store_true",
                        help="score saved results without calling the model")
    args = parser.parse_args()

    if args.movie:
        show_movie(args.model, args.movie)
        return
    gold = load_gold()
    movies = sorted(gold)
    if args.score_only:
        summarise(args.model, movies, gold)
    else:
        run_all(args.model, movies, gold)


if __name__ == "__main__":
    main()
