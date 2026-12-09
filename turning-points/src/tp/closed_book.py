"""Closed-book control: predict turning points from the film's title alone.

The model is told the title and how many scenes the screenplay has, but sees no
screenplay text. Whatever it scores comes from what it already knows about the
film plus a sense of where turning points usually fall. The gap between this and
the zero-shot run is what reading the screenplay adds.

Run from the repo root:
    PYTHONPATH=src python3 -m tp.closed_book --model gemma4:31b
    PYTHONPATH=src python3 -m tp.closed_book --model gemma4:31b --score-only

Results go to results/closed_book/<model>/. Movies with a saved result are skipped.
"""

import argparse
import json
import re
import time

from tp import TP_NAMES
from tp.data import ROOT, load_gold, load_scenes
from tp.metrics import evaluate, window
from tp.zero_shot import DEFINITIONS, KEYS, bootstrap_interval, chat, parse, response_schema

NUM_CTX = 8192
# The feature files cut this title at its full stop.
TITLES = {"The Talented Mr": "The Talented Mr. Ripley"}


def build_prompt(title, n_scenes):
    last = n_scenes - 1
    definitions = "\n".join(
        f"{i}. {name} ({key}): {DEFINITIONS[name]}."
        for i, (name, key) in enumerate(zip(TP_NAMES, KEYS), start=1)
    )
    return (
        f"The film is: {title}\n\n"
        f"Its screenplay is split into {n_scenes} scenes, numbered 0 to {last} in "
        "order. You are not given the screenplay. Answer from what you know about "
        "this film.\n\n"
        "A movie has five turning points, which occur in this order:\n"
        f"{definitions}\n\n"
        "First say whether you know this film. Then, for each turning point, give a "
        "one-sentence reason describing the event, and your best estimate of the "
        f"number of the scene where it happens, between 0 and {last}."
    )


def schema(n_scenes):
    full = response_schema(n_scenes)
    full["properties"] = {"knows_film": {"type": "boolean"}, **full["properties"]}
    full["required"] = ["knows_film"] + full["required"]
    return full


def result_path(model, movie):
    safe = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return ROOT / "results" / "closed_book" / safe(model) / f"{safe(movie)}.json"


def load_result(model, movie):
    path = result_path(model, movie)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    return record if "scenes" in record else None


def run_movie(model, movie, num_ctx=NUM_CTX, max_output=None, think=None):
    n_scenes = len(load_scenes(movie))
    title = TITLES.get(movie, movie)
    reply = chat(model, build_prompt(title, n_scenes), schema(n_scenes), num_ctx=num_ctx,
                 max_output=max_output, think=think)
    record = {
        "movie": movie,
        "title_given": title,
        "model": model,
        "n_scenes": n_scenes,
        "num_ctx": num_ctx,
        "reasoning": "model default" if think is None else ("on" if think else "off"),
        "prompt_tokens": reply.get("prompt_eval_count"),
        "output_tokens": reply.get("eval_count"),
        "wall_seconds": reply["wall_seconds"],
        "raw_content": reply["message"]["content"],
    }
    try:
        record["scenes"], record["reasons"] = parse(record["raw_content"], n_scenes)
        record["knows_film"] = bool(json.loads(record["raw_content"])["knows_film"])
    except (ValueError, KeyError, TypeError) as error:
        record["error"] = str(error)
    path = result_path(model, movie)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def summarise(model, movies, gold):
    done = {m: r for m in movies if (r := load_result(model, m))}
    if not done:
        print("no usable results yet")
        return None
    predictions = {m: [window(s, r["n_scenes"]) for s in r["scenes"]] for m, r in done.items()}
    n_scenes = {m: r["n_scenes"] for m, r in done.items()}
    scored_gold = {m: gold[m] for m in done}
    summary = evaluate(predictions, scored_gold, n_scenes)
    summary["model"] = model
    summary["missing"] = [m for m in movies if m not in done]
    summary["films_known"] = sum(r["knows_film"] for r in done.values())
    for metric in ("TA", "PA", "D"):
        summary[f"{metric}_ci95"] = bootstrap_interval(predictions, scored_gold, n_scenes, metric)
    summary["per_movie"] = {
        m: evaluate({m: predictions[m]}, {m: gold[m]}, {m: n_scenes[m]}) for m in sorted(done)
    }
    path = result_path(model, "summary")
    path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n{model}, closed book: {len(done)} of {len(movies)} movies scored, "
          f"{summary['films_known']} reported as known")
    for metric in ("TA", "PA", "D"):
        low, high = summary[f"{metric}_ci95"]
        print(f"  {metric:2s} {summary[metric]:6.2f}   95% interval {low:.2f} to {high:.2f}")
    if summary["missing"]:
        print(f"  missing or unparseable: {', '.join(summary['missing'])}")
    print(f"  saved {path.relative_to(ROOT)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--movie", help="rerun this one movie, replacing its saved result")
    parser.add_argument("--num-ctx", type=int, default=NUM_CTX,
                        help="context size in tokens, for a movie whose reply ran out of room")
    parser.add_argument("--max-output", type=int, help="stop the reply after this many tokens")
    parser.add_argument("--no-think", action="store_true",
                        help="switch the model's reasoning off, for a movie where it never ends")
    args = parser.parse_args()

    gold = load_gold()
    movies = sorted(gold)
    if args.movie:
        record = run_movie(args.model, args.movie, args.num_ctx, args.max_output,
                           False if args.no_think else None)
        print({k: v for k, v in record.items() if k != "raw_content"})
        args.score_only = True
    if not args.score_only:
        for index, movie in enumerate(movies, start=1):
            prefix = f"{args.model} [{index}/{len(movies)}] {movie}"
            if load_result(args.model, movie):
                continue
            try:
                record = run_movie(args.model, movie, args.num_ctx, args.max_output,
                                   False if args.no_think else None)
            except Exception as error:  # keep going; the movie is retried on the next run
                print(f"{prefix}: FAILED ({error})", flush=True)
                continue
            print(f"{prefix}: {record.get('scenes', record.get('error'))} | "
                  f"known {record.get('knows_film')} | {record['wall_seconds']}s", flush=True)
    summarise(args.model, movies, gold)


if __name__ == "__main__":
    main()
