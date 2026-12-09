"""Predict the five turning points of a film from its screenplay, in one step.

Run from the turning-points folder (or anywhere, after `pip install -e .`):
    python -m tp.predict <screenplay.pdf or .txt> --name <film> --model gemma4:31b \\
        [--out ../data/work/<film>/turning_points/gemma4_31b.json]

This does what `tp.screenplay` followed by `tp.zero_shot --movie` does: the screenplay is turned
into numbered scenes (data/scenes/<film>.json), a local model served by Ollama reads all of them
and picks one scene per turning point, and the result is saved. Without --out it goes to
results/zero_shot/<model>/<film>.json. The result names each pick by its scene number and
heading in the screenplay. A film outside TRIPOD has no gold labels, so nothing is scored.
Needs `pdftotext` (poppler-utils) for a PDF.
"""

import argparse

from tp.screenplay import build
from tp.zero_shot import show_movie


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("screenplay", help="screenplay PDF or text file")
    parser.add_argument("--name", required=True, help="film name, e.g. valkaama-2010")
    parser.add_argument("--model", required=True, help="model name in Ollama, e.g. gemma4:31b")
    parser.add_argument("--out", help="file to write the result to")
    args = parser.parse_args()

    _, scenes = build(args.screenplay, args.name)
    print(f"{len(scenes)} scenes read from the screenplay")
    show_movie(args.model, args.name, args.out)
    if args.out:
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
