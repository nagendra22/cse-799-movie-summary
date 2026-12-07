#!/usr/bin/env python
"""Step 1: write notes/<film>_inspect.md."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import inspect_film  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    target = inspect_film.run(args.film, film_paths(cfg, args.film), cfg, force=args.force)
    print(f"wrote {target}" if target else "inspect notes exist; use --force to redo.")


if __name__ == "__main__":
    main()
