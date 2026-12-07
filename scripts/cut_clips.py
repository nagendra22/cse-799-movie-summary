#!/usr/bin/env python
"""Step 4: cut the analysis clips (1 fps, short side 448 px, 16 kHz mono) into data/clips/<film>/."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import clips  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--force", action="store_true", help="re-cut clips that already exist")
    ap.add_argument("--limit", type=int, help="only the first N clips (timing test; clips.json is not written)")
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    paths = film_paths(cfg, args.film)
    t = time.time()
    r = clips.cut_clips(args.film, paths, cfg, force=args.force, limit=args.limit)
    took = time.time() - t
    print(f"{r['clips']} clips at {r['size'][0]}x{r['size'][1]} in {paths.clips_dir} "
          f"({r['cut_now']} cut now, {took:.0f} s)")
    problems = clips.clip_problems(r["entries"], cfg["clips"])
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
