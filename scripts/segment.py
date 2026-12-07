#!/usr/bin/env python
"""Step 2: produce data/scenes/<film>/scenes_segmented.json (step 3 turns it into scenes.json)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import segment as seg  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--force", action="store_true", help="redo the alignment and overwrite scenes_segmented.json")
    ap.add_argument("--redo-shots", action="store_true", help="also redo shot detection (slow)")
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    paths = film_paths(cfg, args.film)
    report = seg.segment(args.film, paths, cfg, force=args.force, redo_shots=args.redo_shots)
    if report is None:
        print(f"{paths.segmented_json} exists; use --force to redo.")
        return
    print(f"{report['scenes_placed']} scenes written to {paths.segmented_json}")
    if report.get("method") == "manual":
        print(f"from the hand-written list {paths.manual_scenes}")
        return
    print(f"subtitle cues matched: {report['subtitle_cues_matched']} of {report['subtitle_cues']}")
    print(f"script scenes dropped: {len(report['dropped_scenes'])}")


if __name__ == "__main__":
    main()
