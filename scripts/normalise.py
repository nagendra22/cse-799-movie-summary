#!/usr/bin/env python
"""Step 3: merge short scenes, split long scenes into windows, write data/scenes/<film>/scenes.json."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import normalise as norm  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--force", action="store_true", help="overwrite scenes.json")
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    paths = film_paths(cfg, args.film)
    s = norm.normalise(args.film, paths, cfg, force=args.force)
    if s is None:
        print(f"{paths.scenes_json} exists; use --force to redo.")
        return
    sl, wl = s["scene_lengths"], s["window_lengths"]
    print(f"scenes: {s['scenes_before']} -> {s['scenes_after']} written to {paths.scenes_json}")
    for m in s["merged"]:
        print(f"  merged {' + '.join(p.rsplit('_', 1)[1] for p in m['parts'])} -> {m['scene_id']}")
    print(f"scene length: mean {sl['mean']:.0f} s, median {sl['median']:.0f} s, "
          f"min {sl['min']:.1f} s, max {sl['max']:.0f} s")
    print(f"scenes split into windows: {s['scenes_split']}; windows in total: {s['windows']}")
    print(f"window length: mean {wl['mean']:.0f} s, median {wl['median']:.0f} s, "
          f"min {wl['min']:.1f} s, max {wl['max']:.1f} s")
    print(f"window cuts on a shot change: {s['window_cuts_on_shot_change']} of {s['window_cuts']}")
    print("histogram:", s["histogram"])


if __name__ == "__main__":
    main()
