#!/usr/bin/env python
"""Write the scene table, length histogram and contact sheet for checking a segmentation."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import media, segment_report  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--no-contact-sheet", action="store_true")
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    paths = film_paths(cfg, args.film)
    print("wrote", segment_report.write_table(args.film, paths, cfg))
    print("wrote", segment_report.write_histogram(args.film, paths, cfg))
    if not args.no_contact_sheet:
        fps = media.probe(paths.video)["video"][0]["fps"]
        print("wrote", segment_report.write_contact_sheet(args.film, paths, fps))


if __name__ == "__main__":
    main()
