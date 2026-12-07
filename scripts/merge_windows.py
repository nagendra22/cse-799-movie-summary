#!/usr/bin/env python
"""Step 6: merge window descriptions into one per scene (per text model) and average embeddings."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import merge_windows as mw, scenes as scenes_io, textmodel  # noqa: E402
from src.config import film_paths, load_config, resolve_variant  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--model", nargs="+", help="text model(s); default: all under text_models.models in config.yaml")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--variant", help='describe model: default is describe.default_variant in config.yaml; "base" = Qwen2.5-Omni-7B; or any key under describe_variants')
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    variant = resolve_variant(cfg, args.variant)
    paths = film_paths(cfg, args.film, variant)
    print(f"describe model: {variant or 'base (Qwen2.5-Omni-7B)'}")
    n = mw.average_embeddings(paths, scenes_io.read_scenes(paths.scenes_json), force=args.force)
    print(f"scene embeddings written: {n}")
    for model in args.model or cfg["text_models"]["models"]:
        s = mw.merge_film(args.film, paths, cfg, model, force=args.force)
        if s is None:
            print(f"{model}: descriptions exist; use --force to redo.")
            continue
        print(f"{model}: {s['scenes']} scenes ({s['merged']} merged from windows, {s['single']} single-window, "
              f"{s['missing']} without a description) in {s['seconds']:.0f} s")
        textmodel.unload(cfg["text_models"], model)


if __name__ == "__main__":
    main()
