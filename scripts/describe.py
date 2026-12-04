#!/usr/bin/env python
"""Step 5: Qwen2.5-Omni description and embeddings for each clip of a film.

Run with the Qwen environment, e.g.  .venv-qwen/bin/python scripts/describe.py valkaama-2010
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src import describe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film", help="film slug, e.g. valkaama-2010")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--force", action="store_true", help="describe clips again even if already done")
    ap.add_argument("--limit", type=int, help="only the next N clips that are not done (timing test)")
    ap.add_argument("--only", nargs="+", help="only these window ids")
    ap.add_argument("--clips-file", help="only the window ids listed in this file (one per line, # comments)")
    ap.add_argument('--variant', help='describe model: default is describe.default_variant in config.yaml; "base" = Qwen2.5-Omni-7B; or any key under describe_variants '
                                      '(run it in that model\'s environment)')
    ap.add_argument("--first", type=int, help="restrict the run to the first N clips of the film")
    ap.add_argument("--memory", action="store_true",
                    help="memory variant: clips in film order, each with the model's notes so far "
                         "(output under variants/memory/; --limit then means the first N clips of the film)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    data_root = Path(os.environ.get("MOVIESUM_DATA", cfg.get("data_root", "data")))
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    if args.clips_file:
        lines = Path(args.clips_file).read_text(encoding="utf-8").splitlines()
        args.only = (args.only or []) + [x.strip() for x in lines if x.strip() and not x.startswith("#")]
    from src.config import resolve_variant
    variant = None if args.memory else resolve_variant(cfg, args.variant)
    print(f"describe model: {variant or 'base (Qwen2.5-Omni-7B)'}")
    t = time.time()
    if args.memory:
        from src import describe_memory
        r = describe_memory.run(args.film, data_root / "clips" / args.film, data_root / "outputs" / args.film, cfg,
                                device=args.device, force=args.force, limit=args.limit)
        if not r["described_now"]:
            print(f"all {r['total']} clips are already described; use --force to redo.")
            return
        recs = r["records"]
        qwen = sum(x["seconds_prepare"] + x["seconds_model"] for x in recs) / len(recs)
        notes = sum(x["seconds_notes"] for x in recs) / len(recs)
        print(f"described {len(recs)} of {r['total']} clips with memory in {time.time() - t:.0f} s "
              f"(per clip: Qwen {qwen:.1f} s, notes {notes:.1f} s); "
              f"invalid JSON replies: {sum(x['characters'] is None for x in recs)}")
        return
    r = describe.run(args.film, data_root / "clips" / args.film, data_root / "outputs" / args.film, cfg,
                     device=args.device, force=args.force, limit=args.limit, only=args.only,
                     variant=variant, first=args.first)
    if not r["described_now"]:
        print(f"all {r['total']} clips are already described; use --force to redo.")
        return
    recs = r["records"]
    per_clip = sum(x["seconds_prepare"] + x["seconds_model"] for x in recs) / len(recs)
    print(f"described {len(recs)} of {r['total']} clips on {r['device']} in {time.time() - t:.0f} s "
          f"(model load {r['model_load_s']} s, {per_clip:.1f} s per clip)")
    print(f"input tokens: mean {sum(x['input_tokens'] for x in recs) / len(recs):.0f}, "
          f"max {max(x['input_tokens'] for x in recs)}; over budget: {sum(x['over_token_budget'] for x in recs)}; "
          f"invalid JSON replies: {sum(x['characters'] is None for x in recs)}")


if __name__ == "__main__":
    main()
