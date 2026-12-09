#!/usr/bin/env python
"""Hybrid reconstruction: keep sparse real frames, generate the rest, lay the original audio over it.

  .venv-wan/bin/python scripts/hybrid.py valkaama-2010 --scene s016
  .venv-wan/bin/python scripts/hybrid.py valkaama-2010 --start 2296.28 --end 2317.76 --name test

  .venv-wan/bin/python scripts/hybrid.py valkaama-2010 --plan <plan file> --name tp_story_emotion_33pct

Output: for a plan, data/outputs/<film>/<name>_hybrid/ (hybrid_summary.mp4, hybrid_summary_vs_original.mp4,
report.json); for one scene or time range, data/work/<film>/hybrid/<name>_<model>/.
Resumable: finished pieces are kept; --max-pieces limits how many new pieces one run generates.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import hybrid, keyframe_interp  # noqa: E402
from src import scenes as scenes_io  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film")
    ap.add_argument("--plan", help="a summary plan file: reconstruct every range in it and join them "
                                   "(output under data/outputs/<film>/<name>_hybrid/)")
    ap.add_argument("--scene", help="scene id, e.g. s016")
    ap.add_argument("--start", type=float, help="start time in the film (s), instead of --scene")
    ap.add_argument("--end", type=float)
    ap.add_argument("--name", help="output folder name (default: the scene id)")
    ap.add_argument("--model", help="entry of video_models (default: hybrid.model in config.yaml)")
    ap.add_argument("--max-pieces", type=int, help="generate at most this many new pieces in this run")
    ap.add_argument("--dry-run", dest="plan_only", action="store_true", help="only print the piece plan, generate nothing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config()
    paths = film_paths(cfg, args.film)
    if args.plan:
        from src import summarise as sm
        by_short = {sm.short(x["scene_id"]): x for x in scenes_io.read_scenes(paths.scenes_json)}
        ranges = sm.read_plan(Path(args.plan), by_short)
        name = args.name or Path(args.plan).stem.removeprefix("plan_")
        total = sum(b - a for _, a, b in ranges)
        print(f"{len(ranges)} ranges, {total / 60:.1f} min of film", flush=True)
        if args.plan_only:
            return
        r = hybrid.run_plan(args.film, paths, cfg, ranges, name, model=args.model or cfg["hybrid"]["model"],
                           seed=args.seed, device=args.device)
        print(f"hybrid summary: {r['seconds'] / 60:.1f} min, {r['share_generated']:.0%} of frames generated, "
              f"generation {r['generation_seconds'] / 3600:.1f} h, mean SSIM {r['ssim_mean_weighted']:.3f}")
        print("written:", r["output"], "and", r["comparison"])
        return
    if args.scene:
        s = keyframe_interp.scene_by_suffix(scenes_io.read_scenes(paths.scenes_json), args.scene)
        start, end, name = s["start"], s["end"], args.name or s["scene_id"].rsplit("_", 1)[1]
    elif args.start is not None and args.end is not None:
        start, end, name = args.start, args.end, args.name or f"{args.start:.2f}_{args.end:.2f}"
    else:
        ap.error("give --scene, or --start and --end")
    model = args.model or cfg["hybrid"]["model"]
    if args.plan_only:
        import json
        bc = keyframe_interp.model_config(cfg, model)
        shots = json.loads(paths.shots_json.read_text(encoding="utf-8"))["shot_changes"]
        total, pieces = hybrid.plan_pieces(start, end, shots, bc["fps"], cfg["hybrid"]["piece_frames"],
                                          cfg["hybrid"]["min_piece_frames"], bc["source_fps"])
        covered = len({g for a, b in pieces for g in range(a + 1, b)})
        print(f"{end - start:.1f} s of film = {total} frames at {bc['fps']} fps; {len(pieces)} pieces; "
              f"{covered} frames generated ({covered / total:.0%}), {total - covered} real")
        return
    r = hybrid.run(args.film, paths, cfg, start, end, name, model=model, seed=args.seed, device=args.device,
                  max_pieces=args.max_pieces)
    print(f"pieces done: {r['pieces_done']} of {r['pieces_planned']}; frames generated: {r['frames_generated']} of "
          f"{r['grid_frames']} ({r['share_generated']:.0%})")
    if r["seconds_per_piece"]:
        print(f"generation: {r['generation_seconds'] / 60:.1f} min in total, {r['seconds_per_piece']:.0f} s per piece")
    print(f"against the original: SSIM {r['ssim']}, PSNR {r['psnr_db']} dB")
    print("written:", r["output"], "and", r["comparison"])


if __name__ == "__main__":
    main()
