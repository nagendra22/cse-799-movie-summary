#!/usr/bin/env python
"""Hybrid summary trial: generate a bridge between two real scenes with a first/last-frame video model.

Output: data/renders/<film>/bridges/<A>_<B>/ (first.png, last.png, bridge_*.mp4, bridge_*.json).
Run in the Wan environment: .venv-wan/bin/python scripts/bridge.py valkaama-2010 --from s008 --to s023
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import bridge  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film")
    ap.add_argument("--regen-at", type=float, metavar="SECONDS",
                    help="instead of a bridge: regenerate the piece of the film starting at this time from its "
                         "real first and last frame, and compare it with the original (output under regen/)")
    ap.add_argument("--from", dest="scene_a", help="scene the bridge leaves, e.g. s008")
    ap.add_argument("--to", dest="scene_b", help="scene the bridge arrives at, e.g. s023")
    ap.add_argument("--steps", type=int, help="denoising steps (default: bridge.steps in config.yaml)")
    ap.add_argument("--frames", type=int, help="frames to generate, 4k+1 (default: bridge.num_frames)")
    ap.add_argument("--prompt", help="text prompt (default: built from the two scenes' descriptions)")
    ap.add_argument("--model", help="entry of bridge_models in config.yaml (default: bridge.default_model)")
    ap.add_argument("--seconds", type=float, help="length to generate, instead of --frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", help="name for the output file")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(film=args.film)
    if args.regen_at is not None:
        r = bridge.run_span(args.film, film_paths(cfg, args.film), cfg, args.regen_at, steps=args.steps,
                            frames=args.frames, prompt=args.prompt, seed=args.seed, device=args.device,
                            model=args.model, seconds=args.seconds)
        per = r["seconds_per_step"]
        print(f"prompt: {r['prompt']}")
        print(f"piece {r['start']:.2f}-{r['end']:.2f} s; model load {r['model_load_s']:.0f} s; {r['steps']} steps, "
              f"{r['num_frames']} frames: {r['seconds_total']:.0f} s in total, "
              f"{sum(per[1:]) / max(1, len(per) - 1):.1f} s per step; peak GPU memory {r['peak_gpu_gb']:.1f} GB")
        print(f"against the original: SSIM {r['ssim']}, PSNR {r['psnr_db']} dB")
        print("written:", r["comparison"])
        return
    if not (args.scene_a and args.scene_b):
        ap.error("give --from and --to, or --regen-at")
    r = bridge.run(args.film, film_paths(cfg, args.film), cfg, args.scene_a, args.scene_b, steps=args.steps,
                   frames=args.frames, prompt=args.prompt, seed=args.seed, tag=args.tag, device=args.device,
                   model=args.model, seconds=args.seconds)
    per = r["seconds_per_step"]
    print(f"prompt: {r['prompt']}")
    print(f"model load {r['model_load_s']:.0f} s; {r['steps']} steps, {r['num_frames']} frames at "
          f"{r['width']}x{r['height']}: {r['seconds_total']:.0f} s in total, "
          f"{sum(per[1:]) / max(1, len(per) - 1):.1f} s per step after the first; peak GPU memory {r['peak_gpu_gb']:.1f} GB")
    print("written:", r["output"])


if __name__ == "__main__":
    main()
