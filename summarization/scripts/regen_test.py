#!/usr/bin/env python
"""Regeneration test: recreate a real piece of the film from its first and last frame, and compare.

A video model is given the real first frame and the real last frame of a short piece of the film
and generates the frames between (generative keyframe interpolation). The result is compared
with the original piece (SSIM, PSNR) and written next to it as a side-by-side video.

Output: data/work/<film>/regen_test/<start>_<length>/.
Run in the Wan environment:
    .venv-wan/bin/python scripts/regen_test.py valkaama-2010 --at 2942.76 --seconds 2 --model wan21-flf2v-14b-4step
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import keyframe_interp  # noqa: E402
from src.config import film_paths, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film")
    ap.add_argument("--at", type=float, required=True, metavar="SECONDS",
                    help="start of the piece: time in the film, in seconds")
    ap.add_argument("--steps", type=int, help="denoising steps (default: the model's `steps` in config.yaml)")
    ap.add_argument("--frames", type=int, help="frames to generate, 4k+1 (default: the model's `num_frames`)")
    ap.add_argument("--seconds", type=float, help="length to generate, instead of --frames")
    ap.add_argument("--prompt", help="text prompt (default: built from the description of that part of the film)")
    ap.add_argument("--model", help="entry of video_models in config.yaml (default: hybrid.model)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config()
    r = keyframe_interp.run_span(args.film, film_paths(cfg, args.film), cfg, args.at, steps=args.steps,
                                 frames=args.frames, prompt=args.prompt, seed=args.seed, device=args.device,
                                 model=args.model, seconds=args.seconds)
    per = r["seconds_per_step"]
    print(f"prompt: {r['prompt']}")
    print(f"piece {r['start']:.2f}-{r['end']:.2f} s; model load {r['model_load_s']:.0f} s; {r['steps']} steps, "
          f"{r['num_frames']} frames: {r['seconds_total']:.0f} s in total, "
          f"{sum(per[1:]) / max(1, len(per) - 1):.1f} s per step; peak GPU memory {r['peak_gpu_gb']:.1f} GB")
    print(f"against the original: SSIM {r['ssim']}, PSNR {r['psnr_db']} dB")
    print("written:", r["comparison"])


if __name__ == "__main__":
    main()
