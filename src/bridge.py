"""Hybrid summary, trial: generate a short bridge between two real scenes.

The bridge starts on the last real frame of scene A and ends on the first real frame of scene B
(both taken from the ORIGINAL film); a first/last-frame video model generates the frames between.
Everything is written under data/renders/<film>/bridges/<A>_<B>/ and stays local.

Runs in its own environment (.venv-wan, requirements-wan-thor.txt).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from src.media import ffmpeg_exe


def scene_by_suffix(scenes: list[dict], sid: str) -> dict:
    """`sid` may be a full scene id or its short form, e.g. s023."""
    for s in scenes:
        if s["scene_id"] == sid or s["scene_id"].endswith("_" + sid):
            return s
    raise SystemExit(f"no scene '{sid}' in scenes.json")


def anchor_times(scene_a: dict, scene_b: dict, fps: float) -> tuple[float, float]:
    """Seek times for the last frame of A and the first frame of B. ffmpeg returns the first frame
    at or after the seek time, so each time sits a quarter of a frame before the frame wanted."""
    quarter = 0.25 / fps
    return scene_a["end"] - 1.0 / fps - quarter, scene_b["start"] - quarter


def extract_frame(cfg: dict, video: Path, t: float, out: Path, width: int, height: int) -> None:
    """One frame of the original film at time t, scaled to the generator's size (square pixels)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(cfg), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video),
           "-frames:v", "1", "-vf", f"scale={width}:{height}:flags=lanczos,setsar=1", str(out)]
    subprocess.run(cmd, check=True)


def first_sentences(text: str | None, n: int = 2) -> str:
    parts = [p.strip() for p in (text or "").replace("\n", " ").split(". ") if p.strip()]
    out = ". ".join(parts[:n])
    return out + ("." if out and not out.endswith(".") else "")


def build_prompt(desc_a: dict | None, desc_b: dict | None) -> str:
    """Text prompt from the descriptions of the last window of A and the first window of B."""
    bits = ["A continuous, realistic live-action film shot that moves from one place to another."]
    if desc_a:
        bits.append(f"It begins in: {(desc_a.get('location') or 'the first place').rstrip('. ')}.")
    if desc_b:
        bits.append(f"It ends in: {(desc_b.get('location') or 'the second place').rstrip('. ')}. "
                    f"{first_sentences(desc_b.get('events'), 1)}")
    bits.append("Natural motion, consistent people and clothing, no text, no captions.")
    return " ".join(b for b in bits if b)


def window_descriptions(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["window_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def model_config(cfg: dict, name: str | None) -> dict:
    """Common `bridge` settings overlaid with one entry of `bridge_models` (default: bridge.default_model)."""
    name = name or cfg["bridge"]["default_model"]
    if name not in cfg["bridge_models"]:
        raise SystemExit(f"unknown bridge model '{name}'; choose from: {', '.join(cfg['bridge_models'])}")
    return {**cfg["bridge"], **cfg["bridge_models"][name], "name": name}


def frames_for(bc: dict, seconds: float | None, frames: int | None) -> int:
    """Number of frames to generate: given directly, or the 4k+1 count closest to `seconds`."""
    if frames:
        return frames
    if seconds:
        return 4 * round(seconds * bc["fps"] / 4) + 1
    return bc["num_frames"]


class Bridger:
    """A first/last-frame video model behind one interface. `pipeline` in the model's config
    selects the diffusers pipeline: wan_flf (Wan 2.1 FLF2V) or skyreels_df (SkyReels-V2 diffusion forcing)."""

    def __init__(self, bc: dict, device: str = "cuda"):
        import torch
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler

        self.bc, self.torch = bc, torch
        t = time.time()
        kw = {"revision": bc["revision"]}
        dtype = getattr(torch, bc["dtype"])
        vae = AutoencoderKLWan.from_pretrained(bc["model"], subfolder="vae", torch_dtype=torch.float32, **kw)
        if bc["pipeline"] == "wan_flf":
            from diffusers import WanImageToVideoPipeline
            from transformers import CLIPVisionModel
            enc = CLIPVisionModel.from_pretrained(bc["model"], subfolder="image_encoder", torch_dtype=torch.float32, **kw)
            self.pipe = WanImageToVideoPipeline.from_pretrained(bc["model"], vae=vae, image_encoder=enc,
                                                                torch_dtype=dtype, **kw)
        elif bc["pipeline"] == "skyreels_df":
            from diffusers import SkyReelsV2DiffusionForcingImageToVideoPipeline as P
            self.pipe = P.from_pretrained(bc["model"], vae=vae, torch_dtype=dtype, **kw)
        else:
            raise SystemExit(f"unknown bridge pipeline '{bc['pipeline']}'")
        if bc.get("flow_shift") is not None:
            self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config,
                                                                      flow_shift=bc["flow_shift"])
        if bc.get("lora"):
            lo = bc["lora"]
            self.pipe.load_lora_weights(lo["repo"], weight_name=lo["file"], revision=lo["revision"], adapter_name="distill")
            self.pipe.set_adapters(["distill"], adapter_weights=[lo.get("scale", 1.0)])
        self.pipe.to(device)
        self.load_s = time.time() - t

    def generate(self, first, last, prompt: str, steps: int, frames: int, seed: int):
        bc, torch = self.bc, self.torch
        step_times, t0 = [], [time.time()]

        def on_step(pipe, i, ts, kwargs):
            now = time.time()
            step_times.append(now - t0[0])
            t0[0] = now
            print(f"  step {i + 1}/{steps}: {step_times[-1]:.1f} s", flush=True)
            return kwargs

        t = time.time()
        out = self.pipe(image=first, last_image=last, prompt=prompt, negative_prompt=bc["negative_prompt"],
                        height=bc["height"], width=bc["width"], num_frames=frames, num_inference_steps=steps,
                        guidance_scale=bc["guidance_scale"], **bc.get("extra_args", {}),
                        generator=torch.Generator("cpu").manual_seed(seed),
                        callback_on_step_end=on_step).frames[0]
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        return out, {"seconds_total": time.time() - t, "seconds_per_step": step_times, "peak_gpu_gb": peak}


def run(film: str, paths, cfg: dict, scene_a: str, scene_b: str, steps: int | None = None,
        frames: int | None = None, prompt: str | None = None, seed: int = 0, tag: str | None = None,
        device: str = "cuda", model: str | None = None, seconds: float | None = None) -> dict:
    from diffusers.utils import export_to_video, load_image

    from src import scenes as scenes_io
    from src.config import resolve_variant

    bc = model_config(cfg, model)
    steps, frames = steps or bc["steps"], frames_for(bc, seconds, frames)
    scenes = scenes_io.read_scenes(paths.scenes_json)
    a, b = scene_by_suffix(scenes, scene_a), scene_by_suffix(scenes, scene_b)
    out_dir = paths.data_root / "renders" / film / "bridges" / f"{a['scene_id'].rsplit('_', 1)[1]}_{b['scene_id'].rsplit('_', 1)[1]}"
    ta, tb = anchor_times(a, b, bc["source_fps"])
    first_png, last_png = out_dir / "first.png", out_dir / "last.png"
    extract_frame(cfg, paths.video, ta, first_png, bc["width"], bc["height"])
    extract_frame(cfg, paths.video, tb, last_png, bc["width"], bc["height"])

    if prompt is None:
        variant = resolve_variant(cfg, None)
        base = paths.data_root / "outputs" / film
        d = window_descriptions((base / "variants" / variant if variant else base) / "windows" / "descriptions.jsonl")
        prompt = build_prompt(d.get(a["windows"][-1]["window_id"]), d.get(b["windows"][0]["window_id"]))

    bridger = Bridger(bc, device)
    video, timing = bridger.generate(load_image(str(first_png)), load_image(str(last_png)), prompt, steps, frames, seed)
    name = f"bridge_{tag or f'{bc['name']}_{steps}steps_{frames}f_seed{seed}'}"
    export_to_video(video, str(out_dir / f"{name}.mp4"), fps=bc["fps"])
    meta = {"film": film, "from_scene": a["scene_id"], "to_scene": b["scene_id"], "first_frame_time": ta,
            "last_frame_time": tb, "prompt": prompt, "model_name": bc["name"], "model": bc["model"], "lora": bc.get("lora"), "revision": bc["revision"],
            "steps": steps, "num_frames": frames, "fps": bc["fps"], "width": bc["width"], "height": bc["height"],
            "guidance_scale": bc["guidance_scale"], "seed": seed, "model_load_s": bridger.load_s, **timing}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {**meta, "output": str(out_dir / f"{name}.mp4")}


# ---------------------------------------------------------------------------------------------
# Regeneration test: recreate a real piece of the film from its first frame, last frame and a
# text description, then compare the generated piece with the original.

def cut_original(cfg: dict, video: Path, start: float, frames: int, fps: int, out: Path, width: int, height: int) -> None:
    """The original piece, resampled to the generator's size and frame rate (video only)."""
    cmd = [ffmpeg_exe(cfg), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video),
           "-map", "0:v:0", "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos,setsar=1,format=yuv420p",
           "-frames:v", str(frames), "-c:v", "libx264", "-crf", "16", str(out)]
    subprocess.run(cmd, check=True)


def similarity(cfg: dict, generated: Path, original: Path) -> dict:
    """Mean SSIM and PSNR of the generated frames against the original frames (same index)."""
    import re
    cmd = [ffmpeg_exe(cfg), "-hide_banner", "-i", str(generated), "-i", str(original), "-filter_complex",
           "[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]ssim;[0:v][1:v]psnr", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    ssim = re.search(r"SSIM.*All:([0-9.]+)", err)
    psnr = re.search(r"PSNR.*average:([0-9.inf]+)", err)
    return {"ssim": float(ssim.group(1)) if ssim else None, "psnr_db": float(psnr.group(1)) if psnr else None}


def side_by_side(cfg: dict, original: Path, generated: Path, out: Path, font: str | None) -> None:
    def label(text: str, colour: str) -> str:
        if not font:
            return "null"
        return (f"drawtext=fontfile={font}:text='{text}':fontsize=32:fontcolor=white:box=1:"
                f"boxcolor={colour}@0.7:boxborderw=10:x=24:y=24")
    fc = (f"[0:v]{label('ORIGINAL', 'black')}[a];[1:v]{label('GENERATED', 'red')}[b];[a][b]hstack=inputs=2,"
          f"scale=1920:-2,format=yuv420p")
    cmd = [ffmpeg_exe(cfg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(original), "-i", str(generated),
           "-filter_complex", fc, "-c:v", "libx264", "-crf", "18", str(out)]
    subprocess.run(cmd, check=True)


def span_caption(scenes: list[dict], descriptions: dict[str, dict], start: float, end: float) -> str:
    """Prompt for a piece of the film: location and first event sentence of the window that covers it."""
    mid = (start + end) / 2
    for s in scenes:
        for w in s.get("windows", []):
            if w["start"] <= mid < w["end"] and w["window_id"] in descriptions:
                d = descriptions[w["window_id"]]
                return (f"A realistic live-action film shot. {(d.get('location') or '').rstrip('. ')}. "
                        f"{first_sentences(d.get('events'), 1)} Natural motion, no text, no captions.")
    return "A realistic live-action film shot. Natural motion, no text, no captions."


def run_span(film: str, paths, cfg: dict, start: float, steps: int | None = None, frames: int | None = None,
             prompt: str | None = None, seed: int = 0, device: str = "cuda", model: str | None = None,
             seconds: float | None = None) -> dict:
    """Regenerate the piece of the film that starts at `start` and lasts `frames` generator frames."""
    from diffusers.utils import export_to_video, load_image

    from src import scenes as scenes_io
    from src.config import resolve_variant

    bc = model_config(cfg, model)
    steps, frames = steps or bc["steps"], frames_for(bc, seconds, frames)
    end = start + (frames - 1) / bc["fps"]            # time of the last generated frame
    quarter = 0.25 / bc["source_fps"]
    out_dir = paths.data_root / "renders" / film / "regen" / f"{start:.2f}_{(frames - 1) / bc['fps']:.1f}s"
    size = f"{bc['width']}x{bc['height']}_{bc['fps']}fps"
    first_png, last_png = out_dir / f"first_{bc['width']}x{bc['height']}.png", out_dir / f"last_{bc['width']}x{bc['height']}.png"
    extract_frame(cfg, paths.video, start - quarter, first_png, bc["width"], bc["height"])
    extract_frame(cfg, paths.video, end - quarter, last_png, bc["width"], bc["height"])
    original = out_dir / f"original_{size}.mp4"
    cut_original(cfg, paths.video, start - quarter, frames, bc["fps"], original, bc["width"], bc["height"])

    if prompt is None:
        variant = resolve_variant(cfg, None)
        base = paths.data_root / "outputs" / film
        d = window_descriptions((base / "variants" / variant if variant else base) / "windows" / "descriptions.jsonl")
        prompt = span_caption(scenes_io.read_scenes(paths.scenes_json), d, start, end)

    bridger = Bridger(bc, device)
    video, timing = bridger.generate(load_image(str(first_png)), load_image(str(last_png)), prompt, steps, frames, seed)
    name = f"{bc['name']}_{steps}steps_{frames}f_seed{seed}"
    generated = out_dir / f"{name}.mp4"
    export_to_video(video, str(generated), fps=bc["fps"])
    font = next((f for f in bc.get("label_fonts", []) if Path(f).exists()), None)
    side_by_side(cfg, original, generated, out_dir / f"{name}_vs_original.mp4", font)
    meta = {"film": film, "start": start, "end": end, "prompt": prompt, "model_name": bc["name"], "model": bc["model"], "lora": bc.get("lora"),
            "revision": bc["revision"], "steps": steps, "num_frames": frames, "fps": bc["fps"],
            "width": bc["width"], "height": bc["height"], "guidance_scale": bc["guidance_scale"], "seed": seed,
            "model_load_s": bridger.load_s, **timing, **similarity(cfg, generated, original)}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {**meta, "output": str(generated), "comparison": str(out_dir / f"{name}_vs_original.mp4")}
