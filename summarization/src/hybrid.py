"""Hybrid reconstruction of a stretch of film: sparse real frames kept, the rest generated.

The stretch is laid on the generator's frame grid (e.g. 16 fps). Inside every shot a real frame
is kept every `piece_frames - 1` grid frames (2 s by default) and a first/last-frame video model
generates the frames between each pair of kept frames. Pieces never span a shot change. Frames
that no piece covers (the short tail of a shot, shots too short to generate) stay real. The
original audio is laid back over the result.

Output under data/work/<film>/hybrid/<name>/; pieces are saved one by one, so a stopped run
continues where it left off. Runs in the Wan environment (.venv-wan).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from src import keyframe_interp
from src.media import ffmpeg_exe


def plan_pieces(start: float, end: float, shot_changes: list[float], fps: int, piece_frames: int,
                min_piece_frames: int = 5, source_fps: float | None = None) -> tuple[int, list[tuple[int, int]]]:
    """Grid frames and pieces for the stretch [start, end).

    Returns (number of grid frames, [(first, last), ...]) with first/last as inclusive grid-frame
    indices; frame g shows the film at start + g / fps. Every piece has 4k+1 frames, lies inside
    one shot, and shares its end frames with its neighbours in the same shot.
    """
    assert (piece_frames - 1) % 4 == 0 and (min_piece_frames - 1) % 4 == 0
    total = int((end - start) * fps + 1e-6)
    cuts = sorted(c for c in shot_changes if start < c < end)
    bounds = [start, *cuts, end]
    pieces = []
    margin = 0.5 / source_fps if source_fps else 0.0
    for a, b in zip(bounds, bounds[1:]):
        # grid frames whose time lies in [a, b)
        g0 = -int(-((a - start) * fps - 1e-6) // 1)
        # A grid frame shows the NEAREST source frame, so one within half a source frame of the
        # cut already shows the next shot: the shot's last usable grid frame lies before that.
        g1 = min(total - 1, -int(-((b - margin - start) * fps - 1e-6) // 1) - 1)
        g = max(g0, 0)
        while g1 - g >= min_piece_frames - 1:
            span = min(piece_frames - 1, 4 * ((g1 - g) // 4))
            pieces.append((g, g + span))
            g += span
    return total, pieces


def cut_reference(cfg: dict, video: Path, start: float, frames: int, fps: int, out: Path, width: int, height: int) -> None:
    """The original stretch on the generator's grid: same size and frame rate, near-lossless."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(cfg), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video),
           "-map", "0:v:0", "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos,setsar=1,format=yuv420p",
           "-frames:v", str(frames), "-c:v", "libx264", "-crf", "10", "-preset", "fast", str(out)]
    subprocess.run(cmd, check=True)


def write_video(frames, path: Path, fps: int) -> None:
    import imageio
    imageio.mimwrite(str(path), frames, fps=fps, quality=9, macro_block_size=None)


def mux_audio(cfg: dict, silent: Path, video: Path, start: float, seconds: float, audio_track: int, out: Path) -> None:
    cmd = [ffmpeg_exe(cfg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent),
           "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(video),
           "-map", "0:v:0", "-map", f"1:a:{audio_track}", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", str(out)]
    subprocess.run(cmd, check=True)


def reuse_pieces(hybrid_root: Path, out_dir: Path, pieces: list[tuple[int, int]], start: float, model: str, seed: int) -> int:
    """Copy pieces that an earlier run already generated for the same stretch into this run.

    A piece is the same if the earlier run used the same model and seed and started at the same
    time (so the frame grid, the kept frames and the caption are the same) and covers the same
    grid frames. Returns the number of pieces copied.
    """
    import shutil
    missing = {f"p{a:06d}_{b:06d}" for a, b in pieces if not (out_dir / "pieces" / f"p{a:06d}_{b:06d}.mp4").exists()}
    copied = 0
    for report in sorted(hybrid_root.rglob("report.json")):
        if not missing:
            break
        if report.parent == out_dir:
            continue
        r = json.loads(report.read_text(encoding="utf-8"))
        if r.get("model") != model or abs(r.get("start", -1.0) - start) > 1e-6:
            continue
        for stem in sorted(missing):
            src = report.parent / "pieces" / f"{stem}.mp4"
            meta = src.with_suffix(".json")
            if src.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("seed") == seed:
                shutil.copy2(meta, out_dir / "pieces" / meta.name)
                shutil.copy2(src, out_dir / "pieces" / src.name)
                missing.discard(stem)
                copied += 1
    return copied


def run(film: str, paths, cfg: dict, start: float, end: float, name: str, model: str | None = None,
        seed: int = 0, device: str = "cuda", max_pieces: int | None = None, interpolator=None) -> dict:
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image

    from src import scenes as scenes_io
    from src.config import resolve_variant

    bc = keyframe_interp.model_config(cfg, model)
    hc = cfg["hybrid"]
    fps, w, h = bc["fps"], bc["width"], bc["height"]
    shots = json.loads(paths.shots_json.read_text(encoding="utf-8"))["shot_changes"]
    total, pieces = plan_pieces(start, end, shots, fps, hc["piece_frames"], hc["min_piece_frames"],
                                bc["source_fps"])
    out_dir = paths.hybrid_dir / f"{name}_{bc['name']}"
    pdir = out_dir / "pieces"
    pdir.mkdir(parents=True, exist_ok=True)

    quarter = 0.25 / bc["source_fps"]
    reference = out_dir / "original.mp4"
    if not reference.exists():
        cut_reference(cfg, paths.video, start - quarter, total, fps, reference, w, h)
    ref = iio.imread(str(reference), plugin="FFMPEG")
    total = min(total, len(ref))

    variant = resolve_variant(cfg, None)
    base = paths.analysis_root
    desc = keyframe_interp.window_descriptions((base / "variants" / variant if variant else base) / "windows" / "descriptions.jsonl")
    scenes = scenes_io.read_scenes(paths.scenes_json)

    reused = reuse_pieces(paths.hybrid_dir, out_dir, pieces, start, bc["name"], seed)
    if reused:
        print(f"reused {reused} of {len(pieces)} pieces from earlier runs", flush=True)
    todo = [p for p in pieces if not (pdir / f"p{p[0]:06d}_{p[1]:06d}.mp4").exists()]
    if max_pieces is not None:
        todo = todo[:max_pieces]
    if todo and interpolator is None:
        interpolator = keyframe_interp.Interpolator(bc, device)
    t_run = time.time()
    for n, (a, b) in enumerate(todo, start=1):
        prompt = keyframe_interp.span_caption(scenes, desc, start + a / fps, start + b / fps)
        video, timing = interpolator.generate(Image.fromarray(ref[a]), Image.fromarray(ref[b]), prompt,
                                         bc["steps"], b - a + 1, seed)
        frames = (np.clip(np.asarray(video), 0, 1) * 255).round().astype("uint8")
        stem = pdir / f"p{a:06d}_{b:06d}"
        write_video(frames, stem.with_suffix(".mp4.tmp.mp4"), fps)
        stem.with_suffix(".json").write_text(json.dumps(
            {"first": a, "last": b, "prompt": prompt, "seed": seed, "steps": bc["steps"],
             "seconds_total": timing["seconds_total"], "peak_gpu_gb": timing["peak_gpu_gb"]}, indent=2), encoding="utf-8")
        stem.with_suffix(".mp4.tmp.mp4").rename(stem.with_suffix(".mp4"))
        print(f"piece {n}/{len(todo)} (frames {a}-{b}): {timing['seconds_total']:.0f} s; "
              f"elapsed {(time.time() - t_run) / 60:.1f} min", flush=True)

    done = [p for p in pieces if (pdir / f"p{p[0]:06d}_{p[1]:06d}.mp4").exists()]
    out = ref[:total].copy()
    generated = np.zeros(total, dtype=bool)
    for a, b in done:
        g = iio.imread(str(pdir / f"p{a:06d}_{b:06d}.mp4"), plugin="FFMPEG")
        k = min(len(g), b - a + 1, total - a)
        out[a:a + k] = g[:k]
        generated[a:a + k] = True
        generated[[a, min(a + k - 1, total - 1)]] = False      # the kept real frames at both ends
        out[a] = ref[a]
        out[min(b, total - 1)] = ref[min(b, total - 1)]
    track = cfg.get("films", {}).get(film, {}).get("audio_track", 0)
    silent = out_dir / "hybrid_silent.mp4"
    write_video(out, silent, fps)
    final = out_dir / "hybrid.mp4"
    mux_audio(cfg, silent, paths.video, start, total / fps, track, final)
    font = next((f for f in bc.get("label_fonts", []) if Path(f).exists()), None)
    compare = out_dir / "hybrid_vs_original.mp4"
    keyframe_interp.side_by_side(cfg, reference, silent, compare.with_suffix(".silent.mp4"), font)
    mux_audio(cfg, compare.with_suffix(".silent.mp4"), paths.video, start, total / fps, track, compare)
    compare.with_suffix(".silent.mp4").unlink()

    secs = [json.loads((pdir / f"p{a:06d}_{b:06d}.json").read_text())["seconds_total"] for a, b in done]
    report = {"film": film, "start": start, "end": end, "model": bc["name"], "fps": fps, "width": w, "height": h,
              "grid_frames": total, "pieces_planned": len(pieces), "pieces_done": len(done),
              "frames_generated": int(generated.sum()), "frames_real": int(total - generated.sum()),
              "share_generated": float(generated.mean()), "generation_seconds": sum(secs),
              "seconds_per_piece": sum(secs) / len(secs) if secs else None,
              "model_load_s": interpolator.load_s if interpolator else None,
              **keyframe_interp.similarity(cfg, silent, reference)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {**report, "output": str(final), "comparison": str(compare)}


def join_videos(cfg: dict, files: list[Path], out: Path) -> float:
    """Join videos of the same size and frame rate end to end (re-encoded once). Returns the duration."""
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{f.resolve()}'\n" for f in files), encoding="utf-8")
    subprocess.run([ffmpeg_exe(cfg), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-c:a", "aac",
                    "-b:a", "160k", str(out)], check=True)
    listing.unlink()
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True)
    return float(probe.stdout.strip())


def run_plan(film: str, paths, cfg: dict, ranges: list[tuple[str, float, float]], name: str,
             model: str | None = None, seed: int = 0, device: str = "cuda") -> dict:
    """Hybrid version of a summary plan: every range is reconstructed (sparse real frames, the rest
    generated, original audio) and the results are joined in plan order."""
    bc = keyframe_interp.model_config(cfg, model)
    interpolator, reports, t0 = None, [], time.time()
    for i, (sid, a, b) in enumerate(ranges):
        sub = f"{name}/{i:02d}_{sid}"
        done_dir = paths.hybrid_dir / f"{sub}_{bc['name']}"
        if interpolator is None and not (done_dir / "report.json").exists():
            interpolator = keyframe_interp.Interpolator(bc, device)
        r = run(film, paths, cfg, a, b, sub, model=model, seed=seed, device=device, interpolator=interpolator)
        reports.append({"scene": sid, **r})
        print(f"range {i + 1}/{len(ranges)} {sid} ({b - a:.0f} s) done: SSIM {r['ssim']}; "
              f"elapsed {(time.time() - t0) / 3600:.2f} h", flush=True)
    out_dir = paths.results_dir / f"{name}_hybrid"
    out_dir.mkdir(parents=True, exist_ok=True)
    seconds = join_videos(cfg, [Path(r["output"]) for r in reports], out_dir / "hybrid_summary.mp4")
    join_videos(cfg, [Path(r["comparison"]) for r in reports], out_dir / "hybrid_summary_vs_original.mp4")
    frames = sum(r["grid_frames"] for r in reports)
    gen = sum(r["frames_generated"] for r in reports)
    summary = {"film": film, "model": bc["name"], "width": bc["width"], "height": bc["height"], "fps": bc["fps"],
               "ranges": len(reports), "seconds": seconds, "planned_seconds": sum(b - a for _, a, b in ranges),
               "frames": frames, "frames_generated": gen, "share_generated": gen / frames,
               "generation_seconds": sum(r["generation_seconds"] for r in reports),
               "ssim_by_range": {f"{i:02d}_{r['scene']}": r["ssim"] for i, r in enumerate(reports)},
               "ssim_mean_weighted": sum(r["ssim"] * r["grid_frames"] for r in reports) / frames}
    (out_dir / "report.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return {**summary, "output": str(out_dir / "hybrid_summary.mp4"),
            "comparison": str(out_dir / "hybrid_summary_vs_original.mp4")}
