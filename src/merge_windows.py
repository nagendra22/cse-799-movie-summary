"""Step 6: one description and one embedding per scene, from its windows."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import scenes as scenes_io, textmodel
from .config import FilmPaths

FIELDS = ("characters", "location", "events", "state_change", "tone", "dialogue_summary")

SCHEMA = {"type": "object",
          "properties": {"characters": {"type": "array", "items": {"type": "string"}},
                         **{k: {"type": "string"} for k in FIELDS[1:]}},
          "required": list(FIELDS)}

SYSTEM = "You merge descriptions of consecutive parts of one film scene into a single description. Reply with JSON only."

PROMPT = """One scene of the film "{title}" was described in {n} consecutive parts. The parts overlap by a few seconds, so the end of one part and the start of the next may describe the same moment. The parts were written independently, so the same person may be described differently in each part.

{parts}

Write ONE description of the whole scene as a JSON object with these keys:
- "characters": list of the people in the scene. Merge entries that are clearly the same person. Use a name only if a part gives it.
- "location": where and when the scene takes place.
- "events": what happens over the whole scene, in order, in 2-5 sentences.
- "state_change": what is different at the END of the scene compared with its START (a goal, a relationship, what someone knows, what is at stake). If nothing changes, say "No change."
- "tone": the mood in a few words.
- "dialogue_summary": what is said, in 1-3 sentences. If nobody speaks, say "No dialogue."
Use only what the parts say. Do not add events, names or motives that are not in them."""


def load_window_descriptions(paths: FilmPaths) -> dict[str, dict]:
    f = paths.outputs_dir / "windows" / "descriptions.jsonl"
    return {r["window_id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}


def merge_prompt(title: str, windows: list[dict]) -> str:
    parts = []
    for i, w in enumerate(windows, start=1):
        desc = {k: w[k] for k in FIELDS}
        parts.append(f"Part {i} of {len(windows)} ({w['end'] - w['start']:.0f} s):\n{json.dumps(desc, ensure_ascii=False)}")
    return PROMPT.format(title=title, n=len(windows), parts="\n\n".join(parts))


def merge_scene(scene: dict, win: dict[str, dict], title: str, ask: Callable[[str], dict]) -> tuple[dict, str]:
    """Returns (description, how) where how is 'single', 'merged' or 'missing'."""
    usable = [win[w["window_id"]] for w in scene["windows"]
              if w["window_id"] in win and win[w["window_id"]].get("events") is not None]
    if not usable:
        return {"scene_id": scene["scene_id"], **{k: ([] if k == "characters" else "") for k in FIELDS}}, "missing"
    if len(usable) == 1:
        return {"scene_id": scene["scene_id"], **{k: usable[0][k] for k in FIELDS}}, "single"
    obj = ask(merge_prompt(title, usable))
    return {"scene_id": scene["scene_id"], **{k: obj[k] for k in FIELDS}}, "merged"


def average_embeddings(paths: FilmPaths, scenes: list[dict], force: bool = False) -> int:
    """Per scene: the plain mean of its windows' embeddings, for each pooling. Window files are kept."""
    src, dst = paths.outputs_dir / "embeddings" / "windows", paths.outputs_dir / "embeddings" / "scenes"
    dst.mkdir(parents=True, exist_ok=True)
    written = 0
    for s in scenes:
        out = dst / f"{s['scene_id']}.npz"
        if out.exists() and not force:
            continue
        loaded = [np.load(src / f"{w['window_id']}.npz") for w in s["windows"]]
        np.savez(out, **{k: np.mean([z[k] for z in loaded], axis=0).astype(np.float32) for k in loaded[0].files})
        written += 1
    return written


def model_dir(paths: FilmPaths, model: str) -> Path:
    return paths.outputs_dir / "text" / textmodel.slug(model)


def merge_film(film: str, paths: FilmPaths, cfg: dict, model: str, force: bool = False) -> dict | None:
    out = model_dir(paths, model) / "descriptions.jsonl"
    if out.exists() and not force:
        return None
    tc = cfg["text_models"]
    title = cfg["films"][film]["title"]
    scenes = scenes_io.read_scenes(paths.scenes_json)
    win = load_window_descriptions(paths)
    usages, lines, kinds = [], [], {"single": 0, "merged": 0, "missing": 0}
    t = time.time()

    def ask(prompt: str) -> dict:
        obj, usage = textmodel.chat_json(tc, model, SYSTEM, prompt, SCHEMA)
        usages.append(usage)
        return obj

    for s in scenes:
        desc, how = merge_scene(s, win, title, ask)
        kinds[how] += 1
        lines.append(json.dumps(desc, ensure_ascii=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"step": "merge_windows", "model": model, "scenes": len(scenes), **kinds,
               "seconds": round(time.time() - t, 1),
               "input_tokens": sum(u["input_tokens"] for u in usages),
               "output_tokens": sum(u["output_tokens"] for u in usages),
               "calls_retried": sum(u["attempts"] > 1 for u in usages)}
    (out.parent / "merge_timing.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary
