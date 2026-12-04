"""Step 7: a synopsis of the film from the scene descriptions, every sentence citing scene ids."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import scenes as scenes_io, textmodel
from .config import FilmPaths
from .merge_windows import FIELDS, model_dir

SCHEMA = {"type": "object",
          "properties": {"sentences": {"type": "array", "items": {
              "type": "object",
              "properties": {"paragraph": {"type": "integer"}, "text": {"type": "string"},
                             "scenes": {"type": "array", "items": {"type": "string"}}},
              "required": ["paragraph", "text", "scenes"]}}},
          "required": ["sentences"]}

SYSTEM = "You write film synopses strictly from the scene descriptions you are given. Reply with JSON only."

PROMPT = """Below are descriptions of {what} of the film "{title}", in story order. Each was written by a model that watched only that scene, so the same character may be described differently from scene to scene, and names are often missing. Work out who is who where the descriptions allow it.

{scenes}

Write a synopsis of {target} in about {words} words: who the main characters are, what they want, and how the situation changes from beginning to end. Give most weight to each scene's "state_change".

Rules:
- Return a JSON object {{"sentences": [...]}}. Each item is one sentence: {{"paragraph": <number starting at 1>, "text": "<the sentence>", "scenes": ["s001", ...]}}.
- "scenes" lists the ids of the scenes that sentence is based on. Every sentence must cite at least one scene, and only scenes that support it.
- Use only what the descriptions say. If something is unclear or missing, leave it out rather than guess.
- Ignore credits."""


def short_id(scene_id: str) -> str:
    return scene_id.rsplit("_", 1)[1]


def scenes_block(descriptions: list[dict], scenes_by_id: dict[str, dict]) -> str:
    out = []
    for d in descriptions:
        s = scenes_by_id[d["scene_id"]]
        tag = " (credits)" if s.get("tag") == "credits" else ""
        body = {k: d[k] for k in FIELDS}
        out.append(f"{short_id(d['scene_id'])}{tag}, {s['end'] - s['start']:.0f} s: {json.dumps(body, ensure_ascii=False)}")
    return "\n".join(out)


def citation_problems(sentences: list[dict], valid_ids: set[str]) -> list[str]:
    problems = []
    for i, s in enumerate(sentences, start=1):
        if not s.get("text", "").strip():
            problems.append(f"sentence {i} is empty")
        if not s.get("scenes"):
            problems.append(f"sentence {i} cites no scene")
        for sid in s.get("scenes", []):
            if sid not in valid_ids:
                problems.append(f"sentence {i} cites unknown scene '{sid}'")
    return problems


def render_markdown(sentences: list[dict]) -> str:
    paragraphs: dict[int, list[str]] = {}
    for s in sentences:
        paragraphs.setdefault(s["paragraph"], []).append(f"{s['text'].strip()} [{', '.join(s['scenes'])}]")
    return "\n\n".join(" ".join(paragraphs[p]) for p in sorted(paragraphs))


def write_synopsis(cfg: dict, model: str, title: str, descriptions: list[dict], scenes_by_id: dict[str, dict],
                   whole_film: bool, words: int) -> tuple[list[dict], dict]:
    """Ask the model; retry once if a sentence lacks a valid citation. Returns (sentences, usage)."""
    valid = {short_id(d["scene_id"]) for d in descriptions}
    prompt = PROMPT.format(
        what="every scene" if whole_film else "a selection of scenes",
        target="the whole film" if whole_film else "what happens in these scenes only",
        title=title, words=words, scenes=scenes_block(descriptions, scenes_by_id))
    total = {"seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "attempts": 0}
    for _ in range(2):
        obj, usage = textmodel.chat_json(cfg["text_models"], model, SYSTEM, prompt, SCHEMA)
        for k in ("seconds", "input_tokens", "output_tokens"):
            total[k] += usage[k]
        total["attempts"] += 1
        sentences = obj["sentences"]
        if sentences and not citation_problems(sentences, valid):
            break
    total["citation_problems"] = citation_problems(sentences, valid)
    total["seconds"] = round(total["seconds"], 1)
    return sentences, total


def synopsis_film(film: str, paths: FilmPaths, cfg: dict, model: str, force: bool = False) -> dict | None:
    mdir = model_dir(paths, model)
    out = mdir / "synopsis.md"
    if out.exists() and not force:
        return None
    title = cfg["films"][film]["title"]
    descriptions = [json.loads(x) for x in (mdir / "descriptions.jsonl").read_text(encoding="utf-8").splitlines()]
    scenes_by_id = {s["scene_id"]: s for s in scenes_io.read_scenes(paths.scenes_json)}
    t = time.time()
    sentences, usage = write_synopsis(cfg, model, title, descriptions, scenes_by_id, whole_film=True,
                                      words=cfg["synopsis"]["words"])
    text = render_markdown(sentences)
    cited = {sid for s in sentences for sid in s["scenes"]}
    out.write_text(f"# {title}: synopsis\n\n{text}\n\n---\n\nWritten by `{model}` from the scene descriptions. "
                   f"Scene ids in brackets are the scenes each sentence draws on.\n", encoding="utf-8")
    (mdir / "synopsis.json").write_text(json.dumps({"sentences": sentences}, indent=1, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    summary = {"step": "synopsis", "model": model, "sentences": len(sentences), "words": len(text.split()),
               "scenes_cited": len(cited), "scenes_total": len(descriptions), **usage,
               "wall_seconds": round(time.time() - t, 1)}
    (mdir / "synopsis_timing.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary
