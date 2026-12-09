"""Step 5, memory variant: describe the clips in film order, giving the model its own notes so far.

After each clip a text model updates the notes (a cast list and a story-so-far) from that
clip's description and subtitles. The notes never contain anything from later clips or from
the script. Output goes to data/outputs/<film>/variants/memory/, next to the standard run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import describe, textmodel

EMPTY_NOTES = {"cast": [], "story": ""}

INSTRUCTIONS = """This is the next clip from the feature film "{title}". You have watched the film up to this point. Watch and listen to this clip, then describe it.
{subtitle_block}
Your notes on the film so far (from earlier clips only):
{notes}

Reply with one JSON object and nothing else, with exactly these keys:
- "characters": list of the people who appear or speak in THIS clip. If a person is someone in your cast notes, use that entry's label exactly as written there (for example "P2 (Runa)" or "P3"). If nobody in the notes matches, give a short description such as "older man in a grey coat". Do not list people from the notes who are not in this clip.
- "location": where and when the clip takes place.
- "events": what happens in this clip, in order, in 2-4 sentences. Only what can be seen or heard in this clip. Refer to known people by their labels.
- "state_change": what is different at the end of the clip compared with its start (a goal, a relationship, what someone knows, what is at stake), given the story so far. If nothing changes, say "No change."
- "tone": the mood in a few words.
- "dialogue_summary": what is said and by whom, in 1-2 sentences. If nobody speaks, say "No dialogue."
Do not invent names, events or dialogue that are not in the clip. Do not repeat the notes as if they happened in this clip."""

NOTES_SYSTEM = "You keep running notes for a viewer who is watching a film one clip at a time. Reply with JSON only."

NOTES_PROMPT = """The viewer has just watched one more clip of the film "{title}". Update the notes.

Notes before this clip:
{notes}

Description of the new clip (written by the viewer):
{description}

Subtitles heard in the new clip:
{subtitles}

Return the updated notes as JSON {{"cast": [...], "story": "..."}}.
- "cast": one entry per person who matters so far: {{"id": "P1", "name": "...", "appearance": "...", "about": "..."}}.
  - Keep existing ids. Give a new person the next free id.
  - "name" is the person's name if the dialogue or description has given it for that person; otherwise an empty string. Do not guess names.
  - "appearance": how to recognise them, at most 15 words. "about": who they are and what they want, at most 30 words.
  - Merge two entries only when it is clear they are the same person. At most {max_cast} entries: drop one-off background people first.
- "story": the story so far in at most {story_words} words, in order, including this clip. Shorten older events to make room.
Use only the information given here. Do not add anything from outside it."""

NOTES_SCHEMA = {"type": "object",
                "properties": {"cast": {"type": "array", "items": {
                    "type": "object",
                    "properties": {k: {"type": "string"} for k in ("id", "name", "appearance", "about")},
                    "required": ["id", "name", "appearance", "about"]}},
                    "story": {"type": "string"}},
                "required": ["cast", "story"]}


def cast_label(entry: dict) -> str:
    return f"{entry['id']} ({entry['name']})" if entry.get("name") else entry["id"]


def render_notes(notes: dict) -> str:
    if not notes["cast"] and not notes["story"]:
        return "No notes yet: this is the first clip."
    cast = "\n".join(f"- {cast_label(c)}: {c['appearance']}. {c['about']}" for c in notes["cast"]) or "- nobody yet"
    return f"Cast so far:\n{cast}\nStory so far: {notes['story']}"


def build_prompt(title: str, subtitles: list[dict], notes: dict) -> str:
    return INSTRUCTIONS.format(title=title, subtitle_block=describe.subtitle_block(subtitles),
                               notes=render_notes(notes))


def notes_prompt(title: str, notes: dict, description: dict, subtitles: list[dict], mc: dict) -> str:
    subs = "\n".join(s["text"] for s in subtitles) or "(none)"
    return NOTES_PROMPT.format(title=title, notes=render_notes(notes), subtitles=subs,
                               description=json.dumps(description, ensure_ascii=False),
                               max_cast=mc["max_cast"], story_words=mc["story_words"])


def run(film: str, clips_dir: Path, out_dir: Path, cfg: dict, device: str = "auto", force: bool = False,
        limit: int | None = None) -> dict:
    """Describe clips in order with memory. `limit` = stop after the first N clips of the film."""
    dc, mc, tc = cfg["describe"], cfg["memory"], cfg["text_models"]
    manifest = json.loads((clips_dir / "clips.json").read_text(encoding="utf-8"))
    title = cfg["films"][film]["title"]
    vdir = out_dir / "variants" / "memory"
    jsonl, notes_dir = vdir / "windows" / "descriptions.jsonl", vdir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    if force:
        jsonl.unlink(missing_ok=True)

    clips = manifest["clips"][:limit] if limit else manifest["clips"]
    done = describe.load_done(jsonl)
    # Memory is sequential: resume after the longest finished run of clips from the start.
    n_done = 0
    while n_done < len(clips) and clips[n_done]["window_id"] in done:
        n_done += 1
    notes = EMPTY_NOTES
    if n_done:
        notes = json.loads((notes_dir / f"{clips[n_done - 1]['window_id']}.json").read_text(encoding="utf-8"))["after"]
    todo = clips[n_done:]
    if not todo:
        return {"described_now": 0, "total": len(clips), "records": []}

    describer = describe.Describer(dc, device)
    records = []
    for c in todo:
        r = describer.describe(clips_dir / c["file"], title, c["subtitles"], manifest["settings"]["fps"],
                               manifest["settings"]["audio_rate_hz"],
                               prompt=build_prompt(title, c["subtitles"], notes))
        r.pop("embeddings")  # video/audio embeddings do not depend on the prompt; the standard run has them
        desc = r.pop("description")
        t = time.time()
        after = notes
        if desc is not None:
            after, _ = textmodel.chat_json(tc, mc["notes_model"], NOTES_SYSTEM,
                                           notes_prompt(title, notes, desc, c["subtitles"], mc), NOTES_SCHEMA,
                                           think=mc["notes_think"])
        notes_s = round(time.time() - t, 2)
        (notes_dir / f"{c['window_id']}.json").write_text(
            json.dumps({"before": notes, "after": after}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        rec = {"window_id": c["window_id"], "scene_id": c["scene_id"], "start": c["start"], "end": c["end"],
               **(desc or {k: None for k in describe.FIELDS}), **r, "seconds_notes": notes_s,
               "over_token_budget": r["input_tokens"] > dc["token_budget"], "model": dc["model"],
               "notes_model": mc["notes_model"]}
        done[c["window_id"]] = rec
        records.append(rec)
        with open(jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        notes = after
        print(f"  {c['window_id']}: {r['input_tokens']} input tokens, Qwen {r['seconds_prepare'] + r['seconds_model']:.1f} s, "
              f"notes {notes_s:.1f} s, cast {len(notes['cast'])}", flush=True)
    textmodel.unload(tc, mc["notes_model"])
    return {"described_now": len(records), "total": len(clips), "records": records, "device": describer.device}
