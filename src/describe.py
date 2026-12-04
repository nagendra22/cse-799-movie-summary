"""Step 5: describe each clip with Qwen2.5-Omni and save pooled embeddings.

Self-contained: reads only data/clips/<film>/ (clips.json and the clips) and writes to
data/outputs/<film>/. Needs torch, transformers, av, numpy and pyyaml (requirements-thor.txt).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

FIELDS = ("characters", "location", "events", "state_change", "tone", "dialogue_summary")

SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
                 "perceiving auditory and visual inputs, as well as generating text and speech.")

INSTRUCTIONS = """This is a clip from the feature film "{title}". Watch and listen to it, then describe it.
{subtitle_block}
Reply with one JSON object and nothing else, with exactly these keys:
- "characters": list of the people who appear or speak. Use a name only if it is spoken or shown; otherwise a short description such as "older man in a grey coat".
- "location": where and when the clip takes place.
- "events": what happens, in order, in 2-4 sentences. Only what can be seen or heard.
- "state_change": what is different at the end of the clip compared with its start (a goal, a relationship, what someone knows, what is at stake). If nothing changes, say "No change."
- "tone": the mood in a few words.
- "dialogue_summary": what is said, in 1-2 sentences. If nobody speaks, say "No dialogue."
Do not invent names, events or dialogue that are not in the clip."""


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_clip(path: Path, audio_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """All video frames as (T, H, W, 3) uint8 and the audio as mono float32 at audio_rate."""
    import av

    with av.open(str(path)) as c:
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return frames, np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=audio_rate)
        chunks = []
        for frame in c.decode(audio=0):
            chunks += [r.to_ndarray().reshape(-1) for r in resampler.resample(frame)]
        chunks += [r.to_ndarray().reshape(-1) for r in resampler.resample(None)]
    return frames, np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def subtitle_block(subtitles: list[dict]) -> str:
    if subtitles:
        lines = "\n".join(f"[{round(s['t'])} s] {s['text']}" for s in subtitles)
        return f"\nSubtitles for this clip (time from the start of the clip):\n{lines}\n"
    return "\nThis clip has no subtitles.\n"


def build_prompt(title: str, subtitles: list[dict]) -> str:
    return INSTRUCTIONS.format(title=title, subtitle_block=subtitle_block(subtitles))


def parse_description(text: str) -> dict | None:
    """The JSON object in the model's reply with exactly the expected fields, or None."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    obj = None
    for candidate in (m.group(0), m.group(0).replace('\\"', '"')):  # some replies escape every quote
        try:
            obj = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(obj, dict) or any(k not in obj for k in FIELDS):
        return None
    out = {k: obj[k] for k in FIELDS}
    if isinstance(out["characters"], str):
        out["characters"] = [out["characters"]]
    if not isinstance(out["characters"], list):
        return None
    out["characters"] = list(dict.fromkeys(str(c) for c in out["characters"]))
    for k in FIELDS[1:]:
        out[k] = out[k] if isinstance(out[k], str) else json.dumps(out[k], ensure_ascii=False)
    return out


def pool(hidden: "np.ndarray", ids: "np.ndarray", video_id: int, audio_id: int) -> dict[str, np.ndarray]:
    """Poolings of the last hidden layer over the input positions (hidden: (T, D), ids: (T,))."""
    video, audio = ids == video_id, ids == audio_id
    media = video | audio
    zero = np.zeros(hidden.shape[1], dtype=np.float32)

    def mean(mask):
        return hidden[mask].mean(axis=0).astype(np.float32) if mask.any() else zero

    return {"media_mean": mean(media), "video_mean": mean(video), "audio_mean": mean(audio),
            "all_mean": hidden.mean(axis=0).astype(np.float32), "last_token": hidden[-1].astype(np.float32)}


class Describer:
    def __init__(self, dc: dict, device: str):
        import torch
        import transformers

        self.torch = torch
        self.dc = dc
        self.device = pick_device(device)
        dtype = getattr(torch, dc["dtype"]) if self.device != "cpu" else torch.float32
        # Qwen2.5-Omni and Qwen3-Omni share the same processor interface and thinker/talker layout.
        prefix = "Qwen3OmniMoe" if dc.get("backend") == "qwen3_omni" else "Qwen2_5Omni"
        self.system_prompt = dc.get("system_prompt", SYSTEM_PROMPT)
        revision = dc.get("revision")
        self.processor = getattr(transformers, prefix + "Processor").from_pretrained(dc["model"], revision=revision)
        model = getattr(transformers, prefix + "ForConditionalGeneration").from_pretrained(
            dc["model"], revision=revision, dtype=dtype)
        model.disable_talker()  # text only; the speech generator is not needed
        self.thinker = model.thinker.to(self.device).eval()
        self.video_id = self.processor.video_token_id
        self.audio_id = self.processor.audio_token_id

    def describe(self, clip_path: Path, title: str, subtitles: list[dict], fps: float, audio_rate: int,
                 prompt: str | None = None) -> dict:
        """Describe one clip. `prompt` replaces the standard prompt (used by the memory variant)."""
        torch = self.torch
        t0 = time.time()
        frames, audio = read_clip(clip_path, audio_rate)
        if len(frames) % 2:  # the model reads frames in pairs
            frames = np.concatenate([frames, frames[-1:]])
        messages = [{"role": "user", "content": [{"type": "video"},
                                                 {"type": "text", "text": prompt or build_prompt(title, subtitles)}]}]
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        template_kwargs = {"enable_thinking": self.dc["enable_thinking"]} if "enable_thinking" in self.dc else {}
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  **template_kwargs)
        has_audio = len(audio) >= audio_rate // 10
        kwargs = dict(text=text, videos=[frames], return_tensors="pt",
                      videos_kwargs={"fps": fps, "do_sample_frames": False})
        if has_audio:
            kwargs.update(audio=[audio], audio_from_video_indices=[0], load_audio_from_video=True)
        inputs = self.processor(**kwargs).to(self.device)
        for k, v in inputs.items():
            if torch.is_floating_point(v):
                inputs[k] = v.to(self.thinker.dtype)
        ids = inputs["input_ids"][0]
        n_in = int(ids.shape[0])
        t1 = time.time()
        tok = self.processor.tokenizer
        # The thinker's own generation config does not always carry the end-of-turn token.
        stops = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(t, int) and t >= 0}
        gen = dict(max_new_tokens=self.dc["max_new_tokens"], repetition_penalty=self.dc["repetition_penalty"],
                   eos_token_id=sorted(stops))
        with torch.inference_mode():
            out = self.thinker.generate(**inputs, **gen, do_sample=False,
                                        return_dict_in_generate=True, output_hidden_states=True)
        # hidden_states[0] is the pass over the prompt; its last entry is the final layer.
        hidden = out.hidden_states[0][-1][0].float().cpu().numpy()
        new_tokens = out.sequences[0, n_in:]
        reply = self._reply(new_tokens)
        del out
        retries = 0
        while parse_description(reply) is None and retries < self.dc["retries"]:
            # Greedy decoding sometimes loops; sample instead. The embedding is from the first pass.
            retries += 1
            torch.manual_seed(retries)
            with torch.inference_mode():
                seq = self.thinker.generate(**inputs, **gen, do_sample=True, temperature=self.dc["retry_temperature"])
            new_tokens = seq[0, n_in:]
            reply = self._reply(new_tokens)
        ids_np = ids.cpu().numpy()
        t2 = time.time()
        return {
            "raw": reply,
            "description": parse_description(reply),
            "embeddings": pool(hidden, ids_np, self.video_id, self.audio_id),
            "input_tokens": n_in,
            "video_tokens": int((ids_np == self.video_id).sum()),
            "audio_tokens": int((ids_np == self.audio_id).sum()),
            "output_tokens": int(new_tokens.shape[0]),
            "retries": retries,
            "frames": int(len(frames)),
            "seconds_prepare": round(t1 - t0, 2),
            "seconds_model": round(t2 - t1, 2),
        }

    def _reply(self, tokens) -> str:
        text = self.processor.decode(tokens, skip_special_tokens=True)
        return text.split("</think>")[-1].strip()  # a reasoning model's answer follows its reasoning


def load_done(jsonl: Path) -> dict[str, dict]:
    if not jsonl.exists():
        return {}
    return {r["window_id"]: r for r in map(json.loads, jsonl.read_text(encoding="utf-8").splitlines()) if r}


def run(film: str, clips_dir: Path, out_dir: Path, cfg: dict, device: str = "auto", force: bool = False,
        limit: int | None = None, only: list[str] | None = None, variant: str | None = None,
        first: int | None = None) -> dict:
    """`variant` = a key under describe_variants in config.yaml (another model, output under
    variants/<variant>/). `first` restricts the run to the first N clips of the film."""
    if variant:
        dc = cfg["describe_variants"][variant]
        out_dir = out_dir / "variants" / variant
    else:
        dc = cfg["describe"]
    manifest = json.loads((clips_dir / "clips.json").read_text(encoding="utf-8"))
    title = cfg["films"][film]["title"]
    jsonl = out_dir / "windows" / "descriptions.jsonl"
    emb_dir = out_dir / "embeddings" / "windows"
    emb_dir.mkdir(parents=True, exist_ok=True)
    jsonl.parent.mkdir(parents=True, exist_ok=True)

    done = {} if force else load_done(jsonl)
    todo = [c for i, c in enumerate(manifest["clips"])
            if (only is None or c["window_id"] in only)
            and not (c["window_id"] in done and (emb_dir / f"{c['window_id']}.npz").exists())
            and (first is None or i < first)]
    if limit:
        todo = todo[:limit]
    if not todo:
        return {"described_now": 0, "total": len(manifest["clips"]), "records": []}

    t_load = time.time()
    if dc.get("backend") == "wemm":
        from .describe_wemm import WemmDescriber
        describer = WemmDescriber(dc, device)
    else:
        describer = Describer(dc, device)
    load_s = time.time() - t_load
    records = []
    for c in todo:
        r = describer.describe(clips_dir / c["file"], title, c["subtitles"],
                               manifest["settings"]["fps"], manifest["settings"]["audio_rate_hz"])
        if r["description"] is None:
            print(f"  {c['window_id']}: reply was not valid JSON after {r['retries']} retries", flush=True)
        np.savez(emb_dir / f"{c['window_id']}.npz", **r.pop("embeddings"))
        rec = {"window_id": c["window_id"], "scene_id": c["scene_id"], "start": c["start"], "end": c["end"],
               **(r.pop("description") or {k: None for k in FIELDS}), **r,
               "over_token_budget": r["input_tokens"] > dc["token_budget"], "model": dc["model"]}
        done[c["window_id"]] = rec
        records.append(rec)
        # Rewrite the whole file in clip order so a rerun or --force never leaves duplicates.
        order = [m["window_id"] for m in manifest["clips"] if m["window_id"] in done]
        tmp = jsonl.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(done[w], ensure_ascii=False) + "\n" for w in order), encoding="utf-8")
        tmp.replace(jsonl)
        print(f"  {c['window_id']}: {r['input_tokens']} input tokens, {r['output_tokens']} output tokens, "
              f"{r['seconds_prepare'] + r['seconds_model']:.1f} s", flush=True)
    return {"described_now": len(records), "total": len(manifest["clips"]), "records": records,
            "model_load_s": round(load_s, 1), "device": describer.device}
