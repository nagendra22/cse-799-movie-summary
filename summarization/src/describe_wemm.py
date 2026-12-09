"""Step 5 with WeMM-Video instead of Qwen2.5-Omni (comparison variant).

Same prompt, same clips, same output fields as src/describe.py. Runs in its own environment
(.venv-wemm, requirements-wemm-thor.txt). The model ships its own processor and model code
(trust_remote_code); the revision is pinned in config.yaml.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from . import describe


def _decode_video_pyav(source, *, fps=2.0, num_frames=None, min_frames=4, max_frames=128, **kwargs):
    """Replacement for the model's torchcodec video reader, with the same return values."""
    import av

    with av.open(str(source)) as c:
        stream = c.streams.video[0]
        origin_fps = float(stream.average_rate)
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    total = len(frames)
    lower = -(-int(min_frames) // 2) * 2
    upper = min(int(max_frames), total) // 2 * 2
    desired = num_frames if num_frames is not None else total / origin_fps * float(fps)
    count = int(min(max(desired, lower), upper, total)) // 2 * 2
    indices = np.linspace(0, total - 1, count, dtype=int).tolist()
    picked = frames[indices]
    meta = dict(total_num_frames=total, fps=origin_fps, frames_indices=indices, duration=total / origin_fps,
                width=int(picked.shape[2]), height=int(picked.shape[1]), video_backend="pyav")
    return picked, meta


class WemmDescriber:
    def __init__(self, dc: dict, device: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.dc = dc
        self.device = describe.pick_device(device)
        dtype = getattr(torch, dc["dtype"]) if self.device != "cpu" else torch.float32
        self.processor = AutoProcessor.from_pretrained(dc["model"], revision=dc["revision"], trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            dc["model"], revision=dc["revision"], trust_remote_code=True, dtype=dtype).to(self.device).eval()
        tok = self.processor.tokenizer
        self.video_id = tok.convert_tokens_to_ids("<|video_pad|>")
        self.audio_id = tok.convert_tokens_to_ids("<|audio_pad|>")
        if dc["video_reader"] == "pyav":
            # The processor module imported decode_video by name; swap it there.
            sys.modules[type(self.processor).__module__].decode_video = _decode_video_pyav

    def _generate(self, inputs, sample: bool, hidden: bool):
        kw = dict(max_new_tokens=self.dc["max_new_tokens"], repetition_penalty=self.dc["repetition_penalty"])
        if sample:
            kw.update(do_sample=True, temperature=self.dc["retry_temperature"])
        else:
            kw.update(do_sample=False)
        if hidden:
            kw.update(return_dict_in_generate=True, output_hidden_states=True)
        with self.torch.inference_mode():
            return self.model.generate(**inputs, **kw)

    def describe(self, clip_path: Path, title: str, subtitles: list[dict], fps: float, audio_rate: int,
                 prompt: str | None = None) -> dict:
        torch = self.torch
        t0 = time.time()
        _, audio = describe.read_clip(clip_path, 16000)
        item = {"type": "video", "video": str(clip_path), "fps": float(fps), "max_frames": self.dc["max_frames"]}
        if len(audio) >= 1600:
            item.update(type="video_audio", audio={"array": audio, "sampling_rate": 16000})
        messages = [{"role": "user", "content": [item, {"type": "text",
                                                       "text": prompt or describe.build_prompt(title, subtitles)}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
            enable_thinking=self.dc["enable_thinking"]).to(device=self.device, dtype=self.model.dtype)
        ids = inputs["input_ids"][0]
        n_in = int(ids.shape[0])
        t1 = time.time()
        out = self._generate(inputs, sample=False, hidden=True)
        hidden = out.hidden_states[0][-1][0].float().cpu().numpy()
        new_tokens = out.sequences[0, n_in:]
        del out
        reply = self._reply(new_tokens)
        retries = 0
        while describe.parse_description(reply) is None and retries < self.dc["retries"]:
            retries += 1
            torch.manual_seed(retries)
            new_tokens = self._generate(inputs, sample=True, hidden=False)[0, n_in:]
            reply = self._reply(new_tokens)
        ids_np = ids.cpu().numpy()
        t2 = time.time()
        return {"raw": reply, "description": describe.parse_description(reply),
                "embeddings": describe.pool(hidden, ids_np, self.video_id, self.audio_id),
                "input_tokens": n_in, "video_tokens": int((ids_np == self.video_id).sum()),
                "audio_tokens": int((ids_np == self.audio_id).sum()), "output_tokens": int(new_tokens.shape[0]),
                "retries": retries, "frames": int(inputs["video_grid_thw"][0][0]) * 2,
                "seconds_prepare": round(t1 - t0, 2), "seconds_model": round(t2 - t1, 2)}

    def _reply(self, tokens) -> str:
        text = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        # In thinking mode the answer follows the closing reasoning tag.
        return text.split("</think>")[-1].strip()
