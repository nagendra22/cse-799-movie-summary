"""Text-model calls (local Ollama server). Only text is ever sent: descriptions and subtitles."""
from __future__ import annotations

import json
import re
import time
import urllib.request


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")


def chat_json(tc: dict, model: str, system: str, user: str, schema: dict, retries: int = 2,
              think: bool | str | None = None) -> tuple[dict, dict]:
    """Ask `model` for a JSON object matching `schema`. Returns (object, usage).

    `think` switches the model's hidden reasoning (False = off); None leaves the model's default.
    """
    body = {"model": model, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": tc["temperature"], "num_ctx": tc["num_ctx"], "num_predict": tc["max_output_tokens"]}}
    if think is not None:
        body["think"] = think
    last = None
    for attempt in range(retries + 1):
        t = time.time()
        try:
            req = urllib.request.Request(tc["host"].rstrip("/") + "/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=tc["timeout_s"]) as resp:
                r = json.load(resp)
            obj = json.loads(r["message"]["content"])
            usage = {"seconds": round(time.time() - t, 2), "input_tokens": r.get("prompt_eval_count", 0),
                     "output_tokens": r.get("eval_count", 0), "attempts": attempt + 1}
            return obj, usage
        except Exception as e:  # server error on model load, truncated or invalid JSON: try again
            last = e
            time.sleep(3)
    raise RuntimeError(f"{model}: no valid JSON reply after {retries + 1} attempts: {last}")


def unload(tc: dict, model: str) -> None:
    """Free the model's memory on the server."""
    try:
        req = urllib.request.Request(tc["host"].rstrip("/") + "/api/generate",
                                     json.dumps({"model": model, "keep_alive": 0}).encode(),
                                     {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass
