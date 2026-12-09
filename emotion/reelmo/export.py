"""The emotion curves of one film as a JSON file for the summarization component.

One file per film and method. Values are written as the method produced them; `scale` says
what they mean, `model` names the language model and `trained` says whether the method was
trained on viewers' ratings. Times are seconds from the start of the film.
"""
from __future__ import annotations

import json

import numpy as np

FORMAT_VERSION = 1


def curves_document(film, film_seconds, method, model, scale, emotions, starts, window_seconds, values, trained):
    """The export as a dictionary. values: (n_windows, n_emotions), one row per window."""
    values, starts = np.asarray(values, np.float64), np.asarray(starts)
    if values.shape != (len(starts), len(emotions)):
        raise ValueError(f"values have shape {values.shape}, expected ({len(starts)}, {len(emotions)})")
    if not np.isfinite(values).all():
        raise ValueError("values contain NaN or infinite numbers")
    if len(starts) > 1 and (np.diff(starts) != window_seconds).any():
        raise ValueError("windows are not back to back")
    if starts[-1] + window_seconds > film_seconds + 1e-6:
        raise ValueError("the last window ends after the end of the film")
    return {"format_version": FORMAT_VERSION, "film": film, "film_seconds": float(film_seconds), "method": method,
            "model": model, "trained": bool(trained), "scale": scale, "window_seconds": int(window_seconds), "emotions": list(emotions),
            "windows": [{"start": int(s), "end": int(s + window_seconds), "values": [round(float(v), 4) for v in row]}
                        for s, row in zip(starts, values)]}


def write_curves(path, document):
    """One window per line, so the file can be read by eye and compared between versions."""
    head = {k: v for k, v in document.items() if k != "windows"}
    text = json.dumps(head, indent=1, ensure_ascii=False)[:-2] + ',\n "windows": [\n'
    text += ",\n".join("  " + json.dumps(w) for w in document["windows"]) + "\n ]\n}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
