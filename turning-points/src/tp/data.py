"""Read TRIPOD movies, splits and gold labels.

Scene numbering follows the feature pickles: scene i is position i in each list.
The gold labels use the same numbering.
"""

import csv
import importlib
import json
import os
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRAPHTP_DATASET = ROOT / "external" / "GraphTP" / "dataset"
# Scenes for films outside TRIPOD, written by tp.screenplay.
SCENES_DIR = ROOT / "data" / "scenes"

# The pickles come from a third party, and loading a pickle can run code.
# Only these NumPy constructors are allowed; anything else aborts the load.
_ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED_GLOBALS:
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def _load_pickle(path):
    try:
        with open(path, "rb") as f:
            return _RestrictedUnpickler(f).load()
    except UnicodeDecodeError:
        with open(path, "rb") as f:
            return _RestrictedUnpickler(f, encoding="latin1").load()


def features_dir():
    """Folder holding one .pkl per movie. Override with TP_FEATURES_DIR."""
    env = os.environ.get("TP_FEATURES_DIR")
    if env:
        return Path(env)
    matches = sorted((ROOT / "data" / "features").rglob("TRIPOD_multimodal_features"))
    matches = [m for m in matches if m.is_dir()]
    if not matches:
        raise FileNotFoundError(
            "No TRIPOD_multimodal_features folder under data/features/. "
            "See scripts/download_data.sh."
        )
    return matches[0]


def load_splits():
    """Return {'train': [movie, ...], 'test': [movie, ...]}."""
    splits = {"train": [], "test": []}
    with open(GRAPHTP_DATASET / "splits.csv", newline="") as f:
        for row in csv.DictReader(f):
            splits[row["Set"]].append(row["Movie"])
    return splits


def load_gold():
    """Return {movie: [scenes_tp1, ..., scenes_tp5]}, each a list of scene numbers."""
    return _load_pickle(GRAPHTP_DATASET / "gold_labels_test.pkl")


def load_movie(name):
    """Return the full record for one movie (text and feature arrays)."""
    return _load_pickle(features_dir() / f"{name}.pkl")


def load_scenes(name):
    """Return the movie's scenes as text: element i is the text of scene i.

    TRIPOD movies come from the feature pickles; any other film from
    data/scenes/<name>.json.
    """
    own = SCENES_DIR / f"{name}.json"
    if own.exists():
        return [scene["text"] for scene in json.loads(own.read_text())["scenes"]]
    return [" ".join(sentences) for sentences in load_movie(name)["scenes"]]


def load_scene_info(name):
    """For a film from data/scenes/: each scene's script number and heading, else None."""
    own = SCENES_DIR / f"{name}.json"
    if not own.exists():
        return None
    return [{"script_scene": scene["script_scene"], "heading": scene["heading"]}
            for scene in json.loads(own.read_text())["scenes"]]
