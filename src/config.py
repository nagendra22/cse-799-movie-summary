"""Config loading and the data/ directory layout."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTS = (".mkv", ".mp4", ".avi", ".mov", ".webm", ".m4v", ".mpg", ".mpeg")


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(path: Path | None = None, film: str | None = None) -> dict:
    """The config; with `film`, that film's `overrides:` block is laid over the shared settings."""
    path = path or REPO_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if film is not None:
        cfg = _merge(cfg, (cfg.get("films", {}).get(film) or {}).get("overrides") or {})
    return cfg


def film_config(cfg: dict, film: str) -> dict:
    try:
        return cfg["films"][film]
    except KeyError:
        raise SystemExit(f"Film '{film}' has no entry under 'films:' in config.yaml") from None


@dataclass(frozen=True)
class FilmPaths:
    film: str
    data_root: Path
    notes: Path
    variant: str | None = None   # a describe variant: its outputs live under outputs/<film>/variants/<variant>/

    @property
    def raw(self) -> Path:
        return self.data_root / "raw" / self.film

    @property
    def scenes_dir(self) -> Path:
        return self.data_root / "scenes" / self.film

    @property
    def segmented_json(self) -> Path:
        """Step 2 output: scenes as segmented, before length normalisation."""
        return self.scenes_dir / "scenes_segmented.json"

    @property
    def scenes_json(self) -> Path:
        """Step 3 output: the final scenes (short ones merged, windows added). Later steps read this."""
        return self.scenes_dir / "scenes.json"

    @property
    def clips_dir(self) -> Path:
        return self.data_root / "clips" / self.film

    @property
    def clips_manifest(self) -> Path:
        return self.clips_dir / "clips.json"

    @property
    def outputs_dir(self) -> Path:
        base = self.data_root / "outputs" / self.film
        return base / "variants" / self.variant if self.variant else base

    @property
    def manual_scenes(self) -> Path:
        """Hand-written scene list, read when the film's segmentation is `manual`."""
        return self.data_root / "annotations" / self.film / "scenes.csv"

    @property
    def shots_json(self) -> Path:
        return self.scenes_dir / "shots.json"

    @property
    def alignment_report(self) -> Path:
        return self.scenes_dir / "alignment_report.json"

    def _one(self, exts: tuple[str, ...], what: str) -> Path:
        if not self.raw.is_dir():
            raise SystemExit(f"Missing folder {self.raw}: put the {what} for '{self.film}' there.")
        found = sorted(p for p in self.raw.iterdir() if p.suffix.lower() in exts)
        if not found:
            raise SystemExit(f"Missing {what} ({'/'.join(exts)}) in {self.raw}")
        if len(found) > 1:
            raise SystemExit(f"Expected one {what} in {self.raw}, found: {[p.name for p in found]}")
        return found[0]

    @property
    def video(self) -> Path:
        return self._one(VIDEO_EXTS, "video file")

    @property
    def subtitles(self) -> Path:
        return self._one((".srt",), "subtitle file")

    @property
    def script(self) -> Path:
        return self._one((".pdf",), "screenplay PDF")


BASE_VARIANT = "base"   # --variant base = the `describe` block itself (Qwen2.5-Omni-7B)


def resolve_variant(cfg: dict, variant: str | None) -> str | None:
    """The describe variant to use: the one asked for, else describe.default_variant.
    Returns None for the base `describe` block, whose outputs sit directly under outputs/<film>/."""
    if variant is None:
        variant = cfg.get("describe", {}).get("default_variant")
    if variant in (None, BASE_VARIANT):
        return None
    if variant not in cfg.get("describe_variants", {}):
        raise SystemExit(f"unknown describe variant '{variant}'; choose from: "
                         f"{', '.join([BASE_VARIANT, *cfg.get('describe_variants', {})])}")
    return variant


def film_paths(cfg: dict, film: str, variant: str | None = None) -> FilmPaths:
    root = Path(os.environ.get("MOVIESUM_DATA", cfg.get("data_root", "data")))
    if not root.is_absolute():
        root = REPO_ROOT / root
    return FilmPaths(film=film, data_root=root, notes=REPO_ROOT / "notes", variant=variant)
