"""Config loading and the data/ directory layout.

    data/inputs/<film>/                the film, its subtitles and its screenplay (downloaded)
    data/work/<film>/scenes/           scene boundaries and shot changes
    data/work/<film>/clips/            analysis clips, one per window
    data/work/<film>/analysis/         descriptions, synopsis, scene scores and summary plans
    data/work/<film>/emotion/          predicted viewer-emotion curves (from the emotion component)
    data/work/<film>/turning_points/   predicted turning points (from the turning-points component)
    data/work/<film>/hybrid/           hybrid reconstructions of single scenes, piece by piece
    data/work/<film>/regen_test/       regeneration tests
    data/outputs/<film>/<name>/        results: the preview cut and, under <name>_hybrid/, the hybrid summary
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTS = (".mkv", ".mp4", ".avi", ".mov", ".webm", ".m4v", ".mpg", ".mpeg")


def load_config(path: Path | None = None) -> dict:
    path = path or REPO_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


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
    variant: str | None = None   # a describe variant: its files live under analysis/variants/<variant>/

    @property
    def inputs(self) -> Path:
        return self.data_root / "inputs" / self.film

    @property
    def work(self) -> Path:
        return self.data_root / "work" / self.film

    @property
    def scenes_dir(self) -> Path:
        return self.work / "scenes"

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
        return self.work / "clips"

    @property
    def clips_manifest(self) -> Path:
        return self.clips_dir / "clips.json"

    @property
    def analysis_root(self) -> Path:
        """Descriptions, synopsis, scores and plans of the film, for the base describe model."""
        return self.work / "analysis"

    @property
    def outputs_dir(self) -> Path:
        """The analysis folder of the describe variant in use."""
        base = self.analysis_root
        return base / "variants" / self.variant if self.variant else base

    @property
    def emotion_dir(self) -> Path:
        return self.work / "emotion"

    @property
    def turning_points_dir(self) -> Path:
        return self.work / "turning_points"

    @property
    def hybrid_dir(self) -> Path:
        return self.work / "hybrid"

    @property
    def regen_dir(self) -> Path:
        return self.work / "regen_test"

    @property
    def results_dir(self) -> Path:
        """Finished results of the film: data/outputs/<film>/."""
        return self.data_root / "outputs" / self.film

    @property
    def shots_json(self) -> Path:
        return self.scenes_dir / "shots.json"

    @property
    def alignment_report(self) -> Path:
        return self.scenes_dir / "alignment_report.json"

    def _one(self, exts: tuple[str, ...], what: str) -> Path:
        if not self.inputs.is_dir():
            raise SystemExit(f"Missing folder {self.inputs}: put the {what} for '{self.film}' there.")
        found = sorted(p for p in self.inputs.iterdir() if p.suffix.lower() in exts)
        if not found:
            raise SystemExit(f"Missing {what} ({'/'.join(exts)}) in {self.inputs}")
        if len(found) > 1:
            raise SystemExit(f"Expected one {what} in {self.inputs}, found: {[p.name for p in found]}")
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
    root = Path(os.environ.get("MOVIESUM_DATA", cfg.get("data_root", "../data")))
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    return FilmPaths(film=film, data_root=root, notes=REPO_ROOT / "notes", variant=variant)
