#!/usr/bin/env python
"""Print the paths and settings of a film as shell assignments, for run_film.sh.

    eval "$(.venv/bin/python scripts/film_info.py valkaama-2010)"
"""
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import film_config, film_paths, load_config, resolve_variant  # noqa: E402


def main() -> None:
    film = sys.argv[1]
    cfg = load_config()
    film_config(cfg, film)   # stops with a clear message if the film has no entry in config.yaml
    variant = resolve_variant(cfg, None)
    paths = film_paths(cfg, film, variant)
    backend = (cfg["describe_variants"][variant] if variant else cfg["describe"]).get("backend")
    seconds = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              str(paths.video)], capture_output=True, text=True, check=True).stdout.strip()
    tp_model = cfg["turning_points"]["model"]
    values = {
        "FILM_VIDEO": paths.video, "FILM_SUBTITLES": paths.subtitles, "FILM_SCRIPT": paths.script,
        "FILM_SECONDS": seconds, "FILM_WORK": paths.work, "FILM_RESULTS": paths.results_dir,
        "EMOTION_DIR": paths.emotion_dir, "PLAN_DIR": paths.outputs_dir / "summary",
        "TP_MODEL": tp_model, "TP_FILE": paths.turning_points_dir / f"{tp_model.replace(':', '_')}.json",
        "DESCRIBE_ENV": ".venv-wemm" if backend == "wemm" else ".venv-qwen",
        "DATA_ROOT": paths.data_root,
    }
    for key, value in values.items():
        print(f"{key}={shlex.quote(str(value))}")


if __name__ == "__main__":
    main()
