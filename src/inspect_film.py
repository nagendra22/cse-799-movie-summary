"""Step 1: facts about a film's source files, written to notes/<film>_inspect.md."""
from __future__ import annotations

from . import media, subtitles
from .config import FilmPaths, film_config


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def build_report(film: str, paths: FilmPaths, cfg: dict) -> str:
    fc = film_config(cfg, film)
    info = media.probe(paths.video)
    v = info["video"][0]
    cues = subtitles.load_cues(paths.subtitles)
    cov = subtitles.coverage(cues, info["duration"])
    chosen = fc.get("audio_track", 0)

    out = [f"# {fc.get('title', film)}: source inspection", ""]
    out += ["## Licence", "", f"- Licence: {fc.get('licence', 'NOT RECORDED')}"]
    if fc.get("attribution"):
        out.append(f"- Attribution: {fc['attribution']}")
    out += ["- Any cut or render of this film carries the same licence. Renders stay under `data/renders/`.", ""]

    out += ["## Video file", "",
            f"- File: `{info['file']}` ({info['size_bytes'] / 1e9:.2f} GB, {info['container']})",
            f"- Runtime: {hms(info['duration'])} ({info['duration']:.3f} s)",
            f"- Video: {v['codec']}, {v['width']}x{v['height']} stored, "
            f"pixel aspect {v['sample_aspect_ratio']}, display aspect {v['display_aspect_ratio']}, "
            f"{v['fps']:g} fps",
            "- All timestamps in this project refer to this file.", ""]

    out += ["## Audio tracks", "", "| Track | Codec | Channels | Sample rate | Language | Title | Used |",
            "|---|---|---|---|---|---|---|"]
    for i, a in enumerate(info["audio"]):
        out.append(f"| {i} | {a['codec']} | {a['channels']} | {a['sample_rate']} Hz | "
                   f"{a['language'] or '-'} | {a['title'] or '-'} | {'yes' if i == chosen else ''} |")
    out.append("")

    if info["subtitles"]:
        langs = ", ".join(s["language"] or "?" for s in info["subtitles"])
        out += [f"Embedded subtitle tracks: {len(info['subtitles'])} ({langs}).", ""]

    out += ["## Subtitle file", "",
            f"- File: `{paths.subtitles.name}` (encoding read as {subtitles.detect_encoding(paths.subtitles)})",
            f"- Cues: {cov['count']}",
            f"- First cue starts at {hms(cov['first_start'])}, last cue ends at {hms(cov['last_end'])}",
            f"- Time covered by subtitles: {hms(cov['covered_s'])} "
            f"({cov['covered_fraction'] * 100:.0f}% of the runtime)",
            f"- Stretches of 60 s or more with no subtitles: {len(cov['long_gaps'])}", ""]
    if cov["long_gaps"]:
        out += ["| From | To | Length (s) |", "|---|---|---|"]
        out += [f"| {hms(a)} | {hms(b)} | {b - a:.0f} |" for a, b in cov["long_gaps"]]
        out.append("")

    named = paths.raw / fc["script_file"] if fc.get("script_file") else None
    scripts = [named] if named and named.exists() else sorted(paths.raw.glob("*.pdf"))
    out += ["## Script", "", f"- File: `{scripts[0].relative_to(paths.raw)}`" if scripts else "- No screenplay supplied.", ""]
    return "\n".join(out)


def run(film: str, paths: FilmPaths, cfg: dict, force: bool = False):
    target = paths.notes / f"{film}_inspect.md"
    if target.exists() and not force:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_report(film, paths, cfg), encoding="utf-8")
    return target
