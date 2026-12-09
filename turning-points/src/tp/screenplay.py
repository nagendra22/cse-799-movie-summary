"""Turn a screenplay PDF or text file into scenes the zero-shot command can read.

Run from the repo root:
    PYTHONPATH=src python3 -m tp.screenplay data/screenplays/<film>/<file>.pdf --name <film>

Writes data/scenes/<film>.json. The scene text is normalised to look like the
TRIPOD feature files the models were evaluated on: lowercase, no punctuation,
no scene headings, no speaker labels. Needs `pdftotext` (poppler-utils) for PDFs.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from tp.data import ROOT, SCENES_DIR

# "12) INT. HOUSE - DAY" or "12) * VARIOUS SCENES": scripts that number their scenes.
NUMBERED = re.compile(r"^\s*(\d+)\)\s+(\S.*)$")
# "INT. HOUSE - DAY", optionally with a leading scene number.
# Also "INT/EXT. LAUNCH PAD" and "EXT/INT. TOWER", with or without a dot before the slash.
SLUGLINE = re.compile(r"^\s*(?:\d+[A-Z]?\.?\s+)?((?:(?:INT|EXT)\.?/(?:INT|EXT)|INT|EXT|I/E)[. ].*)$")


def read_text(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        result = subprocess.run(["pdftotext", "-layout", str(path), "-"],
                                check=True, capture_output=True, text=True)
        return result.stdout
    return path.read_text()


def split_scenes(text):
    """Return [(heading, [lines])]. Text before the first heading is dropped."""
    lines = text.splitlines()
    numbered = sum(1 for line in lines if NUMBERED.match(line))
    pattern, group = (NUMBERED, 2) if numbered >= 5 else (SLUGLINE, 1)
    scenes = []
    for line in lines:
        match = pattern.match(line)
        if match:
            scenes.append((match.group(group).strip(), []))
        elif scenes:
            scenes[-1][1].append(line)
    return scenes


def normalise(lines):
    kept = []
    for line in lines:
        line = line.strip()
        if not line or line.isdigit():  # blank lines and page numbers
            continue
        if line == line.upper() and len(line.split()) <= 3 and not line.endswith("."):
            continue  # speaker labels and transitions such as "CUT TO:"
        kept.append(line)
    text = re.sub(r"[^\w\s]|_", " ", " ".join(kept).lower())
    return re.sub(r"\s+", " ", text).strip()


def build(path, name):
    scenes = []
    for number, (heading, lines) in enumerate(split_scenes(read_text(path)), start=1):
        text = normalise(lines)
        if text:  # an empty scene (for example a credits heading) gives the model nothing
            scenes.append({"script_scene": number, "heading": heading, "text": text})
    if not scenes:
        raise SystemExit(f"no scene headings found in {path}")
    out = SCENES_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"film": name, "source": Path(path).name, "scenes": scenes},
                              indent=1, ensure_ascii=False) + "\n")
    return out, scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", help="screenplay PDF or text file")
    parser.add_argument("--name", required=True, help="film name to use with --movie")
    args = parser.parse_args()
    out, scenes = build(args.path, args.name)
    words = [len(s["text"].split()) for s in scenes]
    print(f"{len(scenes)} scenes, {sum(words)} words "
          f"(shortest {min(words)}, longest {max(words)})")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
