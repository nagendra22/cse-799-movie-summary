#!/usr/bin/env python3
"""Check the downloaded files under data/ against data/SHA256SUMS.txt.

    python3 scripts/check_data.py                 # inputs and models (what a run needs)
    python3 scripts/check_data.py valkaama-2010   # only that film's inputs, and the models
    python3 scripts/check_data.py --outputs       # also the reference outputs

A file that is missing or differs from the published one is reported, and the command exits
with an error. Reference outputs that were not downloaded are reported but are not an error
unless --outputs is given. Needs only Python's standard library.
"""
import argparse
import hashlib
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def listed() -> list[tuple[str, str]]:
    """[(relative path, checksum)] from SHA256SUMS.txt."""
    sums = DATA / "SHA256SUMS.txt"
    if not sums.exists():
        sys.exit(f"{sums} is missing: it comes with the repository.")
    rows = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            checksum, name = line.split(None, 1)
            rows.append((name.strip().removeprefix("./"), checksum))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("film", nargs="?", help="check only this film's inputs (and the models)")
    ap.add_argument("--outputs", action="store_true", help="also check the reference outputs")
    args = ap.parse_args()

    bad, skipped = 0, 0
    for name, checksum in listed():
        kind = name.split("/")[0]
        if kind == "outputs" and not args.outputs:
            skipped += 1
            continue
        if kind == "inputs" and args.film and name.split("/")[1] != args.film:
            continue
        path = DATA / name
        if not path.exists():
            print(f"MISSING    {name}")
            bad += 1
        elif sha256(path) != checksum:
            print(f"DIFFERENT  {name}   (not the published file)")
            bad += 1
        else:
            print(f"ok         {name}")
    if skipped:
        print(f"({skipped} reference output files not checked; add --outputs to check them)")
    if bad:
        sys.exit(f"{bad} file(s) missing or different. Download them into {DATA} (see README.md).")
    print("All checked files are present and match.")


if __name__ == "__main__":
    main()
