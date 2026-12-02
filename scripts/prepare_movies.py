#!/usr/bin/env python
"""Verify and extract every REELMO tar that is not extracted yet.

Usage:
    python -I scripts/prepare_movies.py --raw-dir data/raw --extracted-root data/extracted

For each <raw-dir>/<movie>.tar without an <extracted-root>/<movie>/ folder:
  1. the MD5 must match the list in <raw-dir>/README.txt;
  2. members must be regular files or folders under REELMO/, no absolute or `..` paths;
  3. it is extracted into its own new folder <extracted-root>/<movie>/.
A tar that fails a check is skipped and reported (for example a download still in progress).
Nothing in <raw-dir> is modified.
"""
import argparse
import hashlib
import re
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

MD5_LINE = re.compile(r"^([0-9a-f]{32})\s+(\S+\.tar)\s*$")


def read_md5_list(readme):
    out = {}
    for line in readme.read_text(encoding="utf-8", errors="replace").splitlines():
        m = MD5_LINE.match(line.strip())
        if m:
            out[m.group(2)] = m.group(1)
    return out


def md5_of(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_members(tf):
    """Return the member list, or raise ValueError naming the first unsafe member."""
    members = tf.getmembers()
    for m in members:
        p = PurePosixPath(m.name)
        if not (m.isfile() or m.isdir()):
            raise ValueError(f"member is not a regular file or folder: {m.name}")
        if p.is_absolute() or ".." in p.parts or p.parts[:1] != ("REELMO",):
            raise ValueError(f"unexpected member path: {m.name}")
    return members


def prepare(tar_path, extracted_root, md5s):
    """Extract one tar. Returns a status string; raises ValueError if a check fails."""
    movie = tar_path.name[:-len(".tar")]
    dest = extracted_root / movie
    if dest.exists():
        return "already extracted"
    if tar_path.name not in md5s:
        raise ValueError("not in the README.txt MD5 list")
    if md5_of(tar_path) != md5s[tar_path.name]:
        raise ValueError("MD5 does not match README.txt (incomplete download?)")
    tmp = extracted_root / f".{movie}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        with tarfile.open(tar_path) as tf:
            members = check_members(tf)
            tf.extractall(tmp, members=members, filter="data")
        if not (tmp / "REELMO" / movie).is_dir():
            raise ValueError(f"archive has no REELMO/{movie}/ folder")
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return f"extracted {sum(m.isfile() for m in members)} files"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--extracted-root", required=True, type=Path)
    args = ap.parse_args()

    md5s = read_md5_list(args.raw_dir / "README.txt")
    if not md5s:
        sys.exit(f"no MD5 list found in {args.raw_dir / 'README.txt'}")
    args.extracted_root.mkdir(parents=True, exist_ok=True)
    failed = 0
    for tar_path in sorted(args.raw_dir.glob("*.tar")):
        try:
            status = prepare(tar_path, args.extracted_root, md5s)
        except (ValueError, tarfile.TarError, OSError) as e:
            status, failed = f"SKIPPED: {e}", failed + 1
        print(f"{tar_path.name:48s} {status}", flush=True)
    n = sum(1 for d in args.extracted_root.iterdir() if d.is_dir() and not d.name.startswith("."))
    print(f"\n{n} movies extracted in {args.extracted_root}; {failed} tar(s) skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
