#!/usr/bin/env bash
# Fetch the third-party repos this project reads from.
# Everything lands in external/ and data/, which are git-ignored.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/external" "$ROOT/data/features"

clone() {
  local url="$1" dest="$2"
  if [ -d "$dest/.git" ]; then
    echo "already present: $dest"
  else
    git clone "$url" "$dest"
  fi
}

# Original TRIPOD: 99 screenplays, synopsis annotations, gold labels for 15 test movies.
clone https://github.com/ppapalampidi/TRIPOD.git "$ROOT/external/TRIPOD"

# GraphTP: splits for 122 movies, gold labels for 38 test movies, silver training labels.
clone https://github.com/ppapalampidi/GraphTP.git "$ROOT/external/GraphTP"

cat <<EOF

Manual step: multimodal features (4.94 GB, end-user licence applies)
  1. Open https://datashare.ed.ac.uk/handle/10283/3819 and read the licence.
  2. Download TRIPOD_multimodal_features.zip.
  3. Unpack it into: $ROOT/data/features/
EOF
