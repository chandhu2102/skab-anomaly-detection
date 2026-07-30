#!/usr/bin/env bash
# Fetch the SKAB v0.9 corpus (35 CSVs) into data/raw/.
#
# data/ is gitignored, so this script is the reproducible way to restore it.
# Source: https://github.com/waico/SKAB (GPL-3.0), commit-pinned to master.
set -euo pipefail

BASE="https://raw.githubusercontent.com/waico/SKAB/master/data"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/raw"

mkdir -p "$DEST"/{anomaly-free,other,valve1,valve2}

fetch() {  # fetch <relative/path.csv>
  local rel="$1"
  if [[ -s "$DEST/$rel" ]]; then
    echo "  have  $rel"
  else
    echo "  get   $rel"
    curl -fsSL -o "$DEST/$rel" "$BASE/$rel"
  fi
}

echo "Downloading SKAB into $DEST"
fetch "anomaly-free/anomaly-free.csv"
for i in $(seq 1 14); do fetch "other/$i.csv"; done
for i in $(seq 0 15); do fetch "valve1/$i.csv"; done
for i in $(seq 0 3); do fetch "valve2/$i.csv"; done

n=$(find "$DEST" -name '*.csv' | wc -l | tr -d ' ')
echo "Done: $n CSV files (expected 35)."
[[ "$n" == "35" ]] || { echo "ERROR: expected 35 files, found $n" >&2; exit 1; }
