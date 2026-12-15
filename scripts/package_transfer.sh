#!/usr/bin/env bash
# Package / sync project for offline cluster transfer (rsync preferred).
# Does NOT upload to GitHub LFS unless explicitly requested later.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-}"
MODE="${2:-rsync}"  # rsync|tar

if [[ -z "${DEST}" ]]; then
  echo "Usage: $0 <cluster_or_local_dest> [rsync|tar]"
  echo "Example: $0 user@login:/scratch/wiki-paraphrase-benchmark rsync"
  exit 2
fi

# Includes data/shards + data/sample/parts (tracked). Excludes local outputs/logs/venvs.
# If articles.jsonl is missing after clone, run: python scripts/assemble_sample.py
EXCLUDES=(
  "--exclude=.git/"
  "--exclude=.venv/"
  "--exclude=__pycache__/"
  "--exclude=outputs/"
  "--exclude=logs/"
  "--exclude=*.tmp"
  "--exclude=transfer/"
)

echo "ROOT=$ROOT"
echo "DEST=$DEST"
echo "MODE=$MODE"

if [[ "$MODE" == "rsync" ]]; then
  rsync -aH --info=stats2 "${EXCLUDES[@]}" "$ROOT/" "$DEST/"
  echo "rsync complete. On cluster, run: python scripts/verify_artifacts.py"
elif [[ "$MODE" == "tar" ]]; then
  OUT="$ROOT/transfer/wikipedia-paraphrase-benchmark-offline.tar"
  mkdir -p "$ROOT/transfer"
  tar --exclude=.git --exclude=.venv --exclude=__pycache__ --exclude=outputs --exclude=logs \
    -cvf "$OUT" -C "$(dirname "$ROOT")" "$(basename "$ROOT")"
  echo "wrote $OUT"
  echo "Copy with scp, then extract on cluster. Verify with scripts/verify_artifacts.py"
else
  echo "Unknown mode: $MODE"
  exit 2
fi
