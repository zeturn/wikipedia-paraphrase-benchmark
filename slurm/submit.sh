#!/usr/bin/env bash
# Parameterized Slurm submission helper. Requires configs/cluster.yaml with real site values.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs outputs

CLUSTER_CFG="${CLUSTER_CFG:-configs/cluster.yaml}"
if [[ ! -f "$CLUSTER_CFG" ]]; then
  echo "Missing $CLUSTER_CFG — copy configs/cluster.example.yaml and fill REQUIRED fields." >&2
  exit 2
fi

# Minimal YAML peek without inventing defaults for REQUIRED keys.
get_yaml() {
  python - "$1" "$2" <<'PY'
import sys, yaml
cfg=yaml.safe_load(open(sys.argv[1],encoding='utf-8'))
cur=cfg
for part in sys.argv[2].split('.'):
    cur=cur[part]
if cur in (None,"","REQUIRED"):
    raise SystemExit(f"REQUIRED config missing: {sys.argv[2]}")
print(cur)
PY
}

PARTITION="$(get_yaml "$CLUSTER_CFG" cluster.partition)"
ACCOUNT="$(get_yaml "$CLUSTER_CFG" cluster.account)"
GRES="$(get_yaml "$CLUSTER_CFG" cluster.gres)"
CONSTRAINT="$(python - "$CLUSTER_CFG" <<'PY'
import yaml,sys
c=yaml.safe_load(open(sys.argv[1],encoding='utf-8'))
print(c.get('cluster',{}).get('constraint') or '')
PY
)"

COMMON=(--partition="$PARTITION" --account="$ACCOUNT" --gres="$GRES")
if [[ -n "$CONSTRAINT" ]]; then COMMON+=(--constraint="$CONSTRAINT"); fi

STAGE="${1:-preflight}"
export RUN_ID="${RUN_ID:-pilot-$(date -u +%Y%m%dT%H%M%SZ)}"
echo "STAGE=$STAGE RUN_ID=$RUN_ID"

case "$STAGE" in
  preflight)
    sbatch "${COMMON[@]}" slurm/preflight.slurm
    ;;
  smoke)
    sbatch "${COMMON[@]}" --export=ALL,RUN_ID,SMOKE_LIMIT slurm/smoke_test.slurm
    ;;
  scale)
    # 8-GPU scaling array
    sbatch "${COMMON[@]}" --array=0-7%8 --export=ALL,RUN_ID,MODEL_LOAD_STAGGER_SECONDS slurm/inference.slurm
    ;;
  full)
    sbatch "${COMMON[@]}" --array=0-71%72 --export=ALL,RUN_ID,MODEL_LOAD_STAGGER_SECONDS,MODEL_CACHE_NODE slurm/inference.slurm
    ;;
  eval)
    sbatch "${COMMON[@]}" --export=ALL,RUN_ID,GPU_HOURS slurm/evaluate.slurm
    ;;
  *)
    echo "Usage: $0 preflight|smoke|scale|full|eval" >&2
    exit 2
    ;;
esac
