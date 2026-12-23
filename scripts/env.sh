# Sourced by every stage script. Override PYTHON / QF_RESULTS / CUDA_VISIBLE_DEVICES as needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python} -u -W ignore"
OUTDIR="${QF_RESULTS:-$ROOT/results}"; mkdir -p "$OUTDIR"/{core,studies,sol,tables}; export QF_RESULTS="$OUTDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export BB_TIMEOUT="${BB_TIMEOUT:-20}"          # seconds per call of the BL2 optimiser (it can hang near H=1/2)
WORKERS="${WORKERS:-16}"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
run() { local log="$1"; shift; stamp "$* > $(basename "$log")"; $PY "$@" > "$log" 2>&1; }
