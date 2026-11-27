#!/usr/bin/env bash
# Refresh the data, rebuild the features and run every experiment protocol.
#   ./research/run_all.sh [--jobs N] [--run-id ID] [--quick] [any other polylab.experiments flag]
#
# Idempotent: the data refresh is incremental, the feature tables are rebuilt from the cache,
# and the experiment run id defaults to full-<UTC date>-n<markets>, so re-running it on the
# same data resumes (and finishes) the same run, while new markets start a new run.
# Reads the recorder's data/ and its HTTP API (read-only); writes only research/cache and
# research/results. Environment: JOBS (default 14), RUN_ID (overrides the default id).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing $PY - create the venv first (see research/README.md)" >&2
  exit 1
fi
cd "$HERE"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

JOBS="${JOBS:-14}"
EXTRA=()
RUN_ID="${RUN_ID:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --jobs=*) JOBS="${1#*=}"; shift ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --run-id=*) RUN_ID="${1#*=}"; shift ;;
    -h|--help) sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

echo "== 1/3 refreshing the data cache (incremental)"
"$PY" -m polylab.data --refresh

echo "== 2/3 rebuilding the feature tables (all offsets + price paths)"
"$PY" -m polylab.features --all

if [[ -z "$RUN_ID" ]]; then
  N="$("$PY" -c 'import pandas as pd; print(len(pd.read_parquet("cache/dataset_off0.parquet")))')"
  if [[ " ${EXTRA[*]-} " == *" --quick "* ]]; then
    RUN_ID="quick"
  else
    RUN_ID="full-$(date -u +%Y%m%d)-n${N}"
  fi
fi

echo "== 3/3 experiments: --protocol all --run-id $RUN_ID --jobs $JOBS ${EXTRA[*]-}"
mkdir -p "$HERE/results/$RUN_ID"
"$PY" -m polylab.experiments --protocol all --run-id "$RUN_ID" --jobs "$JOBS" ${EXTRA[@]+"${EXTRA[@]}"}

echo "done: results in $HERE/results/$RUN_ID (results/latest -> $(readlink "$HERE/results/latest" || echo '?'))"
echo "dashboard: ./research/dashboard.sh --port 8501"
