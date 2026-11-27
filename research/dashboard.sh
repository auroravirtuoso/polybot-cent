#!/usr/bin/env bash
# Launch the polylab Streamlit dashboard.
#   ./research/dashboard.sh --port 8501 [--bind 0.0.0.0] [--results research/results/latest]
# Works from any cwd. Headless, no browser auto-open, no usage statistics.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
PORT=8501
BIND=127.0.0.1
RESULTS=""

usage() { sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --port=*) PORT="${1#*=}"; shift ;;
    --bind|--address|--host) BIND="$2"; shift 2 ;;
    --bind=*|--address=*|--host=*) BIND="${1#*=}"; shift ;;
    --results) RESULTS="$2"; shift 2 ;;
    --results=*) RESULTS="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -x "$PY" ]]; then
  echo "missing $PY (create the venv in research/.venv first)" >&2
  exit 1
fi

ARGS=()
if [[ -n "$RESULTS" ]]; then
  # resolve relative to the caller's cwd, before we cd
  # (relative paths: caller's cwd first, then the repo root, then research/)
  case "$RESULTS" in
    /*) ;;
    *)
      for base in "$(pwd)" "$(dirname "$HERE")" "$HERE"; do
        if [[ -e "$base/$RESULTS" ]]; then RESULTS="$base/$RESULTS"; break; fi
      done
      case "$RESULTS" in /*) ;; *) RESULTS="$(pwd)/$RESULTS" ;; esac
      ;;
  esac
  if [[ ! -d "$RESULTS" ]]; then
    echo "warning: results dir $RESULTS does not exist (yet); the sidebar lists what exists" >&2
  fi
  ARGS=(-- --results "$RESULTS")
fi

export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export STREAMLIT_SERVER_HEADLESS=true
export STREAMLIT_GLOBAL_DEVELOPMENT_MODE=false
cd "$HERE"
exec "$PY" -m streamlit run "$HERE/polylab/dashboard/app.py" \
  --server.port "$PORT" \
  --server.address "$BIND" \
  --server.headless true \
  --browser.gatherUsageStats false \
  --server.runOnSave false \
  --server.fileWatcherType none \
  --client.toolbarMode viewer \
  "${ARGS[@]}"
