#!/usr/bin/env bash
# Start the web app (vite dev server) in the background.
# Prepares whatever is missing first: Python env, weights, published model data, node_modules.
# Usage: ./start.sh [--publish] [--port N]
#   --publish  re-run scripts/publish_web.py even if web/static/data exists
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT/.run"
PID_FILE="$RUN_DIR/web.pid"
LOG_FILE="$RUN_DIR/web.log"
PORT=5173
PUBLISH=0

while [[ $# -gt 0 ]]; do
	case "$1" in
		--publish) PUBLISH=1 ;;
		--port) PORT="$2"; shift ;;
		*) echo "unknown option: $1" >&2; exit 1 ;;
	esac
	shift
done

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
	echo "already running (pid $(cat "$PID_FILE")), see $LOG_FILE"
	exit 0
fi

export PATH="$HOME/.local/bin:$PATH"
if [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
	# shellcheck disable=SC1091
	source "${NVM_DIR:-$HOME/.nvm}/nvm.sh"
	nvm use 22 >/dev/null
fi

cd "$ROOT"
uv sync --quiet
if [[ -z "$(ls -A weights/tabpfn_v1 2>/dev/null)" ]]; then
	echo "downloading weights..."
	uv run python scripts/download_weights.py tabpfn_v1
fi
if [[ $PUBLISH -eq 1 || ! -f web/static/data/index.json ]]; then
	echo "publishing model data to web/static/data..."
	uv run python scripts/publish_web.py
fi

cd "$ROOT/web"
[[ -d node_modules ]] || npm install

mkdir -p "$RUN_DIR"
# setsid: own process group, so stop.sh can kill vite and its children together.
setsid npm run dev -- --port "$PORT" --strictPort >"$LOG_FILE" 2>&1 < /dev/null &
echo $! >"$PID_FILE"

for _ in $(seq 1 30); do
	if grep -q "Local:" "$LOG_FILE" 2>/dev/null; then
		echo "running at http://localhost:$PORT (pid $(cat "$PID_FILE"), log $LOG_FILE)"
		exit 0
	fi
	if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
		echo "dev server exited, see $LOG_FILE:" >&2
		tail -n 20 "$LOG_FILE" >&2
		rm -f "$PID_FILE"
		exit 1
	fi
	sleep 0.5
done
echo "started (pid $(cat "$PID_FILE")) but not ready yet, see $LOG_FILE"
