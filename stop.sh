#!/usr/bin/env bash
# Stop the web app started by start.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/.run/web.pid"

if [[ ! -f "$PID_FILE" ]]; then
	echo "not running"
	exit 0
fi

PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
	# start.sh runs the server under setsid, so its pid is the process group id.
	kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID"
	for _ in $(seq 1 20); do
		kill -0 "$PID" 2>/dev/null || break
		sleep 0.25
	done
	if kill -0 "$PID" 2>/dev/null; then
		kill -KILL -- "-$PID" 2>/dev/null || kill -KILL "$PID"
	fi
	echo "stopped (pid $PID)"
else
	echo "not running (stale pid file)"
fi
rm -f "$PID_FILE"
