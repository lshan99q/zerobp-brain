#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${ZEROBP_STATE_DIR:-$HOME/.local/share/zerobp-brain}"
RUN_DIR="$STATE_DIR/run"
PYTHON_BIN="${ZEROBP_PYTHON:-/home/lshan/.venv-moemem-v100/bin/python}"
RCON_PASSWORD="${ZEROBP_RCON_PASSWORD:-zerobp_rcon_2026}"

stop_pid() {
  local name="$1"
  local pidfile="$RUN_DIR/${name}.pid"
  if [ ! -f "$pidfile" ]; then
    echo "[stop] $name: not running (no pidfile)"
    return
  fi
  local pid
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    echo "[stop] Stopping $name (pid $pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$pid" 2>/dev/null; then break; fi
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[stop] Force killing $name (pid $pid)"
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pidfile"
}

stop_pid tutor_npc
stop_pid mc_client
stop_pid xvfb
stop_pid time_chamber

# Graceful MC server save via RCON /stop before SIGTERM
if [ -f "$RUN_DIR/mc_server.pid" ]; then
  PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" -c "from daemon.time_chamber import RconClient; c=RconClient('127.0.0.1', 25575, '$RCON_PASSWORD', 2.0); print(c.command('stop')); c.close()" 2>/dev/null || true
  sleep 2
fi
stop_pid mc_server

# Stop brain_daemon last so SIGTERM triggers atomic checkpoint.pt save
stop_pid brain_daemon
echo "[stop] All services stopped."
