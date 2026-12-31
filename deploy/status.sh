#!/usr/bin/env bash
set -euo pipefail

STATE_DIR="${ZEROBP_STATE_DIR:-$HOME/.local/share/zerobp-brain}"
RUN_DIR="$STATE_DIR/run"

echo "=== ZeroBP LivingBrain 24x7 Status ==="
for svc in brain_daemon mc_server time_chamber mc_client xvfb tutor_npc; do
  pidfile="$RUN_DIR/${svc}.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      printf "  %-14s RUNNING (pid %s)\n" "$svc" "$pid"
    else
      printf "  %-14s DEAD (stale pid %s)\n" "$svc" "$pid"
    fi
  else
    printf "  %-14s STOPPED\n" "$svc"
  fi
done

MONITOR_PORT="$(cat "$RUN_DIR/monitor_port" 2>/dev/null || echo 8088)"
echo "=== Read-Only Monitor (:${MONITOR_PORT}/healthz) ==="
curl -s "http://127.0.0.1:${MONITOR_PORT}/healthz" || echo "unreachable"
echo ""
echo "=== World Speed (world_status.json) ==="
if [ -f "$STATE_DIR/world_status.json" ]; then cat "$STATE_DIR/world_status.json"; else echo "not created yet"; fi
echo ""
echo "=== GPU Memory (nvidia-smi) ==="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
