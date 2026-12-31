#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${ZEROBP_STATE_DIR:-$HOME/.local/share/zerobp-brain}"
RUN_DIR="$STATE_DIR/run"
LOG_DIR="$STATE_DIR/logs"
mkdir -p "$RUN_DIR" "$LOG_DIR"

PYTHON_BIN="${ZEROBP_PYTHON:-/home/lshan/.venv-moemem-v100/bin/python}"
JDK21_HOME="${ZEROBP_JAVA_HOME:-$HOME/.local/jdks/jdk-21}"
JAVA_BIN="$JDK21_HOME/bin/java"
BRAIN_USERNAME="${ZEROBP_USERNAME:-LivingBrain}"
TUTOR_USERNAME="${ZEROBP_TUTOR_USERNAME:-Tutor}"
ENABLE_TUTOR="${ZEROBP_ENABLE_TUTOR:-1}"
SPRINT_TPS="${ZEROBP_SPRINT_TPS:-100}"
RETINA_MODE="${ZEROBP_RETINA_MODE:-v1_prewired}"
EXTRA_BRAIN_ARGS="${ZEROBP_BRAIN_ARGS:-}"
RCON_PASSWORD="${ZEROBP_RCON_PASSWORD:-zerobp_rcon_2026}"
XVFB_DISPLAY="${ZEROBP_DISPLAY:-:95}"
MONITOR_PORT="${ZEROBP_MONITOR_PORT:-8088}"

is_alive() {
  local pidfile="$1"
  if [ -f "$pidfile" ]; then
    local pid
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

# 1) Start LivingBrain Daemon on cuda:0 (+ read-only web monitor, default :8088, fallback :18088 if :8088 is occupied)
if is_alive "$RUN_DIR/brain_daemon.pid"; then
  echo "[start] brain_daemon already running (pid $(cat "$RUN_DIR/brain_daemon.pid"))"
else
  if "$PYTHON_BIN" -c "import socket, sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('0.0.0.0', int(sys.argv[1]))); s.close()" "$MONITOR_PORT" 2>/dev/null; then
    ACTIVE_MONITOR_PORT="$MONITOR_PORT"
  else
    echo "[start] Port $MONITOR_PORT is already occupied by another service; falling back to 18088."
    ACTIVE_MONITOR_PORT="18088"
  fi
  echo "$ACTIVE_MONITOR_PORT" > "$RUN_DIR/monitor_port"
  echo "[start] Starting LivingBrainDaemon on CUDA_VISIBLE_DEVICES=0 (tcp:19100, http:$ACTIVE_MONITOR_PORT)..."
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_ROOT" nohup "$PYTHON_BIN" -u -m daemon.brain_daemon \
    --device cuda:0 \
    --dtype float32 \
    --retina-mode "$RETINA_MODE" \
    --host 127.0.0.1 \
    --port 19100 \
    --monitor-host 0.0.0.0 \
    --monitor-port "$ACTIVE_MONITOR_PORT" \
    --checkpoint-dir "$STATE_DIR" \
    --world-status-file "$STATE_DIR/world_status.json" \
    $EXTRA_BRAIN_ARGS \
    > "$LOG_DIR/brain_daemon.log" 2>&1 < /dev/null &
  echo $! > "$RUN_DIR/brain_daemon.pid"
fi

# 2) Start Fabric 1.21.1 + Lithium Server
SRV_DIR="$REPO_ROOT/deploy/mc-server"
if is_alive "$RUN_DIR/mc_server.pid"; then
  echo "[start] mc_server already running (pid $(cat "$RUN_DIR/mc_server.pid"))"
else
  echo "[start] Starting Fabric 1.21.1 + Lithium server (:25565, rcon:25575)..."
  pushd "$SRV_DIR" >/dev/null
  nohup "$JAVA_BIN" -Xms1G -Xmx3G -XX:+UseG1GC -jar fabric-server-launch.jar nogui \
    > "$LOG_DIR/mc_server.log" 2>&1 < /dev/null &
  echo $! > "$RUN_DIR/mc_server.pid"
  popd >/dev/null
fi

# Wait for MC server RCON port to become reachable (up to 60s)
echo "[start] Waiting for MC server RCON (:25575)..."
for i in $(seq 1 60); do
  if "$PYTHON_BIN" -c "import socket; s=socket.create_connection(('127.0.0.1', 25575), 0.5); s.close()" 2>/dev/null; then
    echo "[start] MC server is ready (${i}s)."
    break
  fi
  sleep 1
done

# 3) Start Hyperbolic Time Chamber controller
if is_alive "$RUN_DIR/time_chamber.pid"; then
  echo "[start] time_chamber already running (pid $(cat "$RUN_DIR/time_chamber.pid"))"
else
  echo "[start] Starting Hyperbolic Time Chamber controller (sprint=${SPRINT_TPS} TPS)..."
  PYTHONPATH="$REPO_ROOT" nohup "$PYTHON_BIN" -u -m daemon.time_chamber \
    --rcon-host 127.0.0.1 \
    --rcon-port 25575 \
    --rcon-password "$RCON_PASSWORD" \
    --brain-username "$BRAIN_USERNAME" \
    --npc-usernames "$TUTOR_USERNAME" \
    --sprint-tps "$SPRINT_TPS" \
    --monitor-url "http://127.0.0.1:$(cat "$RUN_DIR/monitor_port" 2>/dev/null || echo "$MONITOR_PORT")/api/snapshot" \
    --server-log "$SRV_DIR/logs/latest.log" \
    --world-status-file "$STATE_DIR/world_status.json" \
    > "$LOG_DIR/time_chamber.log" 2>&1 < /dev/null &
  echo $! > "$RUN_DIR/time_chamber.pid"
fi

# 4) Start Headless Fabric 1.21.1 + LivingBodyMod Client
# Prefer cuda:1 NVIDIA VirtualGL/EGL if 2+ NVIDIA GPUs and vglrun exist; else fall back to Xvfb + Mesa llvmpipe.
CLI_DIR="$REPO_ROOT/deploy/mc-client"
if is_alive "$RUN_DIR/mc_client.pid"; then
  echo "[start] mc_client already running (pid $(cat "$RUN_DIR/mc_client.pid"))"
else
  GPU_COUNT="$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)"
  USE_CUDA1_VGL=0
  if [ "$GPU_COUNT" -ge 2 ] && command -v vglrun >/dev/null 2>&1; then
    USE_CUDA1_VGL=1
  fi

  if ! is_alive "$RUN_DIR/xvfb.pid"; then
    rm -f "/tmp/.X${XVFB_DISPLAY#:}-lock"
    nohup Xvfb "$XVFB_DISPLAY" -screen 0 1280x720x24 +extension GLX +render -noreset \
      > "$LOG_DIR/xvfb.log" 2>&1 < /dev/null &
    echo $! > "$RUN_DIR/xvfb.pid"
    sleep 1
  fi

  MC_CP="$("$PYTHON_BIN" -c "import json; m=json.load(open('$CLI_DIR/launch_meta.json')); print(':'.join(m['classpath']))")"
  MC_MAIN="$("$PYTHON_BIN" -c "import json; m=json.load(open('$CLI_DIR/launch_meta.json')); print(m['main_class'])")"
  MC_ASSET_IDX="$("$PYTHON_BIN" -c "import json; m=json.load(open('$CLI_DIR/launch_meta.json')); print(m['asset_index'])")"
  MC_NATIVES="$CLI_DIR/natives"

  if [ "$USE_CUDA1_VGL" -eq 1 ]; then
    echo "[start] Starting LivingBodyMod MC 1.21.1 client on cuda:1 via VirtualGL..."
    pushd "$CLI_DIR" >/dev/null
    CUDA_VISIBLE_DEVICES=1 DISPLAY="$XVFB_DISPLAY" nohup vglrun -d egl \
      "$JAVA_BIN" -Xms1G -Xmx2G -XX:+UseG1GC -Djava.library.path="$MC_NATIVES" \
      -Dorg.lwjgl.librarypath="$MC_NATIVES" -Dfabric.gameVersion=1.21.1 \
      -cp "$MC_CP" "$MC_MAIN" \
      --username "$BRAIN_USERNAME" --version 1.21.1-fabric --gameDir "$CLI_DIR" \
      --assetsDir "$CLI_DIR/assets" --assetIndex "$MC_ASSET_IDX" \
      --accessToken 0 --userType legacy --width 1280 --height 720 \
      > "$LOG_DIR/mc_client.log" 2>&1 < /dev/null &
    echo $! > "$RUN_DIR/mc_client.pid"
    popd >/dev/null
  else
    echo "[start] cuda:1 VirtualGL/EGL unavailable (visible GPUs=$GPU_COUNT); starting LivingBodyMod MC 1.21.1 client via Xvfb ($XVFB_DISPLAY) + Mesa llvmpipe..."
    pushd "$CLI_DIR" >/dev/null
    DISPLAY="$XVFB_DISPLAY" LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=8 \
      nohup "$JAVA_BIN" -Xms1G -Xmx2G -XX:+UseG1GC -Djava.library.path="$MC_NATIVES" \
      -Dorg.lwjgl.librarypath="$MC_NATIVES" -Dfabric.gameVersion=1.21.1 \
      -cp "$MC_CP" "$MC_MAIN" \
      --username "$BRAIN_USERNAME" --version 1.21.1-fabric --gameDir "$CLI_DIR" \
      --assetsDir "$CLI_DIR/assets" --assetIndex "$MC_ASSET_IDX" \
      --accessToken 0 --userType legacy --width 1280 --height 720 \
      > "$LOG_DIR/mc_client.log" 2>&1 < /dev/null &
    echo $! > "$RUN_DIR/mc_client.pid"
    popd >/dev/null
  fi
fi

# 5) Start external 24x7 Digital Nanny NPC (Tutor) — strictly independent external world entity
if [ "$ENABLE_TUTOR" = "1" ]; then
  if is_alive "$RUN_DIR/tutor_npc.pid"; then
    echo "[start] tutor_npc already running (pid $(cat "$RUN_DIR/tutor_npc.pid"))"
  else
    echo "[start] Starting external Digital Nanny NPC ($TUTOR_USERNAME)..."
    PYTHONPATH="$REPO_ROOT" nohup "$PYTHON_BIN" -u -m deploy.tutor_npc.tutor_daemon \
      --mc-host 127.0.0.1 \
      --mc-port 25565 \
      --rcon-host 127.0.0.1 \
      --rcon-port 25575 \
      --rcon-password "$RCON_PASSWORD" \
      --tutor-username "$TUTOR_USERNAME" \
      --brain-username "$BRAIN_USERNAME" \
      --speak-cooldown 5.0 \
      --server-log "$SRV_DIR/logs/latest.log" \
      > "$LOG_DIR/tutor_npc.log" 2>&1 < /dev/null &
    echo $! > "$RUN_DIR/tutor_npc.pid"
  fi
fi

echo "[start] All services launched. Run deploy/status.sh to inspect."
