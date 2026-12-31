#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MC_VERSION="1.21.1"
FABRIC_LOADER="0.16.10"
FABRIC_INSTALLER_URL="https://maven.fabricmc.net/net/fabricmc/fabric-installer/2.0.1/fabric-installer-2.0.1.jar"
FABRIC_API_URL="https://cdn.modrinth.com/data/P7dR8mSH/versions/xAFIszFy/fabric-api-0.116.19%2B1.21.1.jar"
LITHIUM_URL="https://cdn.modrinth.com/data/gvQqBUqZ/versions/N08Z8wog/lithium-fabric-0.15.4%2Bmc1.21.1.jar"
PYTHON_BIN="${ZEROBP_PYTHON:-/home/lshan/.venv-moemem-v100/bin/python}"
JDK21_HOME="${ZEROBP_JAVA_HOME:-$HOME/.local/jdks/jdk-21}"
GRADLE_BIN="${ZEROBP_GRADLE:-$HOME/.local/gradle-8.12.1/bin/gradle}"

echo "[setup] Repo root: $REPO_ROOT"

# 1) Ensure Java 21
if [ ! -x "$JDK21_HOME/bin/java" ]; then
  echo "[setup] Downloading Adoptium Temurin JDK 21 to $JDK21_HOME..."
  mkdir -p "$(dirname "$JDK21_HOME")"
  curl -fSL "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jdk/hotspot/normal/eclipse" -o /tmp/temurin21.tar.gz
  rm -rf "$JDK21_HOME" && mkdir -p "$JDK21_HOME"
  tar -xzf /tmp/temurin21.tar.gz -C "$JDK21_HOME" --strip-components=1
  rm -f /tmp/temurin21.tar.gz
fi
export JAVA_HOME="$JDK21_HOME"
export PATH="$JAVA_HOME/bin:$PATH"
java -version

# 2) Ensure Gradle 8.12.1
if [ ! -x "$GRADLE_BIN" ]; then
  echo "[setup] Downloading Gradle 8.12.1..."
  curl -fSL "https://services.gradle.org/distributions/gradle-8.12.1-bin.zip" -o /tmp/gradle-8.12.1-bin.zip
  unzip -q -o /tmp/gradle-8.12.1-bin.zip -d "$HOME/.local/"
  rm -f /tmp/gradle-8.12.1-bin.zip
fi

# 3) Install Fabric 1.21.1 Server + Lithium
SRV_DIR="$REPO_ROOT/deploy/mc-server"
mkdir -p "$SRV_DIR/mods"
if [ ! -f "$SRV_DIR/fabric-server-launch.jar" ]; then
  echo "[setup] Installing Fabric Server $MC_VERSION (loader $FABRIC_LOADER)..."
  curl -fSL "$FABRIC_INSTALLER_URL" -o "$SRV_DIR/fabric-installer.jar"
  (cd "$SRV_DIR" && java -jar fabric-installer.jar server -mcversion "$MC_VERSION" -loader "$FABRIC_LOADER" -downloadMinecraft)
  rm -f "$SRV_DIR/fabric-installer.jar"
fi
echo "eula=true" > "$SRV_DIR/eula.txt"
if [ ! -f "$SRV_DIR/mods/lithium-fabric-0.15.4+mc1.21.1.jar" ]; then
  echo "[setup] Downloading Lithium 1.21.1..."
  curl -fSL "$LITHIUM_URL" -o "$SRV_DIR/mods/lithium-fabric-0.15.4+mc1.21.1.jar"
fi
if [ ! -f "$SRV_DIR/mods/fabric-api-0.116.19+1.21.1.jar" ]; then
  echo "[setup] Downloading Fabric API 1.21.1..."
  curl -fSL "$FABRIC_API_URL" -o "$SRV_DIR/mods/fabric-api-0.116.19+1.21.1.jar"
fi

if [ ! -f "$SRV_DIR/server.properties" ]; then
  cat > "$SRV_DIR/server.properties" <<'EOF'
online-mode=false
server-port=25565
view-distance=6
simulation-distance=5
difficulty=easy
enforce-secure-profile=false
gamemode=survival
allow-flight=true
spawn-protection=0
max-players=8
enable-rcon=true
rcon.port=25575
rcon.password=zerobp_rcon_2026
broadcast-rcon-to-ops=true
motd=ZeroBP LivingBrain 1.21.1 Cradle
level-name=world
level-seed=42069
sync-chunk-writes=false
max-tick-time=60000
EOF
fi

# 4) Build LivingBodyMod (Java 21 / Fabric 1.21.1)
echo "[setup] Building LivingBodyMod..."
(cd "$REPO_ROOT/bridge/fabric-living-body" && "$GRADLE_BIN" --no-daemon -Dorg.gradle.internal.http.socketTimeout=30000 -Dorg.gradle.internal.http.connectionTimeout=30000 build)

# 5) Assemble standalone headless Fabric 1.21.1 Client + install mods
CLI_DIR="$REPO_ROOT/deploy/mc-client"
"$PYTHON_BIN" "$REPO_ROOT/deploy/install_mc_client.py" --mc-version "$MC_VERSION" --fabric-loader "$FABRIC_LOADER" --dir "$CLI_DIR"
cp -f "$SRV_DIR/mods/fabric-api-0.116.19+1.21.1.jar" "$CLI_DIR/mods/"
MOD_JAR="$(ls -1 "$REPO_ROOT"/bridge/fabric-living-body/build/libs/living-body-mod-*.jar | grep -v sources | head -n 1)"
cp -f "$MOD_JAR" "$CLI_DIR/mods/living-body-mod.jar"
mkdir -p "$CLI_DIR/config"
if [ ! -f "$CLI_DIR/config/living_body.properties" ]; then
  cat > "$CLI_DIR/config/living_body.properties" <<'EOF'
brain.host=127.0.0.1
brain.port=19100
server.host=127.0.0.1
server.port=25565
render.width=1280
render.height=720
fovea.base_size=192
periph.width=128
periph.height=72
max.turn.deg=12.0
socket.timeout.ms=500
auto.connect=true
auto.respawn=true
capture.use_pbo=true
EOF
fi

echo "[setup] WP-2 Minecraft 1.21.1 Server + LivingBodyMod Client setup complete!"
