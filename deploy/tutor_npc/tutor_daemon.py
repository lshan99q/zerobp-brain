"""External 24x7 Minecraft 1.21.1 Digital Nanny NPC (`Tutor`).

Architectural Red Line #4:
  - Runs as a completely independent external process/entity in the Minecraft world.
  - NEVER reads or writes LivingBrain memory, sockets, or checkpoints.
  - Interacts with LivingBrain strictly through Minecraft world physics & public chat:
    walking nearby (5..16 blocks), tossing real apple items, placing real torches,
    and speaking grounded 32-word proto-language phrases (calm cooldown >= 4s).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
import signal
import socket
import struct
import threading
import time
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from daemon.time_chamber import RconClient

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
LOGGER = logging.getLogger('tutor_npc')

_POS_RE = re.compile(r"\[\s*(-?[0-9.eE+-]+)d?,\s*(-?[0-9.eE+-]+)d?,\s*(-?[0-9.eE+-]+)d?\s*\]")
_NUM_RE = re.compile(r"data:\s*(-?[0-9.]+)")
_DAYTIME_RE = re.compile(r"time is\s+(\d+)")
_CHAT_RE = re.compile(r"<([A-Za-z0-9_]{1,32})>\s*(.+)$")


def pack_varint(val: int) -> bytes:
    out = bytearray()
    val &= 0xFFFFFFFF
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def read_varint_sock(sock: socket.socket) -> int:
    num_read = 0
    result = 0
    while True:
        raw = sock.recv(1)
        if not raw:
            raise EOFError('Socket closed')
        byte = raw[0]
        result |= (byte & 0x7F) << (7 * num_read)
        num_read += 1
        if num_read > 5:
            raise ValueError('VarInt too big')
        if (byte & 0x80) == 0:
            break
    return result


def read_varint_buf(buf: bytes, offset: int = 0) -> Tuple[int, int]:
    num_read = 0
    result = 0
    while True:
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << (7 * num_read)
        num_read += 1
        if (byte & 0x80) == 0:
            break
    return result, offset


def recv_exact(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise EOFError('Socket closed')
        out.extend(chunk)
    return bytes(out)


def pack_string(s: str) -> bytes:
    b = s.encode('utf-8')
    return pack_varint(len(b)) + b


def _json_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


@dataclass
class ObservedWorldState:
    online: bool = False
    x: float = 0.0
    y: float = 64.0
    z: float = 0.0
    health: float = 20.0
    food: int = 20
    air: int = 300
    has_apple: bool = False
    daytime: int = 6000


class TutorMcClient:
    """Persistent MC 1.21.1 (protocol 767) visible player entity for Tutor NPC."""

    def __init__(self, host: str, port: int, username: str) -> None:
        self.host = host
        self.port = int(port)
        self.username = username
        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._threshold = -1
        self.connected = False
        self.x = 0.0
        self.y = 64.0
        self.z = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self._has_pos = False

    def close(self) -> None:
        self.connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def send_packet(self, pid: int, data: bytes = b"") -> None:
        with self._send_lock:
            if self._sock is None:
                raise ConnectionError('Tutor socket not connected')
            inner = pack_varint(pid) + data
            if self._threshold >= 0:
                if len(inner) >= self._threshold:
                    comp = zlib.compress(inner)
                    body = pack_varint(len(inner)) + comp
                else:
                    body = pack_varint(0) + inner
                self._sock.sendall(pack_varint(len(body)) + body)
            else:
                self._sock.sendall(pack_varint(len(inner)) + inner)

    def _recv_packet(self) -> Tuple[int, bytes]:
        assert self._sock is not None
        pkt_len = read_varint_sock(self._sock)
        raw = recv_exact(self._sock, pkt_len)
        if self._threshold >= 0:
            data_len, off = read_varint_buf(raw, 0)
            payload = zlib.decompress(raw[off:]) if data_len > 0 else raw[off:]
        else:
            payload = raw
        pid, off = read_varint_buf(payload, 0)
        return pid, payload[off:]

    def connect(self) -> None:
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=10.0)
        s.settimeout(10.0)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = s
        self._threshold = -1

        # 1) Handshake (protocol 767 = MC 1.21.1, next state 2 = Login)
        hs = pack_varint(767) + pack_string(self.host) + struct.pack(">H", self.port) + pack_varint(2)
        self.send_packet(0x00, hs)
        # 2) Login Start (offline UUID)
        offline_uuid = uuid.uuid3(uuid.NAMESPACE_DNS, f'OfflinePlayer:{self.username}')
        self.send_packet(0x00, pack_string(self.username) + offline_uuid.bytes)

        # Login phase
        while True:
            pid, data = self._recv_packet()
            if pid == 0x03:  # Set Compression
                self._threshold, _ = read_varint_buf(data, 0)
            elif pid == 0x02:  # Login Success
                self.send_packet(0x03)  # Login Acknowledged -> Configuration
                break
            elif pid == 0x00:  # Disconnect
                raise RuntimeError(f'Tutor login disconnected: {data!r}')

        # Configuration phase (MC 1.21.1)
        while True:
            pid, data = self._recv_packet()
            if pid == 0x04:  # Keep Alive (config)
                self.send_packet(0x04, data)
            elif pid == 0x05:  # Ping (config)
                self.send_packet(0x05, data)
            elif pid == 0x0E:  # Known Packs -> empty reply
                self.send_packet(0x07, pack_varint(0))
            elif pid == 0x03:  # Finish Configuration -> Ack
                self.send_packet(0x03)
                break
            elif pid == 0x02:  # Disconnect (config)
                raise RuntimeError(f'Tutor config disconnected: {data!r}')

        self._sock.settimeout(0.25)
        self.connected = True
        LOGGER.info('Tutor player entity %s joined MC world at %s:%d', self.username, self.host, self.port)

    def pump_packets(self, max_packets: int = 32) -> None:
        """Handle keep-alives, pings, and position syncs without blocking."""
        if not self.connected or self._sock is None:
            return
        for _ in range(max_packets):
            try:
                pid, data = self._recv_packet()
            except socket.timeout:
                return
            if pid == 0x26:  # Play Clientbound Keep Alive -> Serverbound 0x18
                self.send_packet(0x18, data)
            elif pid == 0x35:  # Play Clientbound Ping -> Serverbound Pong 0x27
                self.send_packet(0x27, data)
            elif pid == 0x40 and len(data) >= 33:  # Synchronize Player Position
                dx, dy, dz, yaw, pitch, flags = struct.unpack_from(">dddffB", data, 0)
                tp_id, _ = read_varint_buf(data, 33)
                self.x = (self.x + dx) if (flags & 0x01) else dx
                self.y = (self.y + dy) if (flags & 0x02) else dy
                self.z = (self.z + dz) if (flags & 0x04) else dz
                self.yaw = (self.yaw + yaw) if (flags & 0x08) else yaw
                self.pitch = (self.pitch + pitch) if (flags & 0x10) else pitch
                self._has_pos = True
                self.send_packet(0x00, pack_varint(tp_id))  # Confirm Teleportation
            elif pid == 0x1D:  # Disconnect (Play)
                raise ConnectionError(f'Tutor kicked from play: {data[:120]!r}')

    def move_and_look(self, x: float, y: float, z: float, yaw: float, pitch: float, on_ground: bool = True) -> None:
        if not self.connected:
            return
        self.x, self.y, self.z, self.yaw, self.pitch = x, y, z, yaw, pitch
        payload = struct.pack(">dddff?", x, y, z, yaw, pitch, bool(on_ground))
        self.send_packet(0x1B, payload)  # Set Player Position and Rotation (1.21.1)

    def swing_arm(self) -> None:
        if not self.connected:
            return
        self.send_packet(0x36, pack_varint(0))  # Swing Main Hand (1.21.1)


class DigitalNannyTutor:
    """24x7 calm external caretaker NPC in the Minecraft world (no access to brain internals)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.client = TutorMcClient(args.mc_host, args.mc_port, args.tutor_username)
        self.rcon = RconClient(args.rcon_host, args.rcon_port, args.rcon_password, timeout=3.0)
        self.log_path = Path(args.server_log).expanduser()
        self._log_offset = 0
        self._log_inode: Optional[int] = None
        self._running = True

        self._last_speak_ts = 0.0
        self._last_apple_ts = 0.0
        self._last_torch_ts = 0.0
        self._last_water_warn_ts = 0.0
        self._last_ambient_ts = 0.0
        self._last_world_setup_ts = 0.0
        self._last_stuck_check_ts = 0.0
        self._last_health = 20.0
        self._last_tutor_health = 20.0
        self._orbit_angle = 0.0
        self._init_log_tail()

    def _install_signals(self) -> None:
        def _stop(signum: int, _frame: object) -> None:
            LOGGER.info('Tutor received signal %d; shutting down cleanly...', signum)
            self._running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

    def _init_log_tail(self) -> None:
        if self.log_path.exists():
            st = self.log_path.stat()
            self._log_inode = st.st_ino
            self._log_offset = st.st_size

    def _poll_brain_chat(self) -> List[str]:
        """Read new public chat messages spoken by LivingBrain from server log."""
        if not self.log_path.exists():
            return []
        messages: List[str] = []
        try:
            st = self.log_path.stat()
            if self._log_inode != st.st_ino or st.st_size < self._log_offset:
                self._log_inode = st.st_ino
                self._log_offset = 0
            if st.st_size == self._log_offset:
                return []
            with open(self.log_path, 'r', encoding='utf-8', errors='replace') as fp:
                fp.seek(self._log_offset)
                chunk = fp.read()
                self._log_offset = fp.tell()
            target = self.args.brain_username.lower()
            for line in chunk.splitlines():
                m = _CHAT_RE.search(line)
                if not m:
                    continue
                speaker, body = m.group(1), m.group(2).strip()
                if speaker.lower() == target and body:
                    messages.append(body)
        except OSError:
            return []
        return messages

    def _ensure_gentle_survival_ecology(self) -> None:
        """Enforce easy difficulty + no hostile mob spawning (keeps hunger/drowning/fall real)."""
        now = time.monotonic()
        if now - self._last_world_setup_ts < 60.0:
            return
        self._last_world_setup_ts = now
        try:
            self.rcon.command('difficulty easy')
            self.rcon.command('gamerule doMobSpawning false')
            self.rcon.command(f'gamemode creative {self.args.tutor_username}')
            self.rcon.command(f'gamemode survival {self.args.brain_username}')
        except Exception as exc:
            LOGGER.warning('World ecology setup skipped: %s', exc)

    def _observe_world(self) -> ObservedWorldState:
        """Observe external Minecraft world facts about LivingBrain via standard server queries."""
        st = ObservedWorldState()
        user = self.args.brain_username
        pos_resp = self.rcon.command(f'data get entity {user} Pos')
        m_pos = _POS_RE.search(pos_resp)
        if not m_pos:
            return st
        st.online = True
        st.x = float(m_pos.group(1))
        st.y = float(m_pos.group(2))
        st.z = float(m_pos.group(3))

        m_hp = _NUM_RE.search(self.rcon.command(f'data get entity {user} Health'))
        if m_hp:
            st.health = float(m_hp.group(1))
        m_food = _NUM_RE.search(self.rcon.command(f'data get entity {user} foodLevel'))
        if m_food:
            st.food = int(float(m_food.group(1)))
        m_air = _NUM_RE.search(self.rcon.command(f'data get entity {user} Air'))
        if m_air:
            st.air = int(float(m_air.group(1)))
        inv_resp = self.rcon.command(f'data get entity {user} Inventory')
        st.has_apple = 'minecraft:apple' in inv_resp
        m_day = _DAYTIME_RE.search(self.rcon.command('time query daytime'))
        if m_day:
            st.daytime = int(m_day.group(1)) % 24000
        return st

    def speak(self, text: str, *, force_min_cooldown: Optional[float] = None) -> bool:
        """Broadcast calm public chat as <Tutor> respecting >=4s anti-spam cooldown."""
        now = time.monotonic()
        cd = max(4.0, float(force_min_cooldown if force_min_cooldown is not None else self.args.speak_cooldown))
        if now - self._last_speak_ts < cd:
            return False
        msg = f"<{self.args.tutor_username}> {text}"
        cmd = f'tellraw @a {{"text":"{_json_escape(msg)}"}}'
        self.rcon.command(cmd)
        self._last_speak_ts = now
        try:
            self.client.swing_arm()
        except Exception:
            pass
        LOGGER.info('Tutor spoke: %s', msg)
        return True

    def toss_apple(self, obs: ObservedWorldState) -> None:
        """Toss a real Minecraft apple item from Tutor toward LivingBrain."""
        now = time.monotonic()
        if now - self._last_apple_ts < 4.0:
            return
        self._last_apple_ts = now
        # Spawn real apple item 1.5 blocks away from LivingBrain drifting gently toward it
        dx = obs.x - self.client.x
        dz = obs.z - self.client.z
        dist = max(0.5, math.hypot(dx, dz))
        ux, uz = dx / dist, dz / dist
        sx = obs.x - ux * 1.4
        sy = obs.y + 1.1
        sz = obs.z - uz * 1.4
        vx = ux * 0.14
        vz = uz * 0.14
        nbt = (
            '{Item:{id:"minecraft:apple",count:2},PickupDelay:10s,'
            f'Motion:[{vx:.3f}d,0.18d,{vz:.3f}d]}}'
        )
        self.rcon.command(f"summon minecraft:item {sx:.2f} {sy:.2f} {sz:.2f} {nbt}")
        try:
            self.client.swing_arm()
        except Exception:
            pass
        LOGGER.info('Tutor tossed 2 apples near LivingBrain at (%.1f, %.1f, %.1f)', sx, sy, sz)

    def place_torch(self, obs: ObservedWorldState) -> None:
        """Place a real Minecraft torch near LivingBrain without overwriting solid blocks."""
        now = time.monotonic()
        if now - self._last_torch_ts < 6.0:
            return
        self._last_torch_ts = now
        bx = int(math.floor(obs.x)) + 2
        by = int(math.floor(obs.y))
        bz = int(math.floor(obs.z))
        # Place only if air (keep mode never destroys player builds)
        self.rcon.command(f"setblock {bx} {by} {bz} minecraft:torch keep")
        try:
            self.client.swing_arm()
        except Exception:
            pass
        LOGGER.info('Tutor placed torch at (%d, %d, %d)', bx, by, bz)

    def _compute_look_angles(self, nx: float, ny: float, nz: float, obs: ObservedWorldState) -> Tuple[float, float]:
        look_dx = obs.x - nx
        look_dy = (obs.y + 1.5) - (ny + 1.62)
        look_dz = obs.z - nz
        horiz = max(1e-4, math.hypot(look_dx, look_dz))
        yaw = math.degrees(math.atan2(-look_dx, look_dz))
        pitch = max(-45.0, min(45.0, -math.degrees(math.atan2(look_dy, horiz))))
        return yaw, pitch

    def _is_safe_stand_pos(self, ix: int, iy: int, iz: int) -> bool:
        """True iff (ix, iy-1, iz) is solid non-liquid ground and (ix, iy..iy+1, iz) are air."""
        cmd = (
            f"execute positioned {ix} {iy} {iz} "
            "unless block ~ ~-1 ~ minecraft:air "
            "unless block ~ ~-1 ~ minecraft:cave_air "
            "unless block ~ ~-1 ~ minecraft:water "
            "unless block ~ ~-1 ~ minecraft:lava "
            "unless block ~ ~-1 ~ minecraft:short_grass "
            "unless block ~ ~-1 ~ minecraft:tall_grass "
            "if block ~ ~ ~ minecraft:air "
            "if block ~ ~1 ~ minecraft:air"
        )
        resp = self.rcon.command(cmd)
        return "Test passed" in resp

    def _find_safe_ground_y(self, x: float, z: float, ref_y: float) -> Optional[int]:
        """Scan ref_y-2 .. ref_y+8 upward to find the first safe ground-level air column."""
        ix = math.floor(x)
        iz = math.floor(z)
        base_y = math.floor(ref_y)
        for y in range(base_y - 2, base_y + 9):
            if self._is_safe_stand_pos(ix, y, iz):
                return y
        return None

    def _teleport_tutor(self, nx: float, ny: float, nz: float, obs: ObservedWorldState) -> None:
        yaw, pitch = self._compute_look_angles(nx, ny, nz, obs)
        self.rcon.command(
            f"tp {self.args.tutor_username} {nx:.2f} {ny:.2f} {nz:.2f} {yaw:.1f} {pitch:.1f}"
        )
        self.client.x, self.client.y, self.client.z = nx, ny, nz
        self.client.yaw, self.client.pitch = yaw, pitch
        self.client._has_pos = True

    def _escape_to_safe_surface(self, obs: ObservedWorldState, preferred: Optional[Tuple[float, float]] = None) -> bool:
        """Find safe surface at preferred (x,z), or within 3 blocks of LivingBrain, or fallback /spreadplayers."""
        candidates: List[Tuple[float, float]] = []
        if preferred is not None:
            candidates.append(preferred)
        # Probe clean offsets around 5..8 blocks first, then close 2..3 block safety spots near LivingBrain
        for radius in (6.5, 3.0, 2.0):
            for deg in (0, 90, 180, 270, 45, 135, 225, 315):
                rad = math.radians(deg)
                candidates.append((obs.x + math.cos(rad) * radius, obs.z + math.sin(rad) * radius))
        for cx, cz in candidates:
            sy = self._find_safe_ground_y(cx, cz, obs.y)
            if sy is not None:
                sx = math.floor(cx) + 0.5
                sz = math.floor(cz) + 0.5
                self._teleport_tutor(sx, float(sy), sz, obs)
                return True

        # Final fallback: vanilla /spreadplayers picks highest non-liquid solid surface
        self.rcon.command(
            f"spreadplayers {obs.x:.1f} {obs.z:.1f} 4 10 false {self.args.tutor_username}"
        )
        pos_resp = self.rcon.command(f"data get entity {self.args.tutor_username} Pos")
        m_pos = _POS_RE.search(pos_resp)
        if m_pos:
            tx, ty, tz = float(m_pos.group(1)), float(m_pos.group(2)), float(m_pos.group(3))
            yaw, pitch = self._compute_look_angles(tx, ty, tz, obs)
            self.client.x, self.client.y, self.client.z = tx, ty, tz
            self.client._has_pos = True
            self.client.move_and_look(tx, ty, tz, yaw, pitch, on_ground=True)
            return True
        return False

    def _self_check_stuck(self, obs: ObservedWorldState) -> bool:
        """Verify Tutor is standing in air on solid ground and not suffocating; auto-unstuck if trapped."""
        pos_resp = self.rcon.command(f"data get entity {self.args.tutor_username} Pos")
        m_pos = _POS_RE.search(pos_resp)
        if m_pos:
            self.client.x = float(m_pos.group(1))
            self.client.y = float(m_pos.group(2))
            self.client.z = float(m_pos.group(3))
            self.client._has_pos = True
        hp_resp = self.rcon.command(f"data get entity {self.args.tutor_username} Health")
        m_hp = _NUM_RE.search(hp_resp)
        suffocating = False
        if m_hp:
            cur_hp = float(m_hp.group(1))
            if cur_hp < self._last_tutor_health - 0.1:
                suffocating = True
            self._last_tutor_health = cur_hp
        ix = math.floor(self.client.x)
        iy = math.floor(self.client.y)
        iz = math.floor(self.client.z)
        if suffocating or not self._is_safe_stand_pos(ix, iy, iz):
            LOGGER.warning(
                "Tutor stuck/unsafe at (%.2f, %.2f, %.2f) suffocating=%s -> teleporting to safe surface",
                self.client.x, self.client.y, self.client.z, suffocating,
            )
            self._escape_to_safe_surface(obs)
            return True
        return False

    def _update_companion_position(self, obs: ObservedWorldState) -> None:
        """Keep Tutor visibly accompanying LivingBrain within 5..16 blocks on safe ground, facing it."""
        now = time.monotonic()
        if (not self.client._has_pos) or (now - self._last_stuck_check_ts >= 2.0):
            self._last_stuck_check_ts = now
            if self._self_check_stuck(obs):
                return

        self._orbit_angle = (self._orbit_angle + 0.04) % (2.0 * math.pi)
        desired_r = 7.5
        target_x = obs.x + math.cos(self._orbit_angle) * desired_r
        target_z = obs.z + math.sin(self._orbit_angle) * desired_r

        dx = obs.x - self.client.x
        dz = obs.z - self.client.z
        dist_to_brain = math.hypot(dx, dz)

        if (not self.client._has_pos) or dist_to_brain > 24.0 or abs(obs.y - self.client.y) > 12.0:
            self._escape_to_safe_surface(obs, preferred=(target_x, target_z))
            return

        # Smoothly walk toward comfortable 5..16 block companion ring
        if dist_to_brain > 14.0 or dist_to_brain < 5.0:
            step_x = target_x - self.client.x
            step_z = target_z - self.client.z
            step_len = max(1e-4, math.hypot(step_x, step_z))
            max_step = 0.85
            scale = min(1.0, max_step / step_len)
            nx = self.client.x + step_x * scale
            nz = self.client.z + step_z * scale
        else:
            nx = self.client.x + 0.08 * (target_x - self.client.x)
            nz = self.client.z + 0.08 * (target_z - self.client.z)

        safe_y = self._find_safe_ground_y(nx, nz, obs.y)
        if safe_y is None:
            # Target column is steep cliff/water/wall: hold current safe spot or relocate cleanly
            if dist_to_brain > 16.0 or dist_to_brain < 4.0:
                self._escape_to_safe_surface(obs, preferred=(target_x, target_z))
            else:
                yaw, pitch = self._compute_look_angles(self.client.x, self.client.y, self.client.z, obs)
                self.client.move_and_look(self.client.x, self.client.y, self.client.z, yaw, pitch, on_ground=True)
            return

        ny = float(safe_y)
        yaw, pitch = self._compute_look_angles(nx, ny, nz, obs)
        if abs(ny - self.client.y) > 1.2:
            # Step up/down steep terrain via clean teleport so Tutor never clips into hillsides
            self._teleport_tutor(nx, ny, nz, obs)
        else:
            self.client.move_and_look(nx, ny, nz, yaw, pitch, on_ground=True)

    def _respond_to_brain_utterance(self, utterance: str, obs: ObservedWorldState) -> None:
        """Socially contingent response when LivingBrain speaks in public chat."""
        low = utterance.lower()
        LOGGER.info('Tutor heard LivingBrain say: %s', utterance)
        if any(k in utterance or k in low for k in ("苹果", "吃", "饿", "要", "apple", "eat", "hungry", "want")):
            self.toss_apple(obs)
            self.speak("给 苹果 吃 好")
        elif any(k in utterance or k in low for k in ("火把", "亮", "黑", "怕", "torch", "light", "dark", "scared")):
            self.place_torch(obs)
            self.speak("火把 亮 好")
        elif any(k in utterance or k in low for k in ("水", "上", "跳", "water", "up", "jump")):
            self.speak("水 上 跳 好")
        elif any(k in utterance or k in low for k in ("嗨", "你", "来", "我", "hi", "you", "come", "me")):
            self.speak("嗨 你 好 来")
        elif any(k in utterance or k in low for k in ("痛", "hurt")):
            self.toss_apple(obs)
            self.speak("不 怕 吃 苹果")
        else:
            self.speak(f"{utterance} 好")

    def _proactive_nurturing(self, obs: ObservedWorldState) -> None:
        """Calm proactive nurturing: underwater cue, dark torch, hungry apple, gentle greeting."""
        now = time.monotonic()
        # 1) Underwater air dropping -> cue swim up
        if obs.air < 275 and (now - self._last_water_warn_ts >= 8.0):
            self._last_water_warn_ts = now
            self.speak("水 上 跳")
            return
        # 2) Pain / took damage
        if obs.health < self._last_health - 0.5:
            self._last_health = obs.health
            self.toss_apple(obs)
            self.speak("痛 吃 苹果")
            return
        self._last_health = obs.health
        # 3) Hungry or missing apples -> toss real apples so right-click eating has biological payoff
        if (obs.food <= 17 or not obs.has_apple) and (now - self._last_apple_ts >= 20.0):
            self.toss_apple(obs)
            self.speak("饿 吃 苹果" if obs.food <= 17 else "给 苹果 吃")
            return
        # 4) Nighttime / dark -> place real torch & name it
        is_night = 12500 <= obs.daytime <= 23500
        if is_night and (now - self._last_torch_ts >= 25.0):
            self.place_torch(obs)
            self.speak("黑 火把 亮")
            return
        # 5) Calm periodic grounded companion greeting (anti-spam >= 35s)
        if now - self._last_speak_ts >= 35.0 and now - self._last_ambient_ts >= 35.0:
            self._last_ambient_ts = now
            phrases = ("嗨 你 好", "看 我 来", "树 木 挖", "走 来 看")
            phrase = phrases[int(now // 35) % len(phrases)]
            self.speak(phrase)

    def run(self) -> None:
        self._install_signals()
        LOGGER.info(
            'DigitalNannyTutor starting (tutor=%s, brain=%s, mc=%s:%d, rcon=%s:%d, cooldown=%.1fs)',
            self.args.tutor_username,
            self.args.brain_username,
            self.args.mc_host,
            self.args.mc_port,
            self.args.rcon_host,
            self.args.rcon_port,
            self.args.speak_cooldown,
        )
        last_step_ts = 0.0
        try:
            while self._running:
                if not self.client.connected:
                    try:
                        self.client.connect()
                        self._last_world_setup_ts = 0.0
                    except Exception as exc:
                        LOGGER.warning('Tutor MC connect retry in 3s: %s', exc)
                        time.sleep(3.0)
                        continue
                try:
                    self.client.pump_packets()
                    now = time.monotonic()
                    if now - last_step_ts >= self.args.step_interval:
                        last_step_ts = now
                        self._ensure_gentle_survival_ecology()
                        obs = self._observe_world()
                        if obs.online:
                            self._update_companion_position(obs)
                            chats = self._poll_brain_chat()
                            if chats:
                                self._respond_to_brain_utterance(chats[-1], obs)
                            else:
                                self._proactive_nurturing(obs)
                except Exception as exc:
                    LOGGER.warning('Tutor loop error (reconnecting): %s', exc)
                    self.client.close()
                    self.rcon.close()
                    time.sleep(2.0)
        finally:
            self.client.close()
            self.rcon.close()
            LOGGER.info('DigitalNannyTutor stopped.')


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="External 24x7 Minecraft 1.21.1 Digital Nanny NPC (Tutor)")
    p.add_argument('--mc-host', default='127.0.0.1')
    p.add_argument('--mc-port', type=int, default=25565)
    p.add_argument('--rcon-host', default='127.0.0.1')
    p.add_argument('--rcon-port', type=int, default=25575)
    p.add_argument('--rcon-password', default='zerobp_rcon_2026')
    p.add_argument('--tutor-username', default='Tutor')
    p.add_argument('--brain-username', default='LivingBrain')
    p.add_argument('--speak-cooldown', type=float, default=5.0, help='Minimum seconds between Tutor utterances (>=4.0)')
    p.add_argument('--step-interval', type=float, default=0.5, help='World observation/movement cadence in seconds')
    p.add_argument('--server-log', default='deploy/mc-server/logs/latest.log')
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    DigitalNannyTutor(args).run()


if __name__ == '__main__':
    main()
