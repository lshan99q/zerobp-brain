"""Hyperbolic Time Chamber controller for Minecraft 1.21.1 Fabric Server.

Monitors online players via RCON /list + server latest.log join/leave events:
  - Only LivingBrain online -> `/tick rate <sprint_tps>` (default 100 = 5x)
  - Any human player joins  -> immediately `/tick rate 20` (1x normal speed)
  - All humans leave for >= grace_sec (default 5.0s) -> back to `/tick rate <sprint_tps>`
  - Publishes read-only world speed state to world_status.json for :8088 monitor.

Strictly server-side time-rate management; never drives or controls the brain.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import socket
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple, Tuple

LOGGER = logging.getLogger('zerobp.time_chamber')
_RCON_HDR = struct.Struct('<iii')
_LIST_RE = re.compile(r'players online:(.*)$', re.IGNORECASE)
_JOIN_RE = re.compile(r':\s+([A-Za-z0-9_]{1,32}) joined the game')
_LEFT_RE = re.compile(r':\s+([A-Za-z0-9_]{1,32}) left the game')


class RconClient:
    """Minimal pure-Python Source/Minecraft RCON client (zero external dependencies)."""

    def __init__(self, host: str, port: int, password: str, timeout: float = 3.0) -> None:
        self.host = host
        self.port = int(port)
        self.password = password
        self.timeout = float(timeout)
        self._sock: Optional[socket.socket] = None
        self._req_id = 1

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError('RCON socket closed')
            buf.extend(chunk)
        return bytes(buf)

    def _send_packet(self, ptype: int, payload: str) -> Tuple[int, int, str]:
        assert self._sock is not None
        req_id = self._req_id
        self._req_id = (self._req_id % 2_000_000_000) + 1
        body = payload.encode('utf-8') + b'\x00\x00'
        pkt = _RCON_HDR.pack(len(body) + 8, req_id, ptype) + body
        self._sock.sendall(pkt)
        raw_len = self._recv_exact(4)
        (resp_len,) = struct.unpack('<i', raw_len)
        raw_rest = self._recv_exact(resp_len)
        resp_id, resp_type = struct.unpack('<ii', raw_rest[:8])
        resp_text = raw_rest[8:-2].decode('utf-8', errors='replace')
        return resp_id, resp_type, resp_text

    def connect(self) -> None:
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.settimeout(self.timeout)
        self._sock = s
        resp_id, _, _ = self._send_packet(3, self.password)
        if resp_id == -1:
            self.close()
            raise PermissionError('RCON authentication failed')

    def command(self, cmd: str) -> str:
        if self._sock is None:
            self.connect()
        try:
            _, _, text = self._send_packet(2, cmd)
            return text
        except Exception:
            self.connect()
            _, _, text = self._send_packet(2, cmd)
            return text


def parse_list_players(resp: str) -> List[str]:
    m = _LIST_RE.search(resp)
    if not m:
        return []
    tail = m.group(1).strip()
    if not tail:
        return []
    return [p.strip() for p in tail.split(',') if p.strip()]


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


class TimeChamberController:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.rcon = RconClient(args.rcon_host, args.rcon_port, args.rcon_password)
        self.status_path = Path(args.world_status_file).expanduser()
        self.log_path = Path(args.server_log).expanduser() if args.server_log else None
        self._log_offset = 0
        self._log_inode: Optional[int] = None
        self._running = True
        self._current_tps: Optional[float] = None
        self._last_rate_change_ts: float = 0.0
        self._last_human_seen_ts: Optional[float] = None
        self._had_human: bool = False
        self._last_players: List[str] = []
        # WP-2.1 strict 1:1 lockstep adaptive sprint target
        self._calibrated_sprint_tps: float = float(args.sprint_tps)
        self._lockstep_hold_until: float = 0.0
        self._last_brain_tps: float = 0.0
        self._last_brain_step_ms: float = 0.0

    def _install_signals(self) -> None:
        def _stop(signum: int, _frame: object) -> None:
            LOGGER.info('Received signal %d; stopping TimeChamberController', signum)
            self._running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

    def _poll_log_events(self) -> bool:
        """Return True if a join/leave event was observed in latest.log for instant reaction."""
        if self.log_path is None or not self.log_path.exists():
            return False
        try:
            st = self.log_path.stat()
            if self._log_inode != st.st_ino or st.st_size < self._log_offset:
                self._log_inode = st.st_ino
                self._log_offset = st.st_size
                return False
            if st.st_size == self._log_offset:
                return False
            with self.log_path.open('r', encoding='utf-8', errors='replace') as f:
                f.seek(self._log_offset)
                chunk = f.read()
                self._log_offset = f.tell()
            for line in chunk.splitlines():
                if _JOIN_RE.search(line) or _LEFT_RE.search(line):
                    return True
        except OSError:
            return False
        return False

    def _resolve_monitor_url(self) -> Optional[str]:
        if self.args.monitor_url:
            return str(self.args.monitor_url)
        port_file = self.status_path.parent / 'run' / 'monitor_port'
        try:
            if port_file.exists():
                p = int(port_file.read_text(encoding='utf-8').strip())
                return f'http://127.0.0.1:{p}/api/snapshot'
        except Exception:
            pass
        return None

    def _query_brain_telemetry(self) -> Optional[Tuple[float, float, bool]]:
        url = self._resolve_monitor_url()
        if not url:
            return None
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status != 200:
                    return None
                data = json.loads(r.read().decode('utf-8'))
            lat = data.get('latest', {})
            measured_tps = float(lat.get('measured_tps', 0.0))
            step_ms = float(lat.get('step_ms', 0.0))
            is_dreaming = bool(lat.get('is_dreaming', True))
            return measured_tps, step_ms, is_dreaming
        except Exception:
            return None

    def _calibrate_lockstep_tps(self, now: float) -> float:
        """Keep server TPS at 85%-90% of sustainable end-to-end brain TPS (deviation <=10%)."""
        if not self.args.adaptive_lockstep:
            return float(self.args.sprint_tps)
        # Wait settle window after any rate switch so rolling measured_tps reflects steady state
        if (now - self._last_rate_change_ts) < self.args.settle_sec:
            return self._calibrated_sprint_tps
        info = self._query_brain_telemetry()
        if info is None:
            return self._calibrated_sprint_tps
        measured_tps, step_ms, is_dreaming = info
        self._last_brain_tps = measured_tps
        self._last_brain_step_ms = step_ms
        if is_dreaming or measured_tps < 5.0:
            return self._calibrated_sprint_tps

        cur = float(self._current_tps if self._current_tps is not None else self._calibrated_sprint_tps)
        lo = float(self.args.min_sprint_tps)
        hi = float(self.args.sprint_tps)
        ratio = float(self.args.lockstep_ratio)

        # Regime A: Slipping (brain_tps < 92% of commanded server TPS) -> back off to 88% of true ceiling
        if measured_tps < cur * 0.92:
            target = max(lo, min(hi, round(measured_tps * ratio)))
            if abs(target - self._calibrated_sprint_tps) >= 2.0:
                LOGGER.info(
                    'Lockstep slip detected (server=%.0f vs brain=%.1f TPS, step=%.2fms) -> calibrating to %.0f TPS',
                    cur, measured_tps, step_ms, target,
                )
                self._calibrated_sprint_tps = float(target)
                self._lockstep_hold_until = now + 45.0
        # Regime B: Solid 1:1 lockstep with spare headroom -> gently probe upward after hold window
        elif now >= self._lockstep_hold_until and self._calibrated_sprint_tps < hi and measured_tps >= cur * 0.96:
            step_cap = (1000.0 / max(2.0, step_ms + 3.5)) * ratio
            if self._calibrated_sprint_tps + 3.0 <= min(hi, step_cap):
                self._calibrated_sprint_tps = float(min(hi, round(self._calibrated_sprint_tps + 4.0)))
                self._lockstep_hold_until = now + 20.0
        return self._calibrated_sprint_tps

    def _set_tick_rate(self, tps: float, reason: str) -> None:
        tps_i = int(round(tps))
        if self._current_tps is not None and int(round(self._current_tps)) == tps_i:
            return
        resp = self.rcon.command(f'tick rate {tps_i}')
        self._current_tps = float(tps_i)
        self._last_rate_change_ts = time.monotonic()
        LOGGER.info('Switched MC server tick rate -> %d TPS (%s) | server reply: %s', tps_i, reason, resp.strip())

    def _publish_status(self, players: List[str], human_online: bool, brain_online: bool) -> None:
        tps = float(self._current_tps if self._current_tps is not None else self.args.normal_tps)
        mult = tps / 20.0
        mode = 'time_chamber' if tps > 20.5 else ('human_coop' if human_online else 'normal')
        label = f'{mult:.1f}x ({int(round(tps))} TPS)'
        atomic_write_json(
            self.status_path,
            {
                'target_tps': tps,
                'multiplier': round(mult, 2),
                'mode': mode,
                'label': label,
                'online_players': players,
                'human_online': human_online,
                'brain_online': brain_online,
                'brain_username': self.args.brain_username,
                'sprint_tps': self.args.sprint_tps,
                'calibrated_sprint_tps': round(self._calibrated_sprint_tps, 1),
                'measured_brain_tps': round(self._last_brain_tps, 2),
                'adaptive_lockstep': bool(self.args.adaptive_lockstep),
                'updated_at': round(time.time(), 3),
            },
        )

    def step_once(self) -> None:
        resp = self.rcon.command('list')
        players = parse_list_players(resp)
        brain_lower = self.args.brain_username.lower()
        npc_set = {
            u.strip().lower() for u in str(getattr(self.args, 'npc_usernames', 'Tutor')).split(',') if u.strip()
        }
        brain_online = any(p.lower() == brain_lower for p in players)
        humans = [p for p in players if p.lower() != brain_lower and p.lower() not in npc_set]
        human_online = len(humans) > 0
        now = time.monotonic()

        if players != self._last_players:
            LOGGER.info('Online players changed: %s (brain=%s, humans=%s)', players, brain_online, humans)
            self._last_players = list(players)

        if human_online:
            self._had_human = True
            self._last_human_seen_ts = now
            self._set_tick_rate(self.args.normal_tps, f'human player online: {humans}')
        elif brain_online:
            if self._had_human and self._last_human_seen_ts is not None:
                elapsed = now - self._last_human_seen_ts
                if elapsed >= self.args.human_leave_grace:
                    self._had_human = False
                    self._set_tick_rate(
                        self._calibrated_sprint_tps,
                        f'all humans left >={self.args.human_leave_grace:.1f}s -> Hyperbolic Time Chamber',
                    )
                else:
                    self._set_tick_rate(self.args.normal_tps, 'waiting human-leave grace window')
            else:
                target_tps = self._calibrate_lockstep_tps(now)
                self._set_tick_rate(target_tps, 'LivingBrain solo -> 1:1 lockstep Hyperbolic Time Chamber')
        else:
            self._set_tick_rate(self.args.normal_tps, 'no LivingBrain online -> idle 20 TPS')

        self._publish_status(players, human_online, brain_online)

    def run(self) -> None:
        self._install_signals()
        LOGGER.info(
            'TimeChamberController started (rcon=%s:%d, brain=%s, sprint=%d TPS, grace=%.1fs)',
            self.args.rcon_host,
            self.args.rcon_port,
            self.args.brain_username,
            self.args.sprint_tps,
            self.args.human_leave_grace,
        )
        last_poll = 0.0
        try:
            while self._running:
                now = time.monotonic()
                log_hit = self._poll_log_events()
                if log_hit or (now - last_poll >= self.args.poll_interval):
                    last_poll = now
                    try:
                        self.step_once()
                    except Exception as exc:
                        LOGGER.warning('RCON poll error (retrying): %s', exc)
                        self.rcon.close()
                time.sleep(0.1)
        finally:
            self.rcon.close()
            LOGGER.info('TimeChamberController stopped.')


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Minecraft 1.21.1 Hyperbolic Time Chamber auto-tick-rate controller')
    p.add_argument('--rcon-host', default='127.0.0.1')
    p.add_argument('--rcon-port', type=int, default=25575)
    p.add_argument('--rcon-password', default='zerobp_rcon_2026')
    p.add_argument('--brain-username', default='LivingBrain')
    p.add_argument('--npc-usernames', default='Tutor', help='Comma-separated external NPC usernames ignored as human players')
    p.add_argument('--normal-tps', type=float, default=20.0)
    p.add_argument('--sprint-tps', type=float, default=100.0, help='Max Hyperbolic Time Chamber TPS (40..200)')
    p.add_argument('--min-sprint-tps', type=float, default=25.0, help='Min adaptive sprint TPS floor')
    p.add_argument('--lockstep-ratio', type=float, default=0.88, help='Fraction of sustainable TPS ceiling for 1:1 lockstep (0.85..0.90)')
    p.add_argument('--settle-sec', type=float, default=5.0, help='Settle seconds after rate switch before re-measuring')
    p.add_argument('--monitor-url', default='', help='Read-only monitor snapshot URL for adaptive lockstep')
    p.add_argument('--no-adaptive-lockstep', dest='adaptive_lockstep', action='store_false', help='Disable adaptive lockstep cap')
    p.set_defaults(adaptive_lockstep=True)
    p.add_argument('--human-leave-grace', type=float, default=5.0, help='Seconds after last human leaves before accelerating')
    p.add_argument('--poll-interval', type=float, default=1.0)
    p.add_argument('--server-log', default='deploy/mc-server/logs/latest.log')
    p.add_argument('--world-status-file', default='~/.local/share/zerobp-brain/world_status.json')
    p.add_argument('--log-level', default='INFO')
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        stream=sys.stdout,
    )
    ctrl = TimeChamberController(args)
    ctrl.run()


if __name__ == '__main__':
    main()
