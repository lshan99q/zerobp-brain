"""24x7 Cloud LivingBrain Daemon (cuda:0, strict 1:1 lockstep, auto-dreaming, atomic checkpoints).

Hard engineering red lines:
  - Zero external script/LLM/RAG/FSM drivers.
  - Zero runtime backpropagation (strict torch.no_grad(), reuses brain/living_brain.py).
  - Strict byte-exact LBS1/LBM1 wire protocol with 4-byte little-endian uint32 length prefix.
  - Read-only :8088 EEG & Dream web monitor (no reverse control endpoints).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import selectors
import signal
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Optional

import torch

from brain.config import BrainConfig
from brain.living_brain import LivingBrain
from bridge.protocol import decode_sensory_packet, encode_motor_command, encode_motor_command_v2
from contracts.protolang import word_id_to_text
from contracts.io_contract import SensoryPacket
from daemon.telemetry_store import TelemetryStore
from monitor.web_server import ReadOnlyMonitorServer

LOGGER = logging.getLogger('zerobp.daemon')
_LEN_STRUCT = struct.Struct('<I')
_MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap per frame


def atomic_save_checkpoint(brain: LivingBrain, path: Path) -> None:
    """Atomically write living brain checkpoint via tmp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + '.tmp')
    brain.save_checkpoint(tmp_path)
    os.replace(tmp_path, path)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _send_all(sock: socket.socket, data: bytes) -> None:
    view = memoryview(data)
    total = 0
    n = len(data)
    while total < n:
        try:
            sent = sock.send(view[total:])
        except BlockingIOError:
            time.sleep(0.0002)
            continue
        if sent <= 0:
            raise ConnectionResetError('Socket closed during send')
        total += sent


class LivingBrainDaemon:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._running = True
        self.checkpoint_dir = Path(args.checkpoint_dir).expanduser()
        self.checkpoint_path = self.checkpoint_dir / 'checkpoint.pt'
        self.metrics_path = Path(args.metrics_file).expanduser() if args.metrics_file else (self.checkpoint_dir / 'metrics.jsonl')
        self.metrics_interval = max(1, int(args.metrics_interval))
        self._metrics_fp = None
        self._att_streak_cur: int = 0
        self._att_streaks_window: list[int] = []
        self._att_ticks_window: int = 0
        self._fwd_ticks_window: int = 0
        self._jump_ticks_window: int = 0
        self._ticks_window: int = 0
        self.world_status_path = Path(args.world_status_file).expanduser()

        # Enforce V100 sm_70 dtype discipline
        if args.dtype == 'bfloat16':
            raise ValueError('bfloat16 is forbidden on V100 sm_70')

        self.cfg = BrainConfig.v100_minecraft_720p(
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
        )
        self.cfg.retina_mode = args.retina_mode
        if args.ablation_amnesia:
            self.cfg.plasticity_enabled = False
            self.cfg.eta_fast = 0.0
            self.cfg.eta_slow = 0.0
            self.cfg.eta_consolidate = 0.0
            self.cfg.eta_motor = 0.0

        self.brain = LivingBrain(self.cfg)
        if not args.no_resume and self.checkpoint_path.exists():
            try:
                self.brain.load_checkpoint(self.checkpoint_path)
                LOGGER.info(
                    'Restored living checkpoint from %s (tick=%d)',
                    self.checkpoint_path,
                    self.brain.hierarchy.tick,
                )
            except Exception as exc:
                LOGGER.warning('Failed to load checkpoint %s: %s (starting fresh)', self.checkpoint_path, exc)

        self.last_saved_tick = int(self.brain.hierarchy.tick)
        self.store = TelemetryStore(
            d_h=self.cfg.d_H,
            history_len=args.history_len,
            zh_trail_len=args.zh_trail_len,
            image_interval_sec=args.monitor_image_interval,
            world_status_path=self.world_status_path,
            retina_mode=self.cfg.retina_mode,
            ablation_amnesia=bool(args.ablation_amnesia),
            device=self.cfg.device,
            dtype=self.cfg.dtype,
        )
        self.monitor_server: Optional[ReadOnlyMonitorServer] = None
        if not args.no_monitor:
            self.monitor_server = ReadOnlyMonitorServer(
                host=args.monitor_host,
                port=args.monitor_port,
                store=self.store,
            )

        self._sel = selectors.DefaultSelector()
        self._listen_sock: Optional[socket.socket] = None
        self._client_sock: Optional[socket.socket] = None
        self._recv_buf = bytearray()
        self._expected_len: Optional[int] = None
        self._last_sensory_ts: float = 0.0  # 0 => eligible to dream immediately after boot
        self._last_dream_ts: float = 0.0
        self._last_log_ts: float = time.monotonic()
        self._was_dreaming: bool = False

    def _install_signals(self) -> None:
        def _handle(signum: int, _frame: object) -> None:
            LOGGER.info('Received signal %d; initiating graceful shutdown and atomic checkpoint...', signum)
            self._running = False

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def _close_client(self) -> None:
        if self._client_sock is not None:
            try:
                self._sel.unregister(self._client_sock)
            except Exception:
                pass
            try:
                self._client_sock.close()
            except Exception:
                pass
            self._client_sock = None
        self._recv_buf.clear()
        self._expected_len = None
        self.store.set_client_connected(False)

    def _accept_client(self) -> None:
        assert self._listen_sock is not None
        try:
            conn, addr = self._listen_sock.accept()
        except BlockingIOError:
            return
        if self._client_sock is not None:
            LOGGER.info('Replacing existing body connection with new connection from %s', addr)
            self._close_client()
        conn.setblocking(False)
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self._client_sock = conn
        self._recv_buf.clear()
        self._expected_len = None
        self._sel.register(conn, selectors.EVENT_READ, data='client')
        self.store.set_client_connected(True)
        LOGGER.info('LivingBodyMod connected from %s', addr)

    def _maybe_save_checkpoint(self, force: bool = False) -> None:
        cur_tick = int(self.brain.hierarchy.tick)
        if not force and (cur_tick - self.last_saved_tick) < self.args.checkpoint_interval:
            return
        t0 = time.perf_counter()
        atomic_save_checkpoint(self.brain, self.checkpoint_path)
        self.last_saved_tick = cur_tick
        self.store.record_checkpoint(cur_tick)
        LOGGER.info(
            'Atomically saved checkpoint to %s at tick=%d (%.1f ms)',
            self.checkpoint_path,
            cur_tick,
            (time.perf_counter() - t0) * 1000.0,
        )

    def _maybe_log_metrics(self, point: dict) -> None:
        # Track exact per-tick attack hold streaks and locomotion duty cycle between log intervals
        motor = point['motor']
        if not point['is_dreaming']:
            self._ticks_window += 1
            if motor[2] > 0.20:
                self._fwd_ticks_window += 1
            if motor[4] > 0.50:
                self._jump_ticks_window += 1
            if motor[6] > 0.55:
                self._att_ticks_window += 1
                self._att_streak_cur += 1
            elif self._att_streak_cur > 0:
                self._att_streaks_window.append(self._att_streak_cur)
                self._att_streak_cur = 0
        elif self._att_streak_cur > 0:
            self._att_streaks_window.append(self._att_streak_cur)
            self._att_streak_cur = 0

        tick = int(point['tick'])
        if tick <= 0 or (tick % self.metrics_interval) != 0:
            return
        try:
            if self._metrics_fp is None:
                self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
                self._metrics_fp = open(self.metrics_path, 'a', encoding='utf-8')
            denom = max(1, self._ticks_window)
            rec = {
                'ts': point['ts'],
                'tick': tick,
                'is_dreaming': point['is_dreaming'],
                'measured_tps': point['measured_tps'],
                'step_ms': point['step_ms'],
                'fe_ext': point['free_energy_ext'],
                'fe_intero': point['free_energy_intero'],
                'fe_hier': point['free_energy_hier'],
                'modulator': point['modulator_surprise'],
                'vis_richness': point['vis_richness'],
                'pitch_norm': point['pitch_norm'],
                'yaw_spin_ema': point['yaw_spin_ema'],
                'hold_attack': point.get('hold_attack', 0.0),
                'hold_use': point.get('hold_use', 0.0),
                'speak_gate': point.get('speak_gate', 0.0),
                'speak_word_id': point.get('speak_word_id', -1),
                'in_water': point.get('in_water', 0.0),
                'air_level': point.get('air_level', 1.0),
                'dw_fast_l': point['fast_weight_delta_l'],
                'dw_slow': point['slow_weight_delta'],
                'motor_state': motor,
                'window_fwd_ratio': round(self._fwd_ticks_window / denom, 4),
                'window_jump_ratio': round(self._jump_ticks_window / denom, 4),
                'window_attack_ratio': round(self._att_ticks_window / denom, 4),
                'attack_streaks': list(self._att_streaks_window),
                'attack_streak_active': self._att_streak_cur,
            }
            self._att_streaks_window.clear()
            self._att_ticks_window = 0
            self._fwd_ticks_window = 0
            self._jump_ticks_window = 0
            self._ticks_window = 0
            self._metrics_fp.write(json.dumps(rec, separators=(',', ':')) + '\n')
            self._metrics_fp.flush()
        except OSError as exc:
            LOGGER.warning('Failed to append metrics.jsonl: %s', exc)

    @torch.no_grad()
    def _handle_sensory_payload(self, payload: bytes) -> None:
        pkt = decode_sensory_packet(payload, device=self.brain.device)
        if pkt.vision_fovea is not None and pkt.vision_periph is not None:
            self.store.update_resolution(
                int(pkt.vision_fovea.shape[2]),
                int(pkt.vision_fovea.shape[1]),
                int(pkt.vision_periph.shape[2]),
                int(pkt.vision_periph.shape[1]),
            )
        want_img = self.store.needs_image_snapshot(is_dreaming=False)
        cmd, telemetry = self.brain.step(pkt, return_snapshots=want_img)
        now_mono = time.monotonic()
        self._last_sensory_ts = now_mono
        if self._was_dreaming:
            LOGGER.info('Client sensory stream resumed -> AWAKE (tick=%d)', telemetry.tick)
            self._was_dreaming = False

        dream_preview = self.brain.decode_dream_preview(telemetry) if want_img else None
        point = self.store.record_step(
            telemetry,
            cmd,
            real_fovea=pkt.vision_fovea if want_img else None,
            real_periph=pkt.vision_periph if want_img else None,
            dream_preview=dream_preview,
            audio_fft=pkt.audio_fft,
            client_connected=True,
        )
        if cmd.speak_word_id >= 0:
            word_txt = word_id_to_text(cmd.speak_word_id) or str(cmd.speak_word_id)
            LOGGER.info('VOCAL tick=%d word=%s (id=%d) gate=%.3f', telemetry.tick, word_txt, cmd.speak_word_id, cmd.speak_gate)

        if pkt.supports_lbm2:
            motor_payload = encode_motor_command_v2(cmd, tick_id=pkt.tick_id)
        else:
            motor_payload = encode_motor_command(cmd, tick_id=pkt.tick_id)
        frame = _LEN_STRUCT.pack(len(motor_payload)) + motor_payload
        assert self._client_sock is not None
        _send_all(self._client_sock, frame)
        self._maybe_log_metrics(point)
        self._maybe_save_checkpoint(force=False)

    def _read_client(self) -> None:
        assert self._client_sock is not None
        while True:
            try:
                chunk = self._client_sock.recv(262144)
            except BlockingIOError:
                break
            except OSError as exc:
                LOGGER.warning('Client socket read error: %s', exc)
                self._close_client()
                return
            if not chunk:
                LOGGER.info('LivingBodyMod disconnected cleanly')
                self._close_client()
                return
            self._recv_buf.extend(chunk)

        # Process all complete frames in buffer in strict 1:1 lockstep
        while self._client_sock is not None:
            if self._expected_len is None:
                if len(self._recv_buf) < 4:
                    break
                (frame_len,) = _LEN_STRUCT.unpack_from(self._recv_buf, 0)
                del self._recv_buf[:4]
                if frame_len <= 0 or frame_len > _MAX_FRAME_BYTES:
                    LOGGER.error('Invalid frame length %d; dropping client connection', frame_len)
                    self._close_client()
                    return
                self._expected_len = frame_len
            if len(self._recv_buf) < self._expected_len:
                break
            payload = bytes(self._recv_buf[: self._expected_len])
            del self._recv_buf[: self._expected_len]
            self._expected_len = None
            try:
                self._handle_sensory_payload(payload)
            except Exception as exc:
                LOGGER.exception('Error processing LBS1 payload: %s', exc)
                self._close_client()
                return

    @torch.no_grad()
    def _step_dream(self) -> None:
        pkt = SensoryPacket(
            sensory_present=False,
            tick_id=int(self.brain.hierarchy.tick) + 1,
        )
        cmd, telemetry = self.brain.step(pkt, return_snapshots=True)
        if not self._was_dreaming:
            LOGGER.info('Sensory timeout (>%.1fs) -> entering spontaneous DREAMING loop (%.1f Hz, tick=%d)',
                        self.args.dream_timeout, self.args.dream_hz, telemetry.tick)
            self._was_dreaming = True
        dream_preview = self.brain.decode_dream_preview(telemetry)
        point = self.store.record_step(
            telemetry,
            cmd,
            real_fovea=None,
            real_periph=None,
            dream_preview=dream_preview,
            client_connected=self._client_sock is not None,
        )
        self._maybe_log_metrics(point)
        self._maybe_save_checkpoint(force=False)

    def run(self) -> None:
        self._install_signals()
        if self.monitor_server is not None:
            self.monitor_server.start()
            LOGGER.info('Read-only EEG & Dream monitor listening at http://%s:%d',
                        self.args.monitor_host, self.args.monitor_port)

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.args.host, self.args.port))
        srv.listen(4)
        srv.setblocking(False)
        self._listen_sock = srv
        self._sel.register(srv, selectors.EVENT_READ, data='listen')
        LOGGER.info(
            'LivingBrainDaemon listening on tcp://%s:%d | device=%s dtype=%s retina=%s amnesia=%s',
            self.args.host,
            self.args.port,
            self.cfg.device,
            self.cfg.dtype,
            self.cfg.retina_mode,
            self.args.ablation_amnesia,
        )

        dream_period = 1.0 / max(0.5, float(self.args.dream_hz))
        self._last_sensory_ts = time.monotonic() - float(self.args.dream_timeout)

        try:
            with torch.no_grad():
                while self._running:
                    now_mono = time.monotonic()
                    since_sensory = now_mono - self._last_sensory_ts
                    if since_sensory >= self.args.dream_timeout:
                        wait_dream = max(0.0, dream_period - (now_mono - self._last_dream_ts))
                        select_timeout = min(0.05, wait_dream) if wait_dream > 0 else 0.005
                    else:
                        select_timeout = min(0.05, max(0.005, self.args.dream_timeout - since_sensory))

                    events = self._sel.select(timeout=select_timeout)
                    for key, _mask in events:
                        if key.data == 'listen':
                            self._accept_client()
                        elif key.data == 'client':
                            self._read_client()

                    now_mono = time.monotonic()
                    if (now_mono - self._last_sensory_ts) >= self.args.dream_timeout:
                        if (now_mono - self._last_dream_ts) >= dream_period:
                            self._last_dream_ts = now_mono
                            self._step_dream()

                    if now_mono - self._last_log_ts >= 30.0:
                        self._last_log_ts = now_mono
                        snap = self.store.snapshot(include_history=False, include_images=False)['latest']
                        LOGGER.info(
                            'heartbeat tick=%d state=%s tps=%.1f step_ms=%.3f fe_ext=%.4f fe_int=%.4f mod=%.3f spL=%.3f spH=%.3f dead=%d/%d',
                            snap['tick'],
                            'DREAMING' if snap['is_dreaming'] else 'AWAKE',
                            snap['measured_tps'],
                            snap['step_ms'],
                            snap['free_energy_ext'],
                            snap['free_energy_intero'],
                            snap['modulator_surprise'],
                            snap['sparsity_l'],
                            snap['sparsity_h'],
                            snap['dead_neurons_l'],
                            snap['dead_neurons_h'],
                        )
        finally:
            self._close_client()
            if self._listen_sock is not None:
                try:
                    self._sel.unregister(self._listen_sock)
                except Exception:
                    pass
                self._listen_sock.close()
            self._sel.close()
            try:
                self._maybe_save_checkpoint(force=True)
            except Exception as exc:
                LOGGER.exception('Failed to save shutdown checkpoint: %s', exc)
            if self._metrics_fp is not None:
                try:
                    self._metrics_fp.close()
                except OSError:
                    pass
                self._metrics_fp = None
            if self.monitor_server is not None:
                self.monitor_server.stop()
            LOGGER.info('LivingBrainDaemon stopped cleanly.')


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='24x7 LivingBrain Cloud Daemon (Zero-BP, O(1) VRAM)')
    p.add_argument('--host', default='127.0.0.1', help='TCP nerve-trunk bind host')
    p.add_argument('--port', type=int, default=19100, help='TCP nerve-trunk bind port')
    p.add_argument('--device', default='cuda:0', help='PyTorch device (default: cuda:0)')
    p.add_argument('--dtype', default='float32', choices=['float32', 'float16'], help='Precision (bfloat16 forbidden)')
    p.add_argument('--retina-mode', default='v1_prewired', choices=['v1_prewired', 'raw'], help='Retina mode')
    p.add_argument('--ablation-amnesia', action='store_true', help='Disable plasticity (eta=0 control brain)')
    p.add_argument('--seed', type=int, default=42, help='Deterministic initialization seed')
    p.add_argument('--dream-timeout', type=float, default=2.0, help='Seconds without sensory frame before dreaming')
    p.add_argument('--dream-hz', type=float, default=5.0, help='Spontaneous dreaming frequency (Hz)')
    p.add_argument('--checkpoint-dir', default='~/.local/share/zerobp-brain', help='Living checkpoint directory')
    p.add_argument('--checkpoint-interval', type=int, default=10000, help='Ticks between automatic checkpoints')
    p.add_argument('--metrics-file', default='', help='Long-term developmental JSONL log path (default: <checkpoint-dir>/metrics.jsonl)')
    p.add_argument('--metrics-interval', type=int, default=100, help='Ticks between metrics.jsonl rows')
    p.add_argument('--no-resume', action='store_true', help='Ignore existing checkpoint on startup')
    p.add_argument('--world-status-file', default='~/.local/share/zerobp-brain/world_status.json', help='Read-only world TPS status file')
    p.add_argument('--monitor-host', default='0.0.0.0', help='Read-only web monitor bind host')
    p.add_argument('--monitor-port', type=int, default=8088, help='Read-only web monitor bind port')
    p.add_argument('--no-monitor', action='store_true', help='Disable embedded web monitor')
    p.add_argument('--monitor-image-interval', type=float, default=0.15, help='Min seconds between PNG snapshot encodes')
    p.add_argument('--history-len', type=int, default=360, help='Ring buffer length for EEG waveforms')
    p.add_argument('--zh-trail-len', type=int, default=180, help='Ring buffer length for z_H 2D trajectory')
    p.add_argument('--log-level', default='INFO', help='Logging level')
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        stream=sys.stdout,
    )
    daemon = LivingBrainDaemon(args)
    daemon.run()


if __name__ == '__main__':
    main()
