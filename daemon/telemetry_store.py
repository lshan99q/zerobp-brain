"""Thread-safe read-only telemetry ring buffer, z_H 2D projector, and pure-Python PNG encoder."""

from __future__ import annotations

import base64
import collections
import json
import math
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch

from contracts.io_contract import BrainTelemetry, MotorCommand
from contracts.protolang import decode_active_audio_words, word_id_to_text


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgb_chw_to_png_b64(tensor_chw: Optional[torch.Tensor]) -> Optional[str]:
    """Encode a [3, H, W] float [0,1] or uint8 RGB tensor into a base64 PNG data URI without PIL."""
    if tensor_chw is None:
        return None
    with torch.no_grad():
        t = tensor_chw.detach().to('cpu')
        if t.ndim == 4:
            t = t[0]
        if t.dtype != torch.uint8:
            t = t.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        # CHW -> HWC uint8 contiguous
        hwc = t.permute(1, 2, 0).contiguous()
        h, w, c = hwc.shape
        if c != 3 or h <= 0 or w <= 0:
            return None
        raw_bytes = hwc.numpy().tobytes()
    stride = w * 3
    rows = bytearray((stride + 1) * h)
    mv_src = memoryview(raw_bytes)
    for y in range(h):
        dst_off = y * (stride + 1)
        rows[dst_off] = 0  # PNG filter type None
        src_off = y * stride
        rows[dst_off + 1 : dst_off + 1 + stride] = mv_src[src_off : src_off + stride]
    compressed = zlib.compress(bytes(rows), level=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", compressed) + _png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class TelemetryStore:
    """Read-only snapshot ring buffer shared between brain_daemon and :8088 web monitor."""

    def __init__(
        self,
        d_h: int,
        *,
        history_len: int = 360,
        zh_trail_len: int = 180,
        image_interval_sec: float = 0.15,
        world_status_path: Optional[Path] = None,
        retina_mode: str = 'v1_prewired',
        ablation_amnesia: bool = False,
        device: str = 'cuda:0',
        dtype: str = 'float32',
    ) -> None:
        self._lock = threading.Lock()
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=history_len)
        self._zh_trail: Deque[List[float]] = collections.deque(maxlen=zh_trail_len)
        self._tick_timestamps: Deque[float] = collections.deque(maxlen=200)
        self._vocal_events: Deque[Dict[str, Any]] = collections.deque(maxlen=32)
        self._last_heard_set: Tuple[str, ...] = ()
        self._image_interval_sec = float(image_interval_sec)
        self._last_image_ts: float = 0.0
        self._last_dream_state: Optional[bool] = None
        self._world_status_path = world_status_path
        self._world_status_cache: Dict[str, Any] = {
            'target_tps': 20.0,
            'multiplier': 1.0,
            'mode': 'normal',
            'label': '1.0x (20 TPS)',
            'online_players': [],
            'human_online': False,
            'updated_at': 0.0,
        }
        self._world_status_read_ts: float = 0.0

        # Fixed deterministic random orthogonal 2D projection for z_H trajectory (zero external deps)
        with torch.no_grad():
            gen = torch.Generator(device='cpu')
            gen.manual_seed(20260701)
            mat = torch.randn(d_h, 2, generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(mat, mode='reduced')
            self._zh_proj: torch.Tensor = q.contiguous()  # [d_H, 2]

        self._meta: Dict[str, Any] = {
            'retina_mode': retina_mode,
            'ablation_amnesia': ablation_amnesia,
            'device': device,
            'dtype': dtype,
            'client_connected': False,
            'fovea_size': [192, 192],
            'periph_size': [128, 72],
            'render_resolution': '1280x720',
            'checkpoint_saves': 0,
            'last_checkpoint_tick': 0,
            'started_at': time.time(),
        }
        self._latest: Dict[str, Any] = {
            'tick': 0,
            'ts': time.time(),
            'sensory_present': False,
            'is_dreaming': True,
            'free_energy_ext': 0.0,
            'free_energy_intero': 0.0,
            'free_energy_hier': 0.0,
            'modulator_surprise': 0.0,
            'cortical_entropy': 0.0,
            'sparsity_l': 0.0,
            'sparsity_h': 0.0,
            'fast_weight_delta_l': 0.0,
            'fast_weight_delta_h': 0.0,
            'slow_weight_delta': 0.0,
            'max_weight_norm': 0.0,
            'dead_neurons_l': 0,
            'dead_neurons_h': 0,
            'step_ms': 0.0,
            'measured_tps': 0.0,
            'vis_richness': 0.0,
            'pitch_norm': 0.0,
            'yaw_spin_ema': 0.0,
            'hold_attack': 0.0,
            'hold_use': 0.0,
            'speak_gate': 0.0,
            'speak_word_id': -1,
            'speak_word': '',
            'heard_words': [],
            'in_water': 0.0,
            'air_level': 1.0,
            'motor': [0.0] * 8,
            'z_h_2d': [0.0, 0.0],
        }
        self._images: Dict[str, Optional[str]] = {
            'real_fovea': None,
            'real_periph': None,
            'dream_fovea': None,
            'dream_periph': None,
        }
        self._version: int = 0

    def set_client_connected(self, connected: bool) -> None:
        with self._lock:
            self._meta['client_connected'] = bool(connected)
            self._version += 1

    def record_checkpoint(self, tick: int) -> None:
        with self._lock:
            self._meta['checkpoint_saves'] += 1
            self._meta['last_checkpoint_tick'] = int(tick)
            self._version += 1

    def update_resolution(self, fovea_w: int, fovea_h: int, periph_w: int, periph_h: int) -> None:
        if fovea_w <= 0 or fovea_h <= 0:
            return
        est_h = int(round(fovea_h * (720.0 / 192.0)))
        est_w = int(round(est_h * (16.0 / 9.0)))
        with self._lock:
            self._meta['fovea_size'] = [int(fovea_w), int(fovea_h)]
            self._meta['periph_size'] = [int(periph_w), int(periph_h)]
            self._meta['render_resolution'] = f'{est_w}x{est_h} (fov {fovea_w}x{fovea_h}, per {periph_w}x{periph_h})'

    def needs_image_snapshot(self, is_dreaming: bool) -> bool:
        now = time.time()
        return (
            (now - self._last_image_ts >= self._image_interval_sec)
            or (self._last_dream_state != is_dreaming)
            or (self._images['dream_fovea'] is None)
        )

    @torch.no_grad()
    def record_step(
        self,
        telemetry: BrainTelemetry,
        cmd: MotorCommand,
        *,
        real_fovea: Optional[torch.Tensor] = None,
        real_periph: Optional[torch.Tensor] = None,
        dream_preview: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        audio_fft: Optional[torch.Tensor] = None,
        client_connected: bool = False,
    ) -> Dict[str, Any]:
        now = time.time()
        zh_2d: Optional[List[float]] = None
        if telemetry.z_h_snapshot is not None:
            zh_cpu = telemetry.z_h_snapshot.detach().to('cpu', dtype=torch.float32).reshape(-1)
            if zh_cpu.numel() == self._zh_proj.shape[0]:
                xy = zh_cpu @ self._zh_proj
                x_val = float(xy[0].item())
                y_val = float(xy[1].item())
                if math.isfinite(x_val) and math.isfinite(y_val):
                    zh_2d = [round(x_val, 5), round(y_val, 5)]

        need_images = (
            (now - self._last_image_ts >= self._image_interval_sec)
            or (self._last_dream_state != telemetry.is_dreaming)
            or (self._images['dream_fovea'] is None and dream_preview is not None)
        )
        encoded_images: Optional[Dict[str, Optional[str]]] = None
        if need_images:
            encoded_images = {
                'real_fovea': encode_rgb_chw_to_png_b64(real_fovea) if not telemetry.is_dreaming else None,
                'real_periph': encode_rgb_chw_to_png_b64(real_periph) if not telemetry.is_dreaming else None,
                'dream_fovea': encode_rgb_chw_to_png_b64(dream_preview[0]) if dream_preview is not None else None,
                'dream_periph': encode_rgb_chw_to_png_b64(dream_preview[1]) if dream_preview is not None else None,
            }
            self._last_image_ts = now
            self._last_dream_state = telemetry.is_dreaming

        with self._lock:
            self._tick_timestamps.append(now)
            measured_tps = 0.0
            if len(self._tick_timestamps) >= 2:
                dt = self._tick_timestamps[-1] - self._tick_timestamps[0]
                if dt > 1e-4:
                    measured_tps = (len(self._tick_timestamps) - 1) / dt

            point = {
                'tick': int(telemetry.tick),
                'ts': round(now, 3),
                'sensory_present': bool(telemetry.sensory_present),
                'is_dreaming': bool(telemetry.is_dreaming),
                'free_energy_ext': round(float(telemetry.free_energy_ext), 6),
                'free_energy_intero': round(float(telemetry.free_energy_intero), 6),
                'free_energy_hier': round(float(telemetry.free_energy_hier), 6),
                'modulator_surprise': round(float(telemetry.modulator_surprise), 6),
                'cortical_entropy': round(float(telemetry.cortical_entropy), 6),
                'sparsity_l': round(float(telemetry.sparsity_l), 6),
                'sparsity_h': round(float(telemetry.sparsity_h), 6),
                'fast_weight_delta_l': round(float(telemetry.fast_weight_delta_l), 6),
                'fast_weight_delta_h': round(float(telemetry.fast_weight_delta_h), 6),
                'slow_weight_delta': round(float(telemetry.slow_weight_delta), 6),
                'max_weight_norm': round(float(telemetry.max_weight_norm), 5),
                'dead_neurons_l': int(telemetry.dead_neurons_l),
                'dead_neurons_h': int(telemetry.dead_neurons_h),
                'step_ms': round(float(telemetry.step_ms), 4),
                'measured_tps': round(float(measured_tps), 2),
                'vis_richness': round(float(telemetry.vis_richness), 6),
                'pitch_norm': round(float(telemetry.pitch_norm), 5),
                'yaw_spin_ema': round(float(telemetry.yaw_spin_ema), 5),
                'hold_attack': round(float(telemetry.hold_attack), 5),
                'hold_use': round(float(telemetry.hold_use), 5),
                'speak_gate': round(float(telemetry.speak_gate), 5),
                'speak_word_id': int(telemetry.speak_word_id),
                'speak_word': word_id_to_text(int(telemetry.speak_word_id)) or '',
                'heard_words': decode_active_audio_words(audio_fft, threshold=0.35),
                'in_water': round(float(telemetry.in_water), 3),
                'air_level': round(float(telemetry.air_level), 4),
                'motor': [
                    round(float(cmd.d_yaw), 4),
                    round(float(cmd.d_pitch), 4),
                    round(float(cmd.move_fb), 4),
                    round(float(cmd.move_lr), 4),
                    round(float(cmd.jump), 4),
                    round(float(cmd.sneak), 4),
                    round(float(cmd.attack), 4),
                    round(float(cmd.use), 4),
                ],
                'z_h_2d': zh_2d if zh_2d is not None else self._latest.get('z_h_2d', [0.0, 0.0]),
            }
            self._latest = point
            self._history.append(point)
            if zh_2d is not None:
                self._zh_trail.append(zh_2d)
            heard_tuple = tuple(point['heard_words'])
            if heard_tuple and heard_tuple != self._last_heard_set:
                self._vocal_events.append({
                    'ts': point['ts'],
                    'tick': point['tick'],
                    'role': 'heard',
                    'text': ' '.join(heard_tuple),
                    'gate': point['speak_gate'],
                })
            self._last_heard_set = heard_tuple
            if point['speak_word']:
                self._vocal_events.append({
                    'ts': point['ts'],
                    'tick': point['tick'],
                    'role': 'spoken',
                    'text': point['speak_word'],
                    'word_id': point['speak_word_id'],
                    'gate': point['speak_gate'],
                })
            self._meta['client_connected'] = bool(client_connected)
            if encoded_images is not None:
                for k, v in encoded_images.items():
                    if v is not None or telemetry.is_dreaming:
                        self._images[k] = v
            self._version += 1
            return point

    def _read_world_status(self) -> Dict[str, Any]:
        now = time.time()
        if self._world_status_path is None:
            return dict(self._world_status_cache)
        if now - self._world_status_read_ts < 0.5:
            return dict(self._world_status_cache)
        self._world_status_read_ts = now
        try:
            if self._world_status_path.exists():
                raw = json.loads(self._world_status_path.read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    self._world_status_cache.update(raw)
        except Exception:
            pass
        return dict(self._world_status_cache)

    def snapshot(self, *, include_history: bool = True, include_images: bool = True) -> Dict[str, Any]:
        world = self._read_world_status()
        with self._lock:
            out: Dict[str, Any] = {
                'version': self._version,
                'readonly': True,
                'meta': dict(self._meta),
                'world_speed': world,
                'latest': dict(self._latest),
                'zh_trail': list(self._zh_trail),
                'vocal_events': list(self._vocal_events),
            }
            if include_history:
                out['history'] = list(self._history)
            if include_images:
                out['images'] = dict(self._images)
            return out
