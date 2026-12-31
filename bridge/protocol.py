"""Binary nerve-trunk protocol between Minecraft 1.21.1 LivingBodyMod and LivingBrain.

Header carries dynamic resolution fields (fovea_w, fovea_h, periph_w, periph_h)
so upgrading render resolution (e.g. 640x360 -> 1280x720 -> 1920x1080) works
seamlessly without changing the wire protocol or resetting brain weights.
"""

from __future__ import annotations

import struct
from typing import Tuple
import torch

from contracts.io_contract import MotorCommand, SensoryPacket

MAGIC_SENSORY = b"LBS1"
MAGIC_MOTOR = b"LBM1"
MAGIC_MOTOR_V2 = b"LBM2"

FLAG_SENSORY_PRESENT = 1
FLAG_SUPPORTS_LBM2 = 2

# Header: magic(4s), tick_id(Q), flags(B), audio_dim(H), proprio_dim(H), intero_dim(H),
#         fovea_w(H), fovea_h(H), periph_w(H), periph_h(H)
_SENSORY_HEADER = struct.Struct("<4sQBHHHHHHH")
_MOTOR_STRUCT = struct.Struct("<4sQ8f")          # LBM1: 44 bytes
_MOTOR_V2_STRUCT = struct.Struct("<4sQ8fhfH")    # LBM2: 52 bytes (+ speak_word_id, speak_gate, reserved)


def encode_sensory_packet(packet: SensoryPacket) -> bytes:
    """Serialize a SensoryPacket with dynamic resolution header to raw bytes."""
    flags = (FLAG_SENSORY_PRESENT if packet.sensory_present else 0) | (
        FLAG_SUPPORTS_LBM2 if packet.supports_lbm2 else 0
    )

    def _to_u8_chw(t: torch.Tensor | None) -> Tuple[int, int, bytes]:
        if t is None:
            return 0, 0, b""
        arr = t.detach().to("cpu")
        if arr.dtype != torch.uint8:
            arr = arr.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        arr = arr.contiguous()
        _, h, w = arr.shape
        return w, h, arr.numpy().tobytes()

    def _to_i8_chw(t: torch.Tensor | None) -> bytes:
        if t is None:
            return b""
        arr = t.detach().to("cpu")
        if arr.dtype != torch.int8:
            arr = arr.clamp(-1.0, 1.0).mul(127.0).round().to(torch.int8)
        return arr.contiguous().numpy().tobytes()

    fovea_w, fovea_h, fovea_bytes = _to_u8_chw(packet.vision_fovea)
    periph_w, periph_h, periph_bytes = _to_u8_chw(packet.vision_periph)
    delta_bytes = _to_i8_chw(packet.vision_delta) if periph_w > 0 else b""
    if periph_w > 0 and not delta_bytes:
        delta_bytes = bytes(periph_w * periph_h)

    audio_t = packet.audio_fft.detach().to("cpu", dtype=torch.float16).contiguous() if packet.audio_fft is not None else torch.empty(0, dtype=torch.float16)
    proprio_t = packet.proprio.detach().to("cpu", dtype=torch.float32).contiguous() if packet.proprio is not None else torch.empty(0, dtype=torch.float32)
    intero_t = packet.intero.detach().to("cpu", dtype=torch.float32).contiguous() if packet.intero is not None else torch.empty(0, dtype=torch.float32)

    header = _SENSORY_HEADER.pack(
        MAGIC_SENSORY,
        int(packet.tick_id),
        flags,
        audio_t.numel(),
        proprio_t.numel(),
        intero_t.numel(),
        fovea_w,
        fovea_h,
        periph_w,
        periph_h,
    )
    return b"".join([
        header,
        fovea_bytes,
        periph_bytes,
        delta_bytes,
        audio_t.numpy().tobytes(),
        proprio_t.numpy().tobytes(),
        intero_t.numpy().tobytes(),
    ])


def decode_sensory_packet(payload: bytes, device: str | torch.device = "cpu") -> SensoryPacket:
    """Deserialize raw bytes from LivingBodyMod into a SensoryPacket."""
    if len(payload) < _SENSORY_HEADER.size:
        raise ValueError("Sensory payload shorter than header")
    (
        magic,
        tick_id,
        flags,
        audio_dim,
        proprio_dim,
        intero_dim,
        fovea_w,
        fovea_h,
        periph_w,
        periph_h,
    ) = _SENSORY_HEADER.unpack_from(payload, 0)
    if magic != MAGIC_SENSORY:
        raise ValueError(f"Invalid sensory magic: {magic!r}")

    offset = _SENSORY_HEADER.size
    mv = memoryview(payload)

    def _take(nbytes: int) -> bytearray:
        nonlocal offset
        if offset + nbytes > len(payload):
            raise ValueError("Truncated sensory payload")
        chunk = bytearray(mv[offset : offset + nbytes])
        offset += nbytes
        return chunk

    vision_fovea = None
    if fovea_w > 0 and fovea_h > 0:
        n = 3 * fovea_h * fovea_w
        vision_fovea = (
            torch.frombuffer(_take(n), dtype=torch.uint8)
            .view(3, fovea_h, fovea_w)
            .to(device=device, dtype=torch.float32)
            .div_(255.0)
        )

    vision_periph = None
    vision_delta = None
    if periph_w > 0 and periph_h > 0:
        n_p = 3 * periph_h * periph_w
        vision_periph = (
            torch.frombuffer(_take(n_p), dtype=torch.uint8)
            .view(3, periph_h, periph_w)
            .to(device=device, dtype=torch.float32)
            .div_(255.0)
        )
        n_d = periph_h * periph_w
        vision_delta = (
            torch.frombuffer(_take(n_d), dtype=torch.int8)
            .view(1, periph_h, periph_w)
            .to(device=device, dtype=torch.float32)
            .div_(127.0)
        )

    audio_fft = None
    if audio_dim > 0:
        audio_fft = (
            torch.frombuffer(_take(audio_dim * 2), dtype=torch.float16)
            .to(device=device, dtype=torch.float32)
        )

    proprio = None
    if proprio_dim > 0:
        proprio = (
            torch.frombuffer(_take(proprio_dim * 4), dtype=torch.float32)
            .to(device=device)
        )

    intero = None
    if intero_dim > 0:
        intero = (
            torch.frombuffer(_take(intero_dim * 4), dtype=torch.float32)
            .to(device=device)
        )

    return SensoryPacket(
        sensory_present=bool(flags & FLAG_SENSORY_PRESENT),
        vision_fovea=vision_fovea,
        vision_periph=vision_periph,
        vision_delta=vision_delta,
        audio_fft=audio_fft,
        proprio=proprio,
        intero=intero,
        tick_id=tick_id,
        supports_lbm2=bool(flags & FLAG_SUPPORTS_LBM2),
    )


def encode_motor_command(cmd: MotorCommand, tick_id: int = 0, *, version: int = 1) -> bytes:
    """Serialize MotorCommand to LBM1 (44B, default for backward compat) or LBM2 (52B, with vocal mouth)."""
    if version == 2:
        return encode_motor_command_v2(cmd, tick_id=tick_id)
    if version != 1:
        raise ValueError(f"Unsupported motor protocol version: {version!r}")
    return _MOTOR_STRUCT.pack(
        MAGIC_MOTOR,
        int(tick_id),
        float(cmd.d_yaw),
        float(cmd.d_pitch),
        float(cmd.move_fb),
        float(cmd.move_lr),
        float(cmd.jump),
        float(cmd.sneak),
        float(cmd.attack),
        float(cmd.use),
    )


def encode_motor_command_v2(cmd: MotorCommand, tick_id: int = 0) -> bytes:
    """Serialize an 8-DOF MotorCommand + vocal output to LBM2 (52 bytes: <4sQ8fhfH)."""
    word_id = max(-32768, min(32767, int(cmd.speak_word_id)))
    return _MOTOR_V2_STRUCT.pack(
        MAGIC_MOTOR_V2,
        int(tick_id),
        float(cmd.d_yaw),
        float(cmd.d_pitch),
        float(cmd.move_fb),
        float(cmd.move_lr),
        float(cmd.jump),
        float(cmd.sneak),
        float(cmd.attack),
        float(cmd.use),
        word_id,
        float(cmd.speak_gate),
        0,
    )


def decode_motor_command(payload: bytes) -> Tuple[int, MotorCommand]:
    """Deserialize LBM1 (44B) or LBM2 (52B) motor bytes into `(tick_id, MotorCommand)`."""
    if len(payload) < 4:
        raise ValueError("Motor payload shorter than magic")
    magic = payload[:4]
    if magic == MAGIC_MOTOR:
        if len(payload) < _MOTOR_STRUCT.size:
            raise ValueError("LBM1 motor payload shorter than 44 bytes")
        _, tick_id, *vals = _MOTOR_STRUCT.unpack_from(payload, 0)
        return tick_id, MotorCommand(*vals)
    if magic == MAGIC_MOTOR_V2:
        if len(payload) < _MOTOR_V2_STRUCT.size:
            raise ValueError("LBM2 motor payload shorter than 52 bytes")
        _, tick_id, *rest = _MOTOR_V2_STRUCT.unpack_from(payload, 0)
        muscles = rest[:8]
        speak_word_id = int(rest[8])
        speak_gate = float(rest[9])
        return tick_id, MotorCommand(*muscles, speak_word_id=speak_word_id, speak_gate=speak_gate)
    raise ValueError(f"Invalid motor magic: {magic!r}")
