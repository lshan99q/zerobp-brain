"""Bridge protocols for Minecraft 1.21.1 LivingBodyMod."""

from .protocol import (
    FLAG_SENSORY_PRESENT,
    FLAG_SUPPORTS_LBM2,
    MAGIC_MOTOR,
    MAGIC_MOTOR_V2,
    MAGIC_SENSORY,
    decode_motor_command,
    decode_sensory_packet,
    encode_motor_command,
    encode_motor_command_v2,
    encode_sensory_packet,
)

__all__ = [
    "MAGIC_SENSORY",
    "MAGIC_MOTOR",
    "MAGIC_MOTOR_V2",
    "FLAG_SENSORY_PRESENT",
    "FLAG_SUPPORTS_LBM2",
    "encode_sensory_packet",
    "decode_sensory_packet",
    "encode_motor_command",
    "encode_motor_command_v2",
    "decode_motor_command",
]
