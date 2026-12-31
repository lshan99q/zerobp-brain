"""Biological sensory, motor, and read-only EEG telemetry contracts.

All tensors are purely continuous raw biological signals — no semantic world
cheats (e.g. block IDs, coordinates, entity JSON) are permitted here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import torch


@dataclass
class SensoryPacket:
    """One biological tick (20Hz in Minecraft) of raw sensory input.

    Vision can be provided in one of three ways:
      1. Full raw RGB frame (`frame_rgb`: [3, H, W] float in [0, 1] or uint8 [0, 255])
         — `RetinaV1` automatically crops the center fovea, resizes periphery,
         and computes temporal frame delta.
      2. Pre-split `(vision_fovea, vision_periph, vision_delta)` tensors from
         `LivingBodyMod` (default 720p -> fovea [3, 192, 192], periph [3, 128, 72]).
      3. Direct continuous latent vector (`direct_sensory`: [D_in]) for WP-1
         synthetic stream verification without changing brain dynamics.

    Set `sensory_present=False` to simulate darkness / sensory deprivation /
    disconnect so the brain enters spontaneous dreaming & slow consolidation.
    """

    sensory_present: bool = True
    frame_rgb: Optional[torch.Tensor] = None
    vision_fovea: Optional[torch.Tensor] = None
    vision_periph: Optional[torch.Tensor] = None
    vision_delta: Optional[torch.Tensor] = None
    audio_fft: Optional[torch.Tensor] = None       # [D_audio]
    proprio: Optional[torch.Tensor] = None         # [D_proprio]
    intero: Optional[torch.Tensor] = None          # [D_intero] in [0, 1]
    direct_sensory: Optional[torch.Tensor] = None  # [D_in] for synthetic stream tests
    tick_id: int = 0
    supports_lbm2: bool = False                    # LBS1 flag bit 1: client accepts LBM2 vocal packets


@dataclass
class MotorCommand:
    """Raw continuous muscle output (8-DOF) for Minecraft 1.21.1 LivingBodyMod.

    Values are damped biological motor intents, never high-level macro commands.
    """

    d_yaw: float = 0.0        # [-1, 1] horizontal camera velocity
    d_pitch: float = 0.0      # [-1, 1] vertical camera velocity
    move_fb: float = 0.0      # [-1, 1] forward/backward drive
    move_lr: float = 0.0      # [-1, 1] strafe left/right drive
    jump: float = 0.0         # [0, 1] jump trigger probability
    sneak: float = 0.0        # [0, 1] sneak trigger probability
    attack: float = 0.0       # [0, 1] primary hand (mine/hit)
    use: float = 0.0          # [0, 1] secondary hand (eat/use/place)
    speak_word_id: int = -1   # [-1=silence, 0..31=proto-language word ID]
    speak_gate: float = 0.0   # [0, 1] vocal cortex speaking gate tension

    def to_tensor(self, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.tensor(
            [
                self.d_yaw,
                self.d_pitch,
                self.move_fb,
                self.move_lr,
                self.jump,
                self.sneak,
                self.attack,
                self.use,
            ],
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_tensor(cls, vec: torch.Tensor) -> "MotorCommand":
        vals = vec.detach().to("cpu", dtype=torch.float32).tolist()
        return cls(
            d_yaw=float(vals[0]),
            d_pitch=float(vals[1]),
            move_fb=float(vals[2]),
            move_lr=float(vals[3]),
            jump=float(vals[4]),
            sneak=float(vals[5]),
            attack=float(vals[6]),
            use=float(vals[7]),
        )


@dataclass
class BrainTelemetry:
    """Read-only EEG & dream microscope snapshot (strictly passive observer)."""

    tick: int
    sensory_present: bool
    free_energy_ext: float
    free_energy_intero: float
    free_energy_hier: float
    modulator_surprise: float
    cortical_entropy: float
    sparsity_l: float
    sparsity_h: float
    fast_weight_delta_l: float
    fast_weight_delta_h: float
    slow_weight_delta: float
    max_weight_norm: float
    dead_neurons_l: int
    dead_neurons_h: int
    step_ms: float
    is_dreaming: bool
    vis_richness: float = 0.0
    pitch_norm: float = 0.0
    yaw_spin_ema: float = 0.0
    hold_attack: float = 0.0
    hold_use: float = 0.0
    speak_gate: float = 0.0
    speak_word_id: int = -1
    in_water: float = 0.0
    air_level: float = 1.0
    predicted_sensory: Optional[torch.Tensor] = field(default=None, repr=False)
    z_h_snapshot: Optional[torch.Tensor] = field(default=None, repr=False)
