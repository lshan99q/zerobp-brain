"""LivingBrain: unified zero-backprop, O(1)-memory, continuously thinking micro-brain."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple
import torch

from brain.active_motor import ActiveInferenceMotor
from brain.config import BrainConfig
from brain.hierarchy_pc import DualTimescalePCHierarchy
from brain.retina import RetinaV1
from contracts.io_contract import BrainTelemetry, MotorCommand, SensoryPacket


class LivingBrain:
    """Self-driving pure-neural brain decoupled from any specific world or tool.

    Entire runtime operates strictly under `@torch.no_grad()` with O(1) memory.
    """

    def __init__(self, cfg: Optional[BrainConfig] = None) -> None:
        self.cfg = cfg or BrainConfig()
        self.device = self.cfg.torch_device
        self.dtype = self.cfg.torch_dtype

        self.retina = None if self.cfg.direct_sensory_dim is not None else RetinaV1(self.cfg)
        self.hierarchy = DualTimescalePCHierarchy(self.cfg)
        self.motor = ActiveInferenceMotor(self.cfg)

    def _assemble_sensory(self, packet: SensoryPacket) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Convert raw biological SensoryPacket into fixed-dim sensory & intero tensors."""
        if packet.intero is not None:
            intero = packet.intero.to(device=self.device, dtype=self.dtype).reshape(-1)
            if intero.numel() != self.cfg.d_intero:
                raise ValueError(f"Expected intero dim {self.cfg.d_intero}, got {intero.numel()}")
        else:
            intero = torch.tensor(self.cfg.intero_setpoint, device=self.device, dtype=self.dtype)

        if not packet.sensory_present:
            return None, intero

        if self.cfg.direct_sensory_dim is not None:
            if packet.direct_sensory is None:
                raise ValueError("BrainConfig.direct_sensory_dim is set; packet.direct_sensory is required.")
            x = packet.direct_sensory.to(device=self.device, dtype=self.dtype).reshape(-1)
            if x.numel() != self.cfg.direct_sensory_dim:
                raise ValueError(
                    f"Expected direct_sensory dim {self.cfg.direct_sensory_dim}, got {x.numel()}"
                )
            return x, intero

        assert self.retina is not None
        vis = self.retina.encode(packet)
        audio = (
            packet.audio_fft.to(device=self.device, dtype=self.dtype).reshape(-1)
            if packet.audio_fft is not None
            else torch.zeros(self.cfg.d_audio, device=self.device, dtype=self.dtype)
        )
        proprio = (
            packet.proprio.to(device=self.device, dtype=self.dtype).reshape(-1)
            if packet.proprio is not None
            else torch.zeros(self.cfg.d_proprio, device=self.device, dtype=self.dtype)
        )
        x = torch.cat([vis, audio, proprio, intero], dim=0)
        return x, intero

    @torch.no_grad()
    def step(
        self,
        packet: SensoryPacket,
        return_snapshots: bool = False,
    ) -> Tuple[MotorCommand, BrainTelemetry]:
        """Advance the living brain by one biological tick (zero backprop, O(1) memory)."""
        t0 = time.perf_counter()
        x_sens, intero = self._assemble_sensory(packet)

        metrics = self.hierarchy.step(
            x_sens=x_sens,
            intero=intero,
            sensory_present=packet.sensory_present,
        )
        cmd = self.motor.step(
            z_L=self.hierarchy.z_L,
            z_H=self.hierarchy.z_H,
            modulator=metrics.modulator,
            fe_intero=metrics.fe_intero,
            fe_ext=metrics.fe_ext,
            is_dreaming=metrics.is_dreaming,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        telemetry = BrainTelemetry(
            tick=self.hierarchy.tick,
            sensory_present=packet.sensory_present,
            free_energy_ext=metrics.fe_ext,
            free_energy_intero=metrics.fe_intero,
            free_energy_hier=metrics.fe_hier,
            modulator_surprise=metrics.modulator,
            cortical_entropy=metrics.cortical_entropy,
            sparsity_l=self.hierarchy.cortex_L.homeostasis.active_sparsity,
            sparsity_h=self.hierarchy.cortex_H.homeostasis.active_sparsity,
            fast_weight_delta_l=metrics.fast_delta_l,
            fast_weight_delta_h=metrics.fast_delta_h,
            slow_weight_delta=metrics.slow_delta,
            max_weight_norm=self.hierarchy.max_weight_norm(),
            dead_neurons_l=self.hierarchy.cortex_L.homeostasis.dead_neuron_count(),
            dead_neurons_h=self.hierarchy.cortex_H.homeostasis.dead_neuron_count(),
            step_ms=dt_ms,
            is_dreaming=metrics.is_dreaming,
            predicted_sensory=metrics.predicted_sensory.detach().clone() if return_snapshots else None,
            z_h_snapshot=self.hierarchy.z_H.detach().clone() if return_snapshots else None,
        )
        return cmd, telemetry

    @torch.no_grad()
    def decode_dream_preview(self, telemetry: BrainTelemetry) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Decode fovea & periphery RGB dream preview from a telemetry snapshot."""
        if self.retina is None or telemetry.predicted_sensory is None:
            return None
        return self.retina.decode_dream_rgb(telemetry.predicted_sensory[: self.cfg.d_vis])

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist complete living state (slow weights, fast weights, homeostasis, tick)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.__dict__,
                "hierarchy": self.hierarchy.state_dict(),
                "motor": self.motor.state_dict(),
            },
            p,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore complete living state without resetting memory."""
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.hierarchy.load_state_dict(payload["hierarchy"])
        self.motor.load_state_dict(payload["motor"])
