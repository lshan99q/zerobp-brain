"""Active Inference Motor Cortex (3-factor local plasticity, zero external RL).

Drives raw 8-DOF Minecraft muscle commands directly from cortical state `[z_L, z_H]`
with physical low-pass damping (no frantic twitching) and updates motor synapses
using purely intrinsic biological drives:
  - Interoceptive pain reduction (-delta F_intero)
  - Learning progress curiosity (+beta_curiosity * IG)
  - Metabolic action cost (-lambda_action * ||a||^2)
"""

from __future__ import annotations

import math
import torch

from brain.config import BrainConfig
from brain.homeostasis import normalize_rows_
from contracts.io_contract import MotorCommand


class ActiveInferenceMotor:
    """Zero-backprop damped muscle controller driven by free energy & curiosity."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        self.in_dim = cfg.d_L + cfg.d_H
        self.out_dim = cfg.motor_dim

        gen = torch.Generator(device="cpu")
        gen.manual_seed(cfg.seed + 77)
        self._noise_gen = torch.Generator(device=self.device)
        self._noise_gen.manual_seed(cfg.seed + 2027)

        self.W_motor = (
            torch.randn((self.in_dim, self.out_dim), generator=gen, dtype=torch.float32)
            * (0.25 / math.sqrt(self.in_dim))
        ).to(device=self.device, dtype=self.dtype)
        self.e_motor = torch.zeros_like(self.W_motor)
        self.motor_state = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)

        self._prev_fe_intero: float | None = None
        self._prev_fe_ext: float | None = None

    @torch.no_grad()
    def step(
        self,
        z_L: torch.Tensor,
        z_H: torch.Tensor,
        modulator: float,
        fe_intero: float,
        fe_ext: float,
        is_dreaming: bool,
    ) -> MotorCommand:
        """Update motor synapses via 3-factor intrinsic drive and emit damped muscles."""
        cfg = self.cfg
        z_cat = torch.cat([z_L, z_H], dim=0)

        # 1) Apply 3-factor update to previous action eligibility trace
        if (
            cfg.plasticity_enabled
            and not is_dreaming
            and self._prev_fe_intero is not None
            and self._prev_fe_ext is not None
        ):
            pain_relief = self._prev_fe_intero - fe_intero
            learning_progress = max(-0.5, min(0.5, self._prev_fe_ext - fe_ext))
            metabolic_cost = cfg.lambda_action_cost * float((self.motor_state ** 2).mean().item())
            intrinsic_signal = max(
                -1.0,
                min(1.0, pain_relief + cfg.beta_curiosity * learning_progress - metabolic_cost),
            )
            if abs(intrinsic_signal) > 1e-5:
                self.W_motor.add_(self.e_motor, alpha=cfg.eta_motor * intrinsic_signal)
                normalize_rows_(self.W_motor.T, cfg.max_weight_norm)

        self._prev_fe_intero = fe_intero
        self._prev_fe_ext = fe_ext

        # 2) Compute damped motor command (quiet motor atonia during dreaming)
        if is_dreaming:
            self.motor_state.mul_(0.7)
            return MotorCommand.from_tensor(self.motor_state)

        mean_drive = torch.matmul(z_cat, self.W_motor)
        explore_scale = cfg.motor_explore_std * (0.25 + 0.75 * modulator)
        noise = (
            torch.randn(self.out_dim, generator=self._noise_gen, device=self.device, dtype=self.dtype)
            * explore_scale
        )
        raw_act = mean_drive + noise

        # First 4 DOFs are signed [-1, 1] (d_yaw, d_pitch, move_fb, move_lr)
        # Last 4 DOFs are probabilities [0, 1] (jump, sneak, attack, use)
        target = torch.empty_like(raw_act)
        target[:4] = torch.tanh(raw_act[:4])
        target[4:] = torch.sigmoid(raw_act[4:] - 1.2)  # mild resting bias against constant clicking

        # Physical muscle low-pass filter
        self.motor_state.mul_(1.0 - cfg.motor_damping).add_(target, alpha=cfg.motor_damping)

        # Update local motor eligibility trace (normalized by cortical norm)
        z_norm = float((z_cat * z_cat).sum().item()) + 1.0
        self.e_motor.mul_(cfg.trace_decay).add_(torch.outer(z_cat, noise), alpha=1.0 / z_norm)

        return MotorCommand.from_tensor(self.motor_state)

    def state_dict(self) -> dict:
        return {
            "W_motor": self.W_motor.clone(),
            "e_motor": self.e_motor.clone(),
            "motor_state": self.motor_state.clone(),
            "prev_fe_intero": self._prev_fe_intero,
            "prev_fe_ext": self._prev_fe_ext,
        }

    def load_state_dict(self, state: dict) -> None:
        self.W_motor.copy_(state["W_motor"])
        self.e_motor.copy_(state["e_motor"])
        self.motor_state.copy_(state["motor_state"])
        self._prev_fe_intero = state["prev_fe_intero"]
        self._prev_fe_ext = state["prev_fe_ext"]
