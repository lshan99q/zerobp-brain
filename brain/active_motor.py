"""Zero-BP Active Inference Motor Cortex (pure intrinsic drive + biological comfort/balance).

Outputs damped raw 8-DOF biological muscle commands driven solely by:
  - Interoceptive homeostatic relief (health, hunger, air, light)
  - Biological neck comfort proprioception (discomfort when staring straight up/down + gentle horizon balance)
  - Goldilocks epistemic curiosity (rewards learning progress only on visually rich fields; mild boredom on blank sky/walls)
  - Vestibular dizziness penalty (discourages sustained unidirectional spinning)
  - Metabolic energy regularization (slightly higher cost + mild regression on camera DOFs)
Zero external scripts, zero reward shaping on game semantics, zero backpropagation, zero hot-path GPU sync.
"""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn.functional as F

from brain.config import BrainConfig
from brain.homeostasis import normalize_rows_t_
from contracts.io_contract import MotorCommand


class ActiveInferenceMotor:
    """3-factor local eligibility-trace motor policy producing 8-DOF raw muscles."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        self.in_dim = cfg.d_L + cfg.d_H
        self.out_dim = cfg.motor_dim

        gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 77)
        self._noise_gen = torch.Generator(device=self.device).manual_seed(cfg.seed + 777)

        self.W_motor = (
            torch.randn((self.in_dim, self.out_dim), generator=gen, dtype=torch.float32)
            * (0.25 / math.sqrt(self.in_dim))
        ).to(device=self.device, dtype=self.dtype)
        self.e_motor = torch.zeros_like(self.W_motor)
        self.motor_state = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)

        # Pure GPU scalar states (zero .item() in hot path)
        self._has_prev: bool = False
        self._prev_fe_intero_eff = torch.zeros((), device=self.device, dtype=self.dtype)
        self._prev_fe_ext = torch.zeros((), device=self.device, dtype=self.dtype)
        self.yaw_spin_ema_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self._zero_scalar = torch.zeros((), device=self.device, dtype=self.dtype)
        self._neck_mask = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        if self.out_dim > 1:
            self._neck_mask[1] = 1.0

    @property
    def yaw_spin_ema(self) -> float:
        return float(self.yaw_spin_ema_t.item())

    def _as_scalar_t(self, val: torch.Tensor | float | None) -> torch.Tensor:
        if val is None:
            return self._zero_scalar
        if isinstance(val, torch.Tensor):
            return val.to(device=self.device, dtype=self.dtype).reshape(())
        return torch.tensor(float(val), device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def step_tensors(
        self,
        z_L: torch.Tensor,
        z_H: torch.Tensor,
        modulator: torch.Tensor | float,
        fe_intero: torch.Tensor | float,
        fe_ext: torch.Tensor | float,
        is_dreaming: bool,
        pitch_norm: torch.Tensor | float | None = None,
        vis_richness: torch.Tensor | float | None = None,
        has_vision: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync 3-factor motor step returning (motor_state, fe_intero_eff, yaw_spin_ema)."""
        cfg = self.cfg
        mod_t = self._as_scalar_t(modulator)
        fe_int_t = self._as_scalar_t(fe_intero)
        fe_ext_t = self._as_scalar_t(fe_ext)
        pitch_t = self._as_scalar_t(pitch_norm).clamp(-1.0, 1.0)
        rich_t = self._as_scalar_t(vis_richness)

        # Compute biological effective interoceptive discomfort (pure GPU)
        if not is_dreaming:
            # 1) Neck comfort proprioception: quadratic strain, steeper beyond |pitch_norm| > 0.35 (~32 deg)
            neck_excess = F.relu(pitch_t.abs() - cfg.neck_comfort_threshold)
            neck_strain = pitch_t * pitch_t + 2.0 * (neck_excess * neck_excess)

            # 2) Vestibular dizziness from sustained unidirectional yaw spin
            dizzy_cost = self.yaw_spin_ema_t * self.yaw_spin_ema_t

            # 3) Sensory boredom discomfort when staring at blank blue sky / blank wall (vis_richness < 0.06)
            if has_vision:
                bore_denom = max(1e-4, cfg.vis_richness_bore)
                boredom_discomfort = cfg.boredom_penalty_weight * (F.relu(cfg.vis_richness_bore - rich_t) / bore_denom)
            else:
                boredom_discomfort = self._zero_scalar

            fe_intero_eff = (
                fe_int_t
                + cfg.neck_strain_weight * neck_strain
                + cfg.vestibular_dizzy_weight * dizzy_cost
                + boredom_discomfort
            )
        else:
            fe_intero_eff = fe_int_t

        z_cat = torch.cat([z_L, z_H], dim=0)

        # 1) Apply 3-factor update to previous action eligibility trace (zero CPU sync)
        if cfg.plasticity_enabled and not is_dreaming and self._has_prev:
            pain_relief = self._prev_fe_intero_eff - fe_intero_eff
            raw_lp = (self._prev_fe_ext - fe_ext_t).clamp(-0.5, 0.5)
            if has_vision:
                # Goldilocks curiosity: only reward positive learning progress when vis_richness >= 0.08
                span = max(1e-4, cfg.vis_richness_good - cfg.vis_richness_bore)
                curiosity_gate = ((rich_t - cfg.vis_richness_bore) / span).clamp(0.0, 1.0)
                learning_progress = torch.where(raw_lp > 0.0, raw_lp * curiosity_gate, raw_lp)
            else:
                learning_progress = raw_lp

            # Higher metabolic energy cost on camera channels (d_yaw, d_pitch) vs locomotion
            cam_energy = (self.motor_state[:2] ** 2).mean() * cfg.camera_cost_multiplier
            body_energy = (self.motor_state[2:] ** 2).mean()
            metabolic_cost = cfg.lambda_action_cost * (0.25 * cam_energy + 0.75 * body_energy)

            intrinsic_signal = (
                pain_relief + cfg.beta_curiosity * learning_progress - metabolic_cost
            ).clamp(-1.0, 1.0)
            active_sig = (intrinsic_signal.abs() > 1e-5).to(self.dtype)
            self.W_motor.add_(self.e_motor * (cfg.eta_motor * intrinsic_signal * active_sig))
            # Subtle regression on camera columns prevents permanent unidirectional bias lock-in
            self.W_motor[:, :2].mul_(cfg.camera_weight_decay)
            normalize_rows_t_(self.W_motor.T, cfg.max_weight_norm)

        self._prev_fe_intero_eff.copy_(fe_intero_eff)
        self._prev_fe_ext.copy_(fe_ext_t)
        self._has_prev = True

        # 2) Compute damped motor command (quiet motor atonia during dreaming)
        if is_dreaming:
            self.motor_state.mul_(0.7)
            self.yaw_spin_ema_t.mul_(0.9)
            return self.motor_state, fe_intero_eff, self.yaw_spin_ema_t

        mean_drive = torch.matmul(z_cat, self.W_motor)
        explore_scale = cfg.motor_explore_std * (0.25 + 0.75 * mod_t)
        noise = (
            torch.randn(self.out_dim, generator=self._noise_gen, device=self.device, dtype=self.dtype)
            * explore_scale
        )
        # Gentle biological neck-muscle horizon recentering (-0.08 * pitch_norm + soft elastic stretch beyond +/-32 deg)
        neck_pull = cfg.neck_recenter_gain * pitch_t + 0.18 * torch.sign(pitch_t) * F.relu(pitch_t.abs() - cfg.neck_comfort_threshold)
        raw_act = mean_drive + noise - neck_pull * self._neck_mask

        # First 4 DOFs are signed [-1, 1] (d_yaw, d_pitch, move_fb, move_lr)
        # Last 4 DOFs are probabilities [0, 1] (jump, sneak, attack, use)
        target = torch.empty_like(raw_act)
        target[:4] = torch.tanh(raw_act[:4])
        target[4:] = torch.sigmoid(raw_act[4:] - 1.2)  # mild resting bias against constant clicking

        # Physical muscle low-pass filter
        self.motor_state.mul_(1.0 - cfg.motor_damping).add_(target, alpha=cfg.motor_damping)

        # Update vestibular sliding-average yaw angular velocity
        self.yaw_spin_ema_t.mul_(1.0 - cfg.yaw_spin_ema_alpha).add_(
            self.motor_state[0], alpha=cfg.yaw_spin_ema_alpha
        )

        # Update local motor eligibility trace (normalized by cortical norm, zero CPU sync)
        z_norm = (z_cat * z_cat).sum() + 1.0
        self.e_motor.mul_(cfg.trace_decay).add_(torch.outer(z_cat, noise) / z_norm)

        return self.motor_state, fe_intero_eff, self.yaw_spin_ema_t

    @torch.no_grad()
    def step(
        self,
        z_L: torch.Tensor,
        z_H: torch.Tensor,
        modulator: torch.Tensor | float,
        fe_intero: torch.Tensor | float,
        fe_ext: torch.Tensor | float,
        is_dreaming: bool,
        pitch_norm: torch.Tensor | float | None = None,
        vis_richness: torch.Tensor | float | None = None,
        has_vision: bool = False,
    ) -> MotorCommand:
        """Update motor synapses via 3-factor intrinsic drive and emit damped muscles."""
        motor_vec, _, _ = self.step_tensors(
            z_L=z_L,
            z_H=z_H,
            modulator=modulator,
            fe_intero=fe_intero,
            fe_ext=fe_ext,
            is_dreaming=is_dreaming,
            pitch_norm=pitch_norm,
            vis_richness=vis_richness,
            has_vision=has_vision,
        )
        return MotorCommand.from_tensor(motor_vec)

    def state_dict(self) -> dict:
        return {
            "W_motor": self.W_motor.clone(),
            "e_motor": self.e_motor.clone(),
            "motor_state": self.motor_state.clone(),
            "prev_fe_intero": float(self._prev_fe_intero_eff.item()) if self._has_prev else None,
            "prev_fe_ext": float(self._prev_fe_ext.item()) if self._has_prev else None,
            "yaw_spin_ema": float(self.yaw_spin_ema_t.item()),
        }

    def load_state_dict(self, state: dict) -> None:
        self.W_motor.copy_(state["W_motor"])
        self.e_motor.copy_(state["e_motor"])
        self.motor_state.copy_(state["motor_state"])
        if state.get("prev_fe_intero") is not None and state.get("prev_fe_ext") is not None:
            self._prev_fe_intero_eff.fill_(float(state["prev_fe_intero"]))
            self._prev_fe_ext.fill_(float(state["prev_fe_ext"]))
            self._has_prev = True
        else:
            self._has_prev = False
        self.yaw_spin_ema_t.fill_(float(state.get("yaw_spin_ema", 0.0)))
