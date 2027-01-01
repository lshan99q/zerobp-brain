"""Zero-BP Active Inference Motor Cortex with BDH Sparse Associative Memory & Basal Ganglia Sustained Hold.

Outputs damped raw 8-DOF biological muscle commands + 2-DOF sustained hold gates [hold_attack, hold_use]:
  - BDH sparse associative motor fast-weight memory keyed by cortex_L/cortex_H 5% orthogonal keys
    (Lyapunov-stable local Delta-Rule, eta_eff <= 0.85, high capacity, low cross-scene interference)
  - Slow linear W_motor / W_hold bias with low-LR local outer-product consolidation
  - Basal ganglia sustained hold gate: when hold_attack/hold_use > 0.55, slows muscle release inertia
    (damping 0.35 -> 0.08) and suppresses camera exploration jitter by (1 - 0.5 * hold)
  - Intrinsic 3-factor homeostatic/curiosity/neck/vestibular drive during autonomous life
  - Pure local @torch.no_grad() mirror-neuron imitation (`imitate_tensors`)
Zero backpropagation, zero torch.optim, zero hot-path GPU-CPU sync, backward-compatible checkpoints."""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn.functional as F

from brain.config import BrainConfig
from brain.homeostasis import normalize_rows_t_
from contracts.io_contract import MotorCommand


class ActiveInferenceMotor:
    """3-factor + BDH sparse associative motor cortex with basal-ganglia sustained hold gates."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        self.in_dim = cfg.d_L + cfg.d_H
        self.out_dim = cfg.motor_dim
        self.hold_dim = cfg.hold_dim
        self.total_dim = self.out_dim + self.hold_dim
        self.n_heads = cfg.n_heads
        self.d_k_L = cfg.n_cortex_L // cfg.n_heads
        self.d_k_H = cfg.n_cortex_H // cfg.n_heads

        gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 77)
        self._noise_gen = torch.Generator(device=self.device).manual_seed(cfg.seed + 777)

        # Slow linear motor baseline (preserved for backward compatibility with WP-2.1 checkpoints)
        self.W_motor = (
            torch.randn((self.in_dim, self.out_dim), generator=gen, dtype=torch.float32)
            * (0.25 / math.sqrt(self.in_dim))
        ).to(device=self.device, dtype=self.dtype)
        self.e_motor = torch.zeros_like(self.W_motor)
        self.e_motor_slow = torch.zeros_like(self.W_motor)
        self.motor_state = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)

        # Slow-cortex sustained hold gate baseline [d_H, 2] -> [hold_attack, hold_use]
        self.W_hold = torch.zeros((cfg.d_H, self.hold_dim), device=self.device, dtype=self.dtype)
        self.hold_state = torch.zeros(self.hold_dim, device=self.device, dtype=self.dtype)
        # Learnable local tonic resting biases (zero-initialized for bit-exact WP-2.1 compatibility)
        self.b_motor = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        self.e_bias = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        self.e_bias_slow = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        self.b_hold = torch.zeros(self.hold_dim, device=self.device, dtype=self.dtype)

        # BDH sparse associative motor fast-weight memories: [n_heads, 10, d_k]
        self.M_motor_L = torch.zeros(
            (self.n_heads, self.total_dim, self.d_k_L), device=self.device, dtype=self.dtype
        )
        self.M_motor_H = torch.zeros(
            (self.n_heads, self.total_dim, self.d_k_H), device=self.device, dtype=self.dtype
        )

        # Pure GPU scalar states (zero .item() in hot path)
        self._has_prev: bool = False
        self._prev_fe_intero_eff = torch.zeros((), device=self.device, dtype=self.dtype)
        self._prev_fe_ext = torch.zeros((), device=self.device, dtype=self.dtype)
        self.yaw_spin_ema_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self.blocked_ema_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self._zero_scalar = torch.zeros((), device=self.device, dtype=self.dtype)
        self._one_scalar = torch.ones((), device=self.device, dtype=self.dtype)
        # Resting sigmoid offsets for [jump, sneak, attack, use]: unshackle jump (-0.4 vs -1.2)
        prob_offsets = [-1.2] * max(0, self.out_dim - 4)
        if prob_offsets:
            prob_offsets[0] = float(cfg.jump_rest_offset)
        self._prob_offset = torch.tensor(prob_offsets, device=self.device, dtype=self.dtype)

        # Preallocated GPU channel masks & blending weights (CUDA-Graph safe)
        self._neck_mask = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        if self.out_dim > 1:
            self._neck_mask[1] = 1.0
        self._camera_mask = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        if self.out_dim >= 2:
            self._camera_mask[0] = 1.0
            self._camera_mask[1] = 1.0
        self._jump_mask = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        if self.out_dim > 4:
            self._jump_mask[4] = 1.0
        self._attack_mask = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        self._use_mask = torch.zeros(self.out_dim, device=self.device, dtype=self.dtype)
        if self.out_dim > 6:
            self._attack_mask[6] = 1.0
        if self.out_dim > 7:
            self._use_mask[7] = 1.0
        self._base_damping_vec = torch.full(
            (self.out_dim,), float(cfg.motor_damping), device=self.device, dtype=self.dtype
        )

        # Fast cortex leads instant 8-DOF reflexes; slow cortex leads 2-DOF sustained hold gates
        blend_L = [0.65] * self.out_dim + [0.25] * self.hold_dim
        blend_H = [0.35] * self.out_dim + [0.75] * self.hold_dim
        self._blend_L_10 = torch.tensor(blend_L, device=self.device, dtype=self.dtype)
        self._blend_H_10 = torch.tensor(blend_H, device=self.device, dtype=self.dtype)
        # Sigmoid channels have derivative <= 0.25; 2.0x gain keeps 2.0 * 0.25 * eta_eff <= 0.425 < 1
        gains = [1.0] * min(4, self.out_dim) + [2.0] * (self.total_dim - min(4, self.out_dim))
        self._imitate_gain_10 = torch.tensor(gains, device=self.device, dtype=self.dtype)
        # WP-3A+ scarce positive-sample salience weights [10]: boost jump/sneak/use/hold_use when target > 0.5
        pos_sal = [1.0] * self.total_dim
        if self.total_dim > 4:
            pos_sal[4] = float(cfg.imitate_pos_weight_jump)
        if self.total_dim > 5:
            pos_sal[5] = float(cfg.imitate_pos_weight_sneak)
        if self.total_dim > 7:
            pos_sal[7] = float(cfg.imitate_pos_weight_use)
        if self.total_dim > 9:
            pos_sal[9] = float(cfg.imitate_pos_weight_hold_use)
        self._pos_salience_10 = torch.tensor(pos_sal, device=self.device, dtype=self.dtype)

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
    def _compute_raw_drives(
        self,
        z_cat: torch.Tensor,
        z_H: torch.Tensor,
        keys_L: torch.Tensor | None,
        keys_H: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Combine slow linear baseline with BDH sparse associative motor recall (zero sync)."""
        slow_8 = torch.matmul(z_cat, self.W_motor) + self.b_motor
        slow_hold = torch.matmul(z_H, self.W_hold) + self.b_hold
        if keys_L is not None and keys_H is not None:
            recall_L = torch.einsum("hdk,hk->hd", self.M_motor_L, keys_L).mean(dim=0)
            recall_H = torch.einsum("hdk,hk->hd", self.M_motor_H, keys_H).mean(dim=0)
            sparse_10 = self._blend_L_10 * recall_L + self._blend_H_10 * recall_H
            scale = self.cfg.motor_sparse_scale
            raw_8 = slow_8 + scale * sparse_10[: self.out_dim]
            raw_hold = slow_hold + scale * sparse_10[self.out_dim :]
            return raw_8, raw_hold
        return slow_8, slow_hold

    @torch.no_grad()
    def _drives_to_action_10(
        self,
        raw_8: torch.Tensor,
        raw_hold: torch.Tensor,
    ) -> torch.Tensor:
        """Map raw pre-activation drives to bounded 10-DOF action/hold predictions."""
        signed = torch.tanh(raw_8[:4])
        probs_4 = torch.sigmoid(raw_8[4:] + self._prob_offset)
        hold_2 = torch.sigmoid(raw_hold - 1.2)
        return torch.cat([signed, probs_4, hold_2], dim=0)

    @torch.no_grad()
    def predict_10_tensors(
        self,
        z_L: torch.Tensor,
        z_H: torch.Tensor,
        keys_L: torch.Tensor | None = None,
        keys_H: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Noise-free forward prediction of 8-DOF muscles + 2-DOF sustained holds."""
        z_cat = torch.cat([z_L, z_H], dim=0)
        raw_8, raw_hold = self._compute_raw_drives(z_cat, z_H, keys_L, keys_H)
        return self._drives_to_action_10(raw_8, raw_hold)

    @torch.no_grad()
    def imitate_tensors(
        self,
        z_L: torch.Tensor,
        z_H: torch.Tensor,
        keys_L: torch.Tensor,
        keys_H: torch.Tensor,
        target_action_8: torch.Tensor,
        hold_attack: torch.Tensor | float,
        hold_use: torch.Tensor | float,
        modulator: torch.Tensor | float,
        plasticity_enabled: bool = True,
    ) -> torch.Tensor:
        """Zero-BP local mirror-neuron imitation step (Lyapunov Delta-Rule + slow outer product).

        Computes noise-free pred_10 BEFORE updating weights so evaluation/metrics reflect true
        out-of-sample prediction, then applies local delta_a = target_10 - pred_10.
        Zero .item() / .cpu() sync; CUDA-Graph safe."""
        cfg = self.cfg
        z_cat = torch.cat([z_L, z_H], dim=0)
        raw_8, raw_hold = self._compute_raw_drives(z_cat, z_H, keys_L, keys_H)
        pred_10 = self._drives_to_action_10(raw_8, raw_hold)

        tgt_8 = target_action_8.to(device=self.device, dtype=self.dtype).reshape(self.out_dim)
        ha_t = self._as_scalar_t(hold_attack).clamp(0.0, 1.0)
        hu_t = self._as_scalar_t(hold_use).clamp(0.0, 1.0)
        target_10 = torch.cat([tgt_8, ha_t.reshape(1), hu_t.reshape(1)], dim=0)

        if plasticity_enabled:
            delta_a = target_10 - pred_10
            err_mse = (delta_a * delta_a).mean()
            active = (err_mse >= cfg.error_deadzone).to(self.dtype)
            mod_t = self._as_scalar_t(modulator)

            # WP-3A+ scarce active-action positive-sample salience calibration (pure GPU, zero sync)
            is_pos_10 = (target_10 > 0.5).to(self.dtype)
            salience_10 = 1.0 + (self._pos_salience_10 - 1.0) * is_pos_10

            # Lyapunov-stable Delta-Rule step: per-channel eta_eff_vec strictly capped <= 0.85
            eta_base = cfg.eta_motor_sparse * (0.5 + 0.5 * mod_t)
            eta_eff_vec = (eta_base * salience_10).clamp(max=0.85) * active
            alpha_eff = (cfg.alpha_motor_sparse * (0.5 + 0.5 * mod_t)) * active
            scaled_delta = delta_a * self._imitate_gain_10
            sparse_step = scaled_delta * eta_eff_vec

            self.M_motor_L.mul_(1.0 - alpha_eff)
            self.M_motor_H.mul_(1.0 - alpha_eff)
            self.M_motor_L.add_(torch.einsum("d,hk->hdk", sparse_step, keys_L))
            self.M_motor_H.add_(torch.einsum("d,hk->hdk", sparse_step, keys_H))
            self.M_motor_L.clamp_(-cfg.motor_sparse_max_val, cfg.motor_sparse_max_val)
            self.M_motor_H.clamp_(-cfg.motor_sparse_max_val, cfg.motor_sparse_max_val)

            # Slow local outer-product distillation into W_motor & W_hold with salience & norm guard
            z_norm = (z_cat * z_cat).sum() + 1.0
            zh_norm = (z_H * z_H).sum() + 1.0
            slow_lr = cfg.eta_motor_imitate_slow * active
            slow_delta = scaled_delta * salience_10
            self.W_motor.add_(
                torch.outer(z_cat, slow_delta[: self.out_dim]) * (slow_lr / z_norm)
            )
            self.W_hold.add_(
                torch.outer(z_H, slow_delta[self.out_dim :]) * (slow_lr / zh_norm)
            )
            # WP-3C: Homeostatic bias relaxation prevents final clips from hijacking tonic bias
            b_decay = 1.0 - (1.0 - cfg.b_motor_imitate_decay) * active
            self.b_motor.mul_(b_decay).add_(slow_delta[: self.out_dim] * slow_lr).clamp_(
                -cfg.b_motor_max_abs, cfg.b_motor_max_abs
            )
            if self.out_dim > 4:
                self.b_motor[4].clamp_(min=cfg.jump_bias_min)
            self.b_hold.mul_(b_decay).add_(slow_delta[self.out_dim :] * slow_lr).clamp_(
                -cfg.b_motor_max_abs, cfg.b_motor_max_abs
            )
            normalize_rows_t_(self.W_motor.T, cfg.max_weight_norm)
            normalize_rows_t_(self.W_hold.T, cfg.max_weight_norm)

        # Track executed human motor & hold state for smooth online transition
        self.motor_state.copy_(tgt_8)
        self.hold_state[0].copy_(ha_t)
        self.hold_state[1].copy_(hu_t)
        self.yaw_spin_ema_t.mul_(1.0 - cfg.yaw_spin_ema_alpha).add_(
            tgt_8[0], alpha=cfg.yaw_spin_ema_alpha
        )
        return pred_10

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
        keys_L: torch.Tensor | None = None,
        keys_H: torch.Tensor | None = None,
        in_water: torch.Tensor | float | None = None,
        vy: torch.Tensor | float | None = None,
        air: torch.Tensor | float | None = None,
        horiz_speed: torch.Tensor | float | None = None,
        on_ground: torch.Tensor | float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync 3-factor + BDH sparse motor step returning (motor_state, fe_intero_eff, yaw_spin_ema)."""
        cfg = self.cfg
        mod_t = self._as_scalar_t(modulator)
        fe_int_t = self._as_scalar_t(fe_intero)
        fe_ext_t = self._as_scalar_t(fe_ext)
        pitch_t = self._as_scalar_t(pitch_norm).clamp(-1.0, 1.0)
        rich_t = self._as_scalar_t(vis_richness)
        in_water_t = self._as_scalar_t(in_water)
        vy_t = self._as_scalar_t(vy)
        air_t = self._one_scalar if air is None else self._as_scalar_t(air).clamp(0.0, 1.0)
        in_water_gate = (in_water_t > 0.5).to(self.dtype)
        has_block_sense = (horiz_speed is not None) and (on_ground is not None)
        hspeed_t = self._as_scalar_t(horiz_speed)
        ground_t = self._as_scalar_t(on_ground)

        # Compute biological effective interoceptive discomfort (pure GPU)
        if not is_dreaming:
            neck_excess = F.relu(pitch_t.abs() - cfg.neck_comfort_threshold)
            neck_strain = pitch_t * pitch_t + 2.0 * (neck_excess * neck_excess)
            dizzy_cost = self.yaw_spin_ema_t * self.yaw_spin_ema_t
            if has_vision:
                bore_denom = max(1e-4, cfg.vis_richness_bore)
                boredom_discomfort = cfg.boredom_penalty_weight * (
                    F.relu(cfg.vis_richness_bore - rich_t) / bore_denom
                )
            else:
                boredom_discomfort = self._zero_scalar

            # WP-3B: Instant underwater sinking/stagnation strain (closes 40-60 tick drowning delay)
            submerge_strain = (
                in_water_gate
                * F.relu(-vy_t + cfg.water_vy_target)
                * (1.0 + 2.0 * (1.0 - air_t))
            )

            # Pure proprioceptive locomotion-block EMA (no muscle bias, only gentle exploration + discomfort)
            if has_block_sense:
                want_fwd = (self.motor_state[2] > 0.22).to(self.dtype)
                is_blocked = (
                    want_fwd
                    * (ground_t > 0.5).to(self.dtype)
                    * (1.0 - in_water_gate)
                    * (F.relu(0.045 - hspeed_t) / 0.045)
                )
                self.blocked_ema_t.mul_(0.85).add_(is_blocked, alpha=0.15)
            else:
                self.blocked_ema_t.mul_(0.85)

            fe_intero_eff = (
                fe_int_t
                + cfg.neck_strain_weight * neck_strain
                + cfg.vestibular_dizzy_weight * dizzy_cost
                + boredom_discomfort
                + cfg.water_submerge_weight * submerge_strain
                + cfg.blocked_discomfort_weight * self.blocked_ema_t
            )
        else:
            fe_intero_eff = fe_int_t

        z_cat = torch.cat([z_L, z_H], dim=0)

        # 1) Apply 3-factor update to previous action eligibility trace (zero CPU sync)
        if cfg.plasticity_enabled and not is_dreaming and self._has_prev:
            pain_relief = self._prev_fe_intero_eff - fe_intero_eff
            raw_lp = (self._prev_fe_ext - fe_ext_t).clamp(-0.5, 0.5)
            if has_vision:
                span = max(1e-4, cfg.vis_richness_good - cfg.vis_richness_bore)
                curiosity_gate = ((rich_t - cfg.vis_richness_bore) / span).clamp(0.0, 1.0)
                learning_progress = torch.where(raw_lp > 0.0, raw_lp * curiosity_gate, raw_lp)
            else:
                learning_progress = raw_lp

            cam_energy = (self.motor_state[:2] ** 2).mean() * cfg.camera_cost_multiplier
            body_energy = (self.motor_state[2:] ** 2).mean()
            metabolic_cost = cfg.lambda_action_cost * (0.25 * cam_energy + 0.75 * body_energy)

            intrinsic_signal = (
                pain_relief + cfg.beta_curiosity * learning_progress - metabolic_cost
            ).clamp(-1.0, 1.0)
            active_sig = (intrinsic_signal.abs() > 1e-5).to(self.dtype)
            combined_trace = self.e_motor + cfg.slow_trace_weight * self.e_motor_slow
            self.W_motor.add_(combined_trace * (cfg.eta_motor * intrinsic_signal * active_sig))
            self.W_motor[:, :2].mul_(cfg.camera_weight_decay)
            # WP-3C: 3-factor online bias plasticity + biological homeostatic relaxation
            combined_bias_trace = self.e_bias + cfg.slow_trace_weight * self.e_bias_slow
            self.b_motor.add_(combined_bias_trace * (cfg.eta_motor_bias * intrinsic_signal * active_sig))
            self.b_motor.mul_(cfg.b_motor_online_decay).clamp_(-cfg.b_motor_max_abs, cfg.b_motor_max_abs)
            if self.out_dim > 4:
                self.b_motor[4].clamp_(min=cfg.jump_bias_min)
            self.b_hold.mul_(cfg.b_hold_online_decay).clamp_(-cfg.b_motor_max_abs, cfg.b_motor_max_abs)
            normalize_rows_t_(self.W_motor.T, cfg.max_weight_norm)

        self._prev_fe_intero_eff.copy_(fe_intero_eff)
        self._prev_fe_ext.copy_(fe_ext_t)
        self._has_prev = True

        # 2) Compute damped motor command (quiet motor atonia + gentle consolidation during dreaming)
        if is_dreaming:
            self.motor_state.mul_(0.7)
            self.hold_state.mul_(0.7)
            self.yaw_spin_ema_t.mul_(0.9)
            if cfg.plasticity_enabled and keys_L is not None and keys_H is not None:
                recall_L = torch.einsum("hdk,hk->hd", self.M_motor_L, keys_L).mean(dim=0)
                recall_H = torch.einsum("hdk,hk->hd", self.M_motor_H, keys_H).mean(dim=0)
                sparse_10 = self._blend_L_10 * recall_L + self._blend_H_10 * recall_H
                slow_8 = torch.matmul(z_cat, self.W_motor)
                slow_hold = torch.matmul(z_H, self.W_hold)
                z_norm = (z_cat * z_cat).sum() + 1.0
                zh_norm = (z_H * z_H).sum() + 1.0
                self.W_motor.add_(
                    torch.outer(z_cat, sparse_10[: self.out_dim] - slow_8)
                    * (cfg.eta_motor_consolidate / z_norm)
                )
                self.W_hold.add_(
                    torch.outer(z_H, sparse_10[self.out_dim :] - slow_hold)
                    * (cfg.eta_motor_consolidate / zh_norm)
                )
                normalize_rows_t_(self.W_motor.T, cfg.max_weight_norm)
                normalize_rows_t_(self.W_hold.T, cfg.max_weight_norm)
                self.M_motor_L.mul_(cfg.motor_sparse_dream_decay)
                self.M_motor_H.mul_(cfg.motor_sparse_dream_decay)
            return self.motor_state, fe_intero_eff, self.yaw_spin_ema_t

        raw_drive, raw_hold = self._compute_raw_drives(z_cat, z_H, keys_L, keys_H)

        # Basal ganglia sustained hold gate [hold_attack, hold_use] led by slow cortex z_H
        hold_target = torch.sigmoid(raw_hold - 1.2)
        self.hold_state.mul_(0.75).add_(hold_target, alpha=0.25)
        att_hold_on = (self.hold_state[0] > cfg.hold_gate_threshold).to(self.dtype)
        use_hold_on = (self.hold_state[1] > cfg.hold_gate_threshold).to(self.dtype)

        # Suppress camera exploration jitter by (1 - 0.5 * hold) while holding attack/use
        cam_hold = torch.maximum(self.hold_state[0] * att_hold_on, self.hold_state[1] * use_hold_on)
        cam_noise_factor = 1.0 - cfg.hold_camera_noise_damp * cam_hold
        noise_scale_vec = 1.0 - (1.0 - cam_noise_factor) * self._camera_mask

        # Blocked locomotion gently widens unbiased random exploration so the brain discovers its own escape
        explore_scale = cfg.motor_explore_std * (
            0.25 + 0.75 * mod_t + cfg.blocked_explore_gain * self.blocked_ema_t
        )
        raw_noise = (
            torch.randn(self.out_dim, generator=self._noise_gen, device=self.device, dtype=self.dtype)
            * explore_scale
        )
        noise = raw_noise * noise_scale_vec

        # Gentle biological neck-muscle horizon recentering
        neck_pull = cfg.neck_recenter_gain * pitch_t + 0.18 * torch.sign(pitch_t) * F.relu(
            pitch_t.abs() - cfg.neck_comfort_threshold
        )
        hold_boost = (
            (att_hold_on * cfg.hold_drive_boost) * self._attack_mask
            + (use_hold_on * cfg.hold_drive_boost) * self._use_mask
        )
        # WP-3B: Mammalian brainstem underwater kicking reflex with tonic disinhibition
        # Temporarily lifts negative cortical resting bias (e.g. VPT b_motor[4]) only while submerged
        need_kick = ((air_t < cfg.water_reflex_air_thresh) | (vy_t <= cfg.water_reflex_vy_thresh)).to(self.dtype)
        jump_disinhibit = F.relu(-raw_drive[4]) if self.out_dim > 4 else self._zero_scalar
        water_kick_bias = (
            in_water_gate
            * need_kick
            * (
                jump_disinhibit
                + cfg.water_reflex_gain
                * (0.85 + 1.4 * (1.0 - air_t) + 2.0 * F.relu(-vy_t + 0.05))
            )
        )
        raw_act = (
            raw_drive
            + noise
            - neck_pull * self._neck_mask
            + hold_boost
            + water_kick_bias * self._jump_mask
        )

        # First 4 DOFs are signed [-1, 1] (d_yaw, d_pitch, move_fb, move_lr)
        # Last 4 DOFs are probabilities [0, 1] (jump, sneak, attack, use)
        target = torch.empty_like(raw_act)
        target[:4] = torch.tanh(raw_act[:4])
        target[4:] = torch.sigmoid(raw_act[4:] + self._prob_offset)

        # Physical muscle low-pass filter with basal ganglia sustained-hold inertia (0.35 -> 0.08)
        # Written as baseline + hold-gated delta so inactive hold is bit-identical to WP-2.1
        prev_motor_state = self.motor_state.clone()
        self.motor_state.mul_(1.0 - cfg.motor_damping).add_(target, alpha=cfg.motor_damping)
        delta_damp = cfg.hold_damping_active - cfg.motor_damping
        hold_damp_delta = (
            (att_hold_on * delta_damp) * self._attack_mask
            + (use_hold_on * delta_damp) * self._use_mask
        )
        self.motor_state.add_((target - prev_motor_state) * hold_damp_delta)

        # Update vestibular sliding-average yaw angular velocity
        self.yaw_spin_ema_t.mul_(1.0 - cfg.yaw_spin_ema_alpha).add_(
            self.motor_state[0], alpha=cfg.yaw_spin_ema_alpha
        )

        # Update dual-timescale local motor eligibility traces (fast 0.75 + slow 0.94 ~ 1-3s credit window)
        z_norm = (z_cat * z_cat).sum() + 1.0
        step_trace = torch.outer(z_cat, noise) / z_norm
        self.e_motor.mul_(cfg.trace_decay).add_(step_trace)
        self.e_motor_slow.mul_(cfg.trace_decay_slow).add_(step_trace)
        self.e_bias.mul_(cfg.trace_decay).add_(noise)
        self.e_bias_slow.mul_(cfg.trace_decay_slow).add_(noise)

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
        keys_L: torch.Tensor | None = None,
        keys_H: torch.Tensor | None = None,
        in_water: torch.Tensor | float | None = None,
        vy: torch.Tensor | float | None = None,
        air: torch.Tensor | float | None = None,
        horiz_speed: torch.Tensor | float | None = None,
        on_ground: torch.Tensor | float | None = None,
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
            keys_L=keys_L,
            keys_H=keys_H,
            in_water=in_water,
            vy=vy,
            air=air,
            horiz_speed=horiz_speed,
            on_ground=on_ground,
        )
        return MotorCommand.from_tensor(motor_vec)

    def state_dict(self) -> dict:
        return {
            "W_motor": self.W_motor.clone(),
            "e_motor": self.e_motor.clone(),
            "e_motor_slow": self.e_motor_slow.clone(),
            "motor_state": self.motor_state.clone(),
            "W_hold": self.W_hold.clone(),
            "hold_state": self.hold_state.clone(),
            "b_motor": self.b_motor.clone(),
            "e_bias": self.e_bias.clone(),
            "e_bias_slow": self.e_bias_slow.clone(),
            "b_hold": self.b_hold.clone(),
            "M_motor_L": self.M_motor_L.clone(),
            "M_motor_H": self.M_motor_H.clone(),
            "prev_fe_intero": float(self._prev_fe_intero_eff.item()) if self._has_prev else None,
            "prev_fe_ext": float(self._prev_fe_ext.item()) if self._has_prev else None,
            "yaw_spin_ema": float(self.yaw_spin_ema_t.item()),
        }

    def load_state_dict(self, state: dict) -> None:
        self.W_motor.copy_(state["W_motor"])
        self.e_motor.copy_(state["e_motor"])
        if "e_motor_slow" in state and tuple(state["e_motor_slow"].shape) == tuple(self.e_motor_slow.shape):
            self.e_motor_slow.copy_(state["e_motor_slow"])
        else:
            self.e_motor_slow.zero_()
        self.motor_state.copy_(state["motor_state"])
        self.blocked_ema_t.zero_()
        if "W_hold" in state and tuple(state["W_hold"].shape) == tuple(self.W_hold.shape):
            self.W_hold.copy_(state["W_hold"])
        else:
            self.W_hold.zero_()
        if "hold_state" in state and tuple(state["hold_state"].shape) == tuple(self.hold_state.shape):
            self.hold_state.copy_(state["hold_state"])
        else:
            self.hold_state.zero_()
        if "b_motor" in state and tuple(state["b_motor"].shape) == tuple(self.b_motor.shape):
            self.b_motor.copy_(state["b_motor"])
            if self.out_dim > 4:
                self.b_motor[4].clamp_(min=self.cfg.jump_bias_min)
        else:
            self.b_motor.zero_()
        if "e_bias" in state and tuple(state["e_bias"].shape) == tuple(self.e_bias.shape):
            self.e_bias.copy_(state["e_bias"])
        else:
            self.e_bias.zero_()
        if "e_bias_slow" in state and tuple(state["e_bias_slow"].shape) == tuple(self.e_bias_slow.shape):
            self.e_bias_slow.copy_(state["e_bias_slow"])
        else:
            self.e_bias_slow.zero_()
        if "b_hold" in state and tuple(state["b_hold"].shape) == tuple(self.b_hold.shape):
            self.b_hold.copy_(state["b_hold"])
        else:
            self.b_hold.zero_()
        if "M_motor_L" in state and tuple(state["M_motor_L"].shape) == tuple(self.M_motor_L.shape):
            self.M_motor_L.copy_(state["M_motor_L"])
        else:
            self.M_motor_L.zero_()
        if "M_motor_H" in state and tuple(state["M_motor_H"].shape) == tuple(self.M_motor_H.shape):
            self.M_motor_H.copy_(state["M_motor_H"])
        else:
            self.M_motor_H.zero_()
        if state.get("prev_fe_intero") is not None and state.get("prev_fe_ext") is not None:
            self._prev_fe_intero_eff.fill_(float(state["prev_fe_intero"]))
            self._prev_fe_ext.fill_(float(state["prev_fe_ext"]))
            self._has_prev = True
        else:
            self._has_prev = False
        self.yaw_spin_ema_t.fill_(float(state.get("yaw_spin_ema", 0.0)))
