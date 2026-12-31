"""Dual-timescale Temporal Predictive Coding hierarchy (HRM z_H/z_L + MCPC dreaming + Efference Copy).

Unifies:
  - Fast lower cortex `z_L` (runs K_L substeps per world tick, small tau_L)
  - Slow upper cortex `z_H` (updates once per world tick, large tau_H)
  - Two BDH sparse plastic cortices (`cortex_L`: z_L -> x_sens, `cortex_H`: z_H -> z_L)
  - Biological Efference Copy (`W_eff [motor_dim, d_L]`) injecting previous motor action a_{t-1}
    into `z_L_prior` and `cortex_L` encoding context for action-conditioned world prediction
  - Local 3-factor Predictive Coding eligibility traces for slow consolidation
  - Zero-backprop, O(1) VRAM, zero hot-path GPU-CPU `.item()` synchronization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch

from brain.config import BrainConfig
from brain.cortex_bdh import BDHPlasticCortex
from brain.homeostasis import normalize_rows_t_


@dataclass
class HierarchyTensorMetrics:
    """Zero-sync GPU scalar tensors returned by DualTimescalePCHierarchy.step_tensors()."""

    fe_ext: torch.Tensor
    fe_intero: torch.Tensor
    fe_hier: torch.Tensor
    modulator: torch.Tensor
    cortical_entropy: torch.Tensor
    fast_delta_l: torch.Tensor
    fast_delta_h: torch.Tensor
    slow_delta: torch.Tensor
    predicted_sensory: torch.Tensor
    is_dreaming: bool


@dataclass
class HierarchyMetrics:
    fe_ext: float
    fe_intero: float
    fe_hier: float
    modulator: float
    cortical_entropy: float
    fast_delta_l: float
    fast_delta_h: float
    slow_delta: float
    predicted_sensory: torch.Tensor
    is_dreaming: bool


@torch.no_grad()
def _soft_rms_bound_(x: torch.Tensor, target_rms: float = 1.0, max_rms: float = 2.5) -> torch.Tensor:
    """In-place cortical RMS bound (zero CPU-GPU sync, CUDA-graph safe)."""
    rms = torch.sqrt((x * x).mean() + 1e-8)
    clamped = rms.clamp(min=0.25 * target_rms, max=max_rms)
    x.mul_(clamped / rms)
    return x


class DualTimescalePCHierarchy:
    """Two-level spatiotemporal predictive coding brain core (100% zero-backprop, zero-sync)."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        self.d_in = cfg.sensory_dim
        self.d_L = cfg.d_L
        self.d_H = cfg.d_H
        self.motor_dim = cfg.motor_dim

        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self._noise_gen = torch.Generator(device=self.device).manual_seed(cfg.seed + 1009)

        # Two BDH sparse plastic cortices with O(1) Delta-Rule fast weights
        self.cortex_L = BDHPlasticCortex(
            d_model=self.d_L,
            d_val=self.d_in,
            n_cortex=cfg.n_cortex_L,
            n_heads=cfg.n_heads,
            target_sparsity=cfg.target_sparsity,
            homeo_lr=cfg.homeo_lr,
            homeo_ema=cfg.homeo_ema,
            fatigue_rate=cfg.fatigue_rate,
            fatigue_decay=cfg.fatigue_decay,
            eta_fast=cfg.eta_fast,
            alpha_fast=cfg.alpha_fast,
            max_weight_norm=cfg.max_weight_norm,
            error_deadzone=cfg.error_deadzone,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )
        self.cortex_H = BDHPlasticCortex(
            d_model=self.d_H,
            d_val=self.d_L,
            n_cortex=cfg.n_cortex_H,
            n_heads=cfg.n_heads,
            target_sparsity=cfg.target_sparsity,
            homeo_lr=cfg.homeo_lr,
            homeo_ema=cfg.homeo_ema,
            fatigue_rate=cfg.fatigue_rate,
            fatigue_decay=cfg.fatigue_decay,
            eta_fast=cfg.eta_fast * 0.75,
            alpha_fast=cfg.alpha_fast * 0.5,
            max_weight_norm=cfg.max_weight_norm,
            error_deadzone=cfg.error_deadzone,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )

        # Slow neocortical structural weights (updated strictly via local PC rules)
        self.W_L0 = (
            torch.randn((self.d_L, self.d_in), generator=gen, dtype=torch.float32)
            / math.sqrt(self.d_L)
        ).to(device=self.device, dtype=self.dtype)
        self.W_0L = (
            torch.randn((self.d_in, self.d_L), generator=gen, dtype=torch.float32)
            / math.sqrt(self.d_in)
        ).to(device=self.device, dtype=self.dtype)
        self.W_HL = (
            torch.randn((self.d_H, self.d_L), generator=gen, dtype=torch.float32)
            / math.sqrt(self.d_H)
        ).to(device=self.device, dtype=self.dtype)
        self.R_L = (
            torch.randn((self.d_L, self.d_L), generator=gen, dtype=torch.float32)
            * (0.5 / math.sqrt(self.d_L))
        ).to(device=self.device, dtype=self.dtype)
        self.R_H = (
            torch.randn((self.d_H, self.d_H), generator=gen, dtype=torch.float32)
            * (0.5 / math.sqrt(self.d_H))
        ).to(device=self.device, dtype=self.dtype)
        # WP-2.1 Biological Efference Copy projection: previous 8-DOF motor -> d_L
        self.W_eff = (
            torch.randn((self.motor_dim, self.d_L), generator=gen, dtype=torch.float32)
            * (0.4 / math.sqrt(max(1, self.motor_dim)))
        ).to(device=self.device, dtype=self.dtype)

        self._enforce_weight_norms_t()

        # Eligibility traces for slow local consolidation (O(1) constant memory)
        self.e_L0 = torch.zeros_like(self.W_L0)
        self.e_HL = torch.zeros_like(self.W_HL)
        self.e_RL = torch.zeros_like(self.R_L)
        self.e_eff = torch.zeros_like(self.W_eff)

        # Persistent cortical states (O(1) constant memory)
        self.z_L = (
            torch.randn(self.d_L, generator=gen, dtype=torch.float32) * 0.5
        ).to(device=self.device, dtype=self.dtype)
        self.z_H = (
            torch.randn(self.d_H, generator=gen, dtype=torch.float32) * 0.5
        ).to(device=self.device, dtype=self.dtype)
        self.z_L_prev = self.z_L.clone()
        self.z_H_prev = self.z_H.clone()

        # Prime initial sparse keys
        self.cortex_L.encode(self.z_L, update_homeostasis=False)
        self.cortex_H.encode(self.z_H, update_homeostasis=False)

        self.intero_setpoint = torch.tensor(
            cfg.intero_setpoint, device=self.device, dtype=self.dtype
        )
        self.fe_ext_ema_t = torch.tensor(0.25, device=self.device, dtype=self.dtype)
        self._zero_scalar = torch.zeros((), device=self.device, dtype=self.dtype)
        self._zero_motor = torch.zeros(self.motor_dim, device=self.device, dtype=self.dtype)
        self._zero_d_L = torch.zeros(self.d_L, device=self.device, dtype=self.dtype)
        self._dream_rel_surprise = torch.tensor(-0.5, device=self.device, dtype=self.dtype)
        self.tick: int = 0

    @property
    def fe_ext_ema(self) -> float:
        return float(self.fe_ext_ema_t.item())

    @fe_ext_ema.setter
    def fe_ext_ema(self, val: float) -> None:
        self.fe_ext_ema_t.fill_(float(val))

    @torch.no_grad()
    def _enforce_weight_norms_t(self) -> torch.Tensor:
        norms = torch.stack([
            normalize_rows_t_(self.W_L0, self.cfg.max_weight_norm),
            normalize_rows_t_(self.W_0L.T, self.cfg.max_weight_norm),
            normalize_rows_t_(self.W_HL, self.cfg.max_weight_norm),
            normalize_rows_t_(self.R_L, self.cfg.max_weight_norm * 0.8),
            normalize_rows_t_(self.R_H, self.cfg.max_weight_norm * 0.8),
            normalize_rows_t_(self.W_eff, self.cfg.max_weight_norm),
            self.cortex_L.max_norm_t(),
            self.cortex_H.max_norm_t(),
        ])
        return norms.max()

    @torch.no_grad()
    def _enforce_weight_norms(self) -> float:
        return float(self._enforce_weight_norms_t().item())

    @torch.no_grad()
    def step_tensors(
        self,
        x_sens: torch.Tensor | None,
        intero: torch.Tensor,
        sensory_present: bool,
        prev_motor: torch.Tensor | None = None,
        run_norm_guard: bool = True,
    ) -> HierarchyTensorMetrics:
        """Zero-sync continuous brain dynamics step (0 GPU-CPU syncs inside)."""
        cfg = self.cfg
        self.tick += 1

        is_dreaming = not sensory_present or x_sens is None

        # Biological efference copy a_{t-1} -> d_L (zeroed during dreaming)
        if not is_dreaming and prev_motor is not None:
            eff_motor = prev_motor.to(device=self.device, dtype=self.dtype).reshape(self.motor_dim)
            eff = torch.tanh(torch.matmul(eff_motor, self.W_eff))
            has_eff = True
        else:
            eff_motor = self._zero_motor
            eff = self._zero_d_L
            has_eff = False

        # 1) Pre-stimulus top-down + fast associative action-conditioned prediction
        k_L_prev = self.cortex_L.last_keys
        k_H_prev = self.cortex_H.last_keys

        z_L_pred_ctx = (self.z_L + 0.35 * eff) if has_eff else self.z_L
        x_hat_slow = torch.matmul(z_L_pred_ctx, self.W_L0)
        x_hat_fast = self.cortex_L.predict(k_L_prev)
        x_hat = x_hat_slow + x_hat_fast

        # 2) Compute local prediction errors & interoceptive homeostatic deviation (pure GPU)
        fe_intero = ((intero - self.intero_setpoint) ** 2).mean()

        if not is_dreaming:
            eps_0 = x_sens - x_hat
            fe_ext = (eps_0 * eps_0).mean()
            rel_surprise = (fe_ext - self.fe_ext_ema_t) / (self.fe_ext_ema_t + 1e-4)
            self.fe_ext_ema_t.mul_(0.96).add_(fe_ext, alpha=0.04)
        else:
            eps_0 = torch.zeros_like(x_hat)
            fe_ext = self._zero_scalar
            rel_surprise = self._dream_rel_surprise

        cortical_ent = 0.5 * (self.cortex_L.last_entropy_t + self.cortex_H.last_entropy_t)
        mod_raw = (
            cfg.gamma_ext * rel_surprise.clamp(-3.0, 6.0)
            + cfg.gamma_intero * fe_intero
            + cfg.gamma_entropy * cortical_ent
        )
        modulator = torch.sigmoid(mod_raw.clamp(-10.0, 10.0))

        # 3) Zero-BP inline local plasticity (Fast Delta-Rule + Slow Consolidation)
        fast_delta_l = self._zero_scalar
        fast_delta_h = self._zero_scalar
        slow_delta = self._zero_scalar

        if not is_dreaming:
            # Fast BDH Delta-Rule learns residual beyond slow neocortical prediction
            fast_target_0 = x_sens - x_hat_slow
            fast_delta_l = self.cortex_L.update_fast_t(
                k_L_prev, fast_target_0, modulator, plasticity_enabled=cfg.plasticity_enabled
            )

            # Slow local Predictive Coding update via eligibility trace (branchless GPU)
            if cfg.plasticity_enabled:
                active_ext = (fe_ext >= cfg.error_deadzone).to(self.dtype)
                norm_z = (z_L_pred_ctx * z_L_pred_ctx).sum() + 1.0
                e_next = self.e_L0 * cfg.trace_decay + torch.outer(z_L_pred_ctx, eps_0) / norm_z
                self.e_L0.copy_(torch.where(fe_ext >= cfg.error_deadzone, e_next, self.e_L0))
                lr_s = (cfg.eta_slow * (0.25 + 0.75 * modulator)) * active_ext
                self.W_L0.add_(self.e_L0 * lr_s)
                slow_delta = slow_delta + lr_s * self.e_L0.norm()
        elif cfg.plasticity_enabled:
            # Dream / sleep consolidation: trickle fast-weight associations into slow W_L0
            norm_z = (self.z_L * self.z_L).sum() + 1.0
            consol_grad = torch.outer(self.z_L, x_hat_fast) / norm_z
            self.W_L0.add_(consol_grad, alpha=cfg.eta_consolidate)
            self.cortex_L.decay_fast(0.999)
            self.cortex_H.decay_fast(0.999)
            slow_delta = slow_delta + cfg.eta_consolidate * consol_grad.norm()

        # 4) Continuous autonomous state relaxation (K_L fast substeps on z_L, 1 slow on z_H)
        self.z_L_prev.copy_(self.z_L)
        self.z_H_prev.copy_(self.z_H)

        z_L_prior_in = (
            torch.matmul(self.z_H, self.W_HL)
            + torch.matmul(self.z_L_prev, self.R_L)
            + self.cortex_H.predict(k_H_prev)
        )
        if has_eff:
            z_L_prior_in = z_L_prior_in + 0.5 * eff
        z_L_prior = torch.tanh(z_L_prior_in)

        # Sensory anchor vector: real world when awake, self-generated dream imagery when silent
        sensory_drive_vec = x_sens if not is_dreaming else x_hat.clamp(-3.0, 3.0)
        sensory_enc = torch.tanh(torch.matmul(sensory_drive_vec, self.W_0L))
        noise_std = cfg.dream_noise_std if is_dreaming else cfg.awake_noise_std
        step_L = cfg.dt / cfg.tau_L
        inv_sqrt_din = 1.0 / math.sqrt(self.d_in)

        for _ in range(cfg.fast_substeps):
            eps_L = self.z_L - z_L_prior
            if not is_dreaming:
                cur_pred_0 = torch.matmul(self.z_L, self.W_L0)
                bu_err = torch.matmul(x_sens - cur_pred_0, self.W_L0.T) * inv_sqrt_din
                sensory_pull = 0.65 * (sensory_enc - self.z_L) + 0.35 * bu_err
            else:
                sensory_pull = 0.25 * (sensory_enc - self.z_L)

            bdh_res = self.cortex_L.residual()
            noise = torch.randn(
                self.z_L.shape, generator=self._noise_gen, device=self.device, dtype=self.dtype
            ) * noise_std

            self.z_L.add_(
                -0.45 * eps_L + sensory_pull + 0.35 * bdh_res + noise,
                alpha=step_L,
            )
            _soft_rms_bound_(self.z_L)

        # Encode updated z_L (conditioned on efference copy) into BDH sparse code
        z_L_enc_ctx = (self.z_L + 0.35 * eff) if has_eff else self.z_L
        self.cortex_L.encode(z_L_enc_ctx, update_homeostasis=True)

        # Hierarchical prediction error between fast z_L and slow z_H
        eps_L_final = self.z_L - z_L_prior
        fe_hier = (eps_L_final * eps_L_final).mean()

        # Fast Delta-Rule update on slow cortex H predicting z_L from z_H_prev
        fast_delta_h = self.cortex_H.update_fast_t(
            k_H_prev,
            self.z_L - torch.tanh(torch.matmul(self.z_H_prev, self.W_HL)),
            modulator,
            plasticity_enabled=cfg.plasticity_enabled,
        )

        # Slow local predictive coding update for W_HL, temporal transition R_L, and efference copy W_eff
        if cfg.plasticity_enabled:
            active_h = (fe_hier >= cfg.error_deadzone).to(self.dtype)
            norm_h = (self.z_H_prev * self.z_H_prev).sum() + 1.0
            norm_lp = (self.z_L_prev * self.z_L_prev).sum() + 1.0
            e_hl_next = self.e_HL * cfg.trace_decay + torch.outer(self.z_H_prev, eps_L_final) / norm_h
            e_rl_next = self.e_RL * cfg.trace_decay + torch.outer(self.z_L_prev, eps_L_final) / norm_lp
            cond_h = fe_hier >= cfg.error_deadzone
            self.e_HL.copy_(torch.where(cond_h, e_hl_next, self.e_HL))
            self.e_RL.copy_(torch.where(cond_h, e_rl_next, self.e_RL))
            lr_h = (cfg.eta_slow * (0.3 + 0.7 * modulator)) * active_h
            self.W_HL.add_(self.e_HL * lr_h)
            self.R_L.add_(self.e_RL * (lr_h * 0.5))
            slow_delta = slow_delta + lr_h * (self.e_HL.norm() + 0.5 * self.e_RL.norm())
            if has_eff:
                norm_m = (eff_motor * eff_motor).sum() + 1.0
                e_eff_next = self.e_eff * cfg.trace_decay + torch.outer(eff_motor, eps_L_final) / norm_m
                self.e_eff.copy_(torch.where(cond_h, e_eff_next, self.e_eff))
                self.W_eff.add_(self.e_eff * (lr_h * 0.5))

        # Slow cortex z_H evolves on longer timescale tau_H
        z_H_prior = torch.tanh(torch.matmul(self.z_H_prev, self.R_H))
        eps_H = self.z_H - z_H_prior
        bu_H = torch.matmul(eps_L_final, self.W_HL.T) / math.sqrt(self.d_L)
        bdh_res_H = self.cortex_H.residual()
        noise_H = torch.randn(
            self.z_H.shape, generator=self._noise_gen, device=self.device, dtype=self.dtype
        ) * (noise_std * 0.8)

        self.z_H.add_(
            -0.35 * eps_H + 0.65 * bu_H + 0.30 * bdh_res_H + noise_H,
            alpha=cfg.dt / cfg.tau_H,
        )
        _soft_rms_bound_(self.z_H)
        self.cortex_H.encode(self.z_H, update_homeostasis=True)

        # Periodic Oja / row-norm stabilization (cheap: every 8 ticks, zero-sync)
        if run_norm_guard and self.tick % 8 == 0:
            self._enforce_weight_norms_t()

        return HierarchyTensorMetrics(
            fe_ext=fe_ext,
            fe_intero=fe_intero,
            fe_hier=fe_hier,
            modulator=modulator,
            cortical_entropy=cortical_ent,
            fast_delta_l=fast_delta_l,
            fast_delta_h=fast_delta_h,
            slow_delta=slow_delta,
            predicted_sensory=x_hat,
            is_dreaming=is_dreaming,
        )

    @torch.no_grad()
    def step(
        self,
        x_sens: torch.Tensor | None,
        intero: torch.Tensor,
        sensory_present: bool,
        prev_motor: torch.Tensor | None = None,
    ) -> HierarchyMetrics:
        """Backward-compatible wrapper returning Python float metrics (single batched sync)."""
        m = self.step_tensors(x_sens, intero, sensory_present, prev_motor=prev_motor)
        vals = torch.stack([
            m.fe_ext, m.fe_intero, m.fe_hier, m.modulator,
            m.cortical_entropy, m.fast_delta_l, m.fast_delta_h, m.slow_delta,
        ]).detach().to("cpu", dtype=torch.float32).tolist()
        return HierarchyMetrics(
            fe_ext=float(vals[0]),
            fe_intero=float(vals[1]),
            fe_hier=float(vals[2]),
            modulator=float(vals[3]),
            cortical_entropy=float(vals[4]),
            fast_delta_l=float(vals[5]),
            fast_delta_h=float(vals[6]),
            slow_delta=float(vals[7]),
            predicted_sensory=m.predicted_sensory,
            is_dreaming=m.is_dreaming,
        )

    @torch.no_grad()
    def max_weight_norm_t(self) -> torch.Tensor:
        return torch.stack([
            self.W_L0.norm(dim=-1).max(),
            self.W_HL.norm(dim=-1).max(),
            self.R_L.norm(dim=-1).max(),
            self.W_eff.norm(dim=-1).max(),
            self.cortex_L.max_norm_t(),
            self.cortex_H.max_norm_t(),
        ]).max()

    def max_weight_norm(self) -> float:
        return float(self.max_weight_norm_t().item())

    def state_dict(self) -> dict:
        return {
            "W_L0": self.W_L0.clone(),
            "W_0L": self.W_0L.clone(),
            "W_HL": self.W_HL.clone(),
            "R_L": self.R_L.clone(),
            "R_H": self.R_H.clone(),
            "W_eff": self.W_eff.clone(),
            "e_L0": self.e_L0.clone(),
            "e_HL": self.e_HL.clone(),
            "e_RL": self.e_RL.clone(),
            "e_eff": self.e_eff.clone(),
            "z_L": self.z_L.clone(),
            "z_H": self.z_H.clone(),
            "z_L_prev": self.z_L_prev.clone(),
            "z_H_prev": self.z_H_prev.clone(),
            "fe_ext_ema": float(self.fe_ext_ema_t.item()),
            "tick": self.tick,
            "cortex_L": self.cortex_L.state_dict(),
            "cortex_H": self.cortex_H.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        for k in ("W_L0", "W_0L", "W_HL", "R_L", "R_H", "e_L0", "e_HL", "e_RL", "z_L", "z_H", "z_L_prev", "z_H_prev"):
            getattr(self, k).copy_(state[k])
        # Backward-compatible loading for pre-WP-2.1 checkpoints without W_eff / e_eff
        if "W_eff" in state:
            self.W_eff.copy_(state["W_eff"])
        if "e_eff" in state:
            self.e_eff.copy_(state["e_eff"])
        self.fe_ext_ema_t.fill_(float(state["fe_ext_ema"]))
        self.tick = int(state["tick"])
        self.cortex_L.load_state_dict(state["cortex_L"])
        self.cortex_H.load_state_dict(state["cortex_H"])
