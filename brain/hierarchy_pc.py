"""Dual-timescale Temporal Predictive Coding hierarchy (HRM z_H/z_L + MCPC dreaming).

Unifies:
  - Fast lower cortex `z_L` (runs K_L substeps per world tick, small tau_L)
  - Slow upper cortex `z_H` (updates once per world tick, large tau_H)
  - Two BDH sparse plastic cortices (`cortex_L`: z_L -> x_sens, `cortex_H`: z_H -> z_L)
  - Local 3-factor Predictive Coding eligibility traces for slow consolidation
  - Monte Carlo biological noise (MCPC) driving spontaneous attractor dreaming when
    external sensory input is absent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch

from brain.config import BrainConfig
from brain.cortex_bdh import BDHPlasticCortex
from brain.homeostasis import normalize_rows_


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


def _soft_rms_bound(x: torch.Tensor, target_rms: float = 1.0, max_rms: float = 2.5) -> torch.Tensor:
    """Keep cortical state in a healthy critical regime without destroying direction."""
    rms = torch.sqrt((x * x).mean() + 1e-8)
    if float(rms.item()) > max_rms:
        return x * (max_rms / rms)
    if float(rms.item()) < 0.25 * target_rms:
        return x * (0.25 * target_rms / rms)
    return x


class DualTimescalePCHierarchy:
    """Two-level spatiotemporal predictive coding brain core (100% zero-backprop)."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        self.d_in = cfg.sensory_dim
        self.d_L = cfg.d_L
        self.d_H = cfg.d_H

        gen = torch.Generator(device="cpu")
        gen.manual_seed(cfg.seed)
        self._noise_gen = torch.Generator(device=self.device)
        self._noise_gen.manual_seed(cfg.seed + 1009)

        # Two BDH sparse cortices with O(1) Delta-Rule associative fast memory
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
            eta_fast=cfg.eta_fast * 0.7,
            alpha_fast=cfg.alpha_fast * 0.5,
            max_weight_norm=cfg.max_weight_norm,
            error_deadzone=cfg.error_deadzone,
            device=self.device,
            dtype=self.dtype,
            generator=gen,
        )

        # Slow structural weights (Predictive Coding generative & temporal transitions)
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

        self._enforce_weight_norms()

        # Eligibility traces for slow local consolidation (O(1) constant memory)
        self.e_L0 = torch.zeros_like(self.W_L0)
        self.e_HL = torch.zeros_like(self.W_HL)
        self.e_RL = torch.zeros_like(self.R_L)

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
        self.fe_ext_ema: float = 0.25
        self.tick: int = 0

    @torch.no_grad()
    def _enforce_weight_norms(self) -> float:
        m = max(
            normalize_rows_(self.W_L0, self.cfg.max_weight_norm),
            normalize_rows_(self.W_0L.T, self.cfg.max_weight_norm),
            normalize_rows_(self.W_HL, self.cfg.max_weight_norm),
            normalize_rows_(self.R_L, self.cfg.max_weight_norm * 0.8),
            normalize_rows_(self.R_H, self.cfg.max_weight_norm * 0.8),
        )
        return float(max(m, self.cortex_L.max_norm(), self.cortex_H.max_norm()))

    @torch.no_grad()
    def step(
        self,
        x_sens: torch.Tensor | None,
        intero: torch.Tensor,
        sensory_present: bool,
    ) -> HierarchyMetrics:
        """Advance continuous brain dynamics by one world tick (zero backprop)."""
        cfg = self.cfg
        self.tick += 1

        # 1) Pre-stimulus top-down + fast associative prediction of incoming sensory frame
        k_L_prev = self.cortex_L.last_keys
        k_H_prev = self.cortex_H.last_keys

        x_hat_slow = torch.matmul(self.z_L, self.W_L0)
        x_hat_fast = self.cortex_L.predict(k_L_prev)
        x_hat = x_hat_slow + x_hat_fast

        # 2) Compute local prediction errors & interoceptive homeostatic deviation
        fe_intero = float(((intero - self.intero_setpoint) ** 2).mean().item())
        is_dreaming = not sensory_present or x_sens is None

        if not is_dreaming:
            eps_0 = x_sens - x_hat
            fe_ext = float((eps_0 * eps_0).mean().item())
            rel_surprise = (fe_ext - self.fe_ext_ema) / (self.fe_ext_ema + 1e-4)
            self.fe_ext_ema = 0.96 * self.fe_ext_ema + 0.04 * fe_ext
        else:
            eps_0 = torch.zeros_like(x_hat)
            fe_ext = 0.0
            rel_surprise = -0.5  # calm low-external-surprise dreaming state

        cortical_ent = 0.5 * (self.cortex_L.last_entropy + self.cortex_H.last_entropy)
        mod_raw = (
            cfg.gamma_ext * max(-3.0, min(6.0, rel_surprise))
            + cfg.gamma_intero * fe_intero
            + cfg.gamma_entropy * cortical_ent
        )
        modulator = float(1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, mod_raw)))))

        # 3) Zero-BP inline local plasticity (Fast Delta-Rule + Slow Consolidation)
        fast_delta_l = 0.0
        fast_delta_h = 0.0
        slow_delta = 0.0

        if not is_dreaming:
            # Fast BDH Delta-Rule learns residual beyond slow neocortical prediction
            fast_target_0 = x_sens - x_hat_slow
            fast_delta_l = self.cortex_L.update_fast(
                k_L_prev, fast_target_0, modulator, plasticity_enabled=cfg.plasticity_enabled
            )

            # Slow local Predictive Coding update via eligibility trace
            if cfg.plasticity_enabled and fe_ext >= cfg.error_deadzone:
                norm_z = float((self.z_L * self.z_L).sum().item()) + 1.0
                self.e_L0.mul_(cfg.trace_decay).add_(torch.outer(self.z_L, eps_0), alpha=1.0 / norm_z)
                lr_s = cfg.eta_slow * (0.25 + 0.75 * modulator)
                self.W_L0.add_(self.e_L0, alpha=lr_s)
                slow_delta += float((lr_s * self.e_L0.norm()).item())
        elif cfg.plasticity_enabled:
            # Dream / sleep consolidation: trickle fast-weight associations into slow W_L0
            norm_z = float((self.z_L * self.z_L).sum().item()) + 1.0
            consol_grad = torch.outer(self.z_L, x_hat_fast) / norm_z
            self.W_L0.add_(consol_grad, alpha=cfg.eta_consolidate)
            self.cortex_L.decay_fast(0.999)
            self.cortex_H.decay_fast(0.999)
            slow_delta += float((cfg.eta_consolidate * consol_grad.norm()).item())

        # 4) Continuous autonomous state relaxation (K_L fast substeps on z_L, 1 slow on z_H)
        self.z_L_prev.copy_(self.z_L)
        self.z_H_prev.copy_(self.z_H)

        z_L_prior = torch.tanh(
            torch.matmul(self.z_H, self.W_HL)
            + torch.matmul(self.z_L_prev, self.R_L)
            + self.cortex_H.predict(k_H_prev)
        )

        # Sensory anchor vector: real world when awake, self-generated dream imagery when silent
        sensory_drive_vec = x_sens if not is_dreaming else x_hat.clamp(-3.0, 3.0)
        sensory_enc = torch.tanh(torch.matmul(sensory_drive_vec, self.W_0L))
        noise_std = cfg.dream_noise_std if is_dreaming else cfg.awake_noise_std
        step_L = cfg.dt / cfg.tau_L

        for _ in range(cfg.fast_substeps):
            eps_L = self.z_L - z_L_prior
            if not is_dreaming:
                # Bottom-up predictive error + direct sensory anchor + BDH sparse residual
                cur_pred_0 = torch.matmul(self.z_L, self.W_L0)
                bu_err = torch.matmul(x_sens - cur_pred_0, self.W_L0.T) / math.sqrt(self.d_in)
                sensory_pull = 0.65 * (sensory_enc - self.z_L) + 0.35 * bu_err
            else:
                # Spontaneous dreaming: self-imagery loop + BDH fatigue-driven attractor hopping
                sensory_pull = 0.25 * (sensory_enc - self.z_L)

            bdh_res = self.cortex_L.residual()
            noise = torch.randn(
                self.z_L.shape, generator=self._noise_gen, device=self.device, dtype=self.dtype
            ) * noise_std

            self.z_L.add_(
                -0.45 * eps_L + sensory_pull + 0.35 * bdh_res + noise,
                alpha=step_L,
            )
            self.z_L = _soft_rms_bound(self.z_L)

        # Encode updated z_L into BDH sparse code (updates homeostasis & fatigue once per tick)
        self.cortex_L.encode(self.z_L, update_homeostasis=True)

        # Hierarchical prediction error between fast z_L and slow z_H
        eps_L_final = self.z_L - z_L_prior
        fe_hier = float((eps_L_final * eps_L_final).mean().item())

        # Fast Delta-Rule update on slow cortex H predicting z_L from z_H_prev
        fast_delta_h = self.cortex_H.update_fast(
            k_H_prev,
            self.z_L - torch.tanh(torch.matmul(self.z_H_prev, self.W_HL)),
            modulator,
            plasticity_enabled=cfg.plasticity_enabled,
        )

        # Slow local predictive coding update for W_HL and temporal transition R_L
        if cfg.plasticity_enabled and fe_hier >= cfg.error_deadzone:
            norm_h = float((self.z_H_prev * self.z_H_prev).sum().item()) + 1.0
            norm_lp = float((self.z_L_prev * self.z_L_prev).sum().item()) + 1.0
            self.e_HL.mul_(cfg.trace_decay).add_(torch.outer(self.z_H_prev, eps_L_final), alpha=1.0 / norm_h)
            self.e_RL.mul_(cfg.trace_decay).add_(torch.outer(self.z_L_prev, eps_L_final), alpha=1.0 / norm_lp)
            lr_h = cfg.eta_slow * (0.3 + 0.7 * modulator)
            self.W_HL.add_(self.e_HL, alpha=lr_h)
            self.R_L.add_(self.e_RL, alpha=lr_h * 0.5)
            slow_delta += float((lr_h * (self.e_HL.norm() + 0.5 * self.e_RL.norm())).item())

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
        self.z_H = _soft_rms_bound(self.z_H)
        self.cortex_H.encode(self.z_H, update_homeostasis=True)

        # Periodic Oja / row-norm stabilization (cheap: every 8 ticks)
        if self.tick % 8 == 0:
            self._enforce_weight_norms()

        return HierarchyMetrics(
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

    def max_weight_norm(self) -> float:
        return float(
            max(
                self.W_L0.norm(dim=-1).max().item(),
                self.W_HL.norm(dim=-1).max().item(),
                self.R_L.norm(dim=-1).max().item(),
                self.cortex_L.max_norm(),
                self.cortex_H.max_norm(),
            )
        )

    def state_dict(self) -> dict:
        return {
            "W_L0": self.W_L0.clone(),
            "W_0L": self.W_0L.clone(),
            "W_HL": self.W_HL.clone(),
            "R_L": self.R_L.clone(),
            "R_H": self.R_H.clone(),
            "e_L0": self.e_L0.clone(),
            "e_HL": self.e_HL.clone(),
            "e_RL": self.e_RL.clone(),
            "z_L": self.z_L.clone(),
            "z_H": self.z_H.clone(),
            "z_L_prev": self.z_L_prev.clone(),
            "z_H_prev": self.z_H_prev.clone(),
            "fe_ext_ema": self.fe_ext_ema,
            "tick": self.tick,
            "cortex_L": self.cortex_L.state_dict(),
            "cortex_H": self.cortex_H.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        for k in ("W_L0", "W_0L", "W_HL", "R_L", "R_H", "e_L0", "e_HL", "e_RL", "z_L", "z_H", "z_L_prev", "z_H_prev"):
            getattr(self, k).copy_(state[k])
        self.fe_ext_ema = float(state["fe_ext_ema"])
        self.tick = int(state["tick"])
        self.cortex_L.load_state_dict(state["cortex_L"])
        self.cortex_H.load_state_dict(state["cortex_H"])
