"""BDH Sparse Positive Cortex + O(1) Surprise-Gated Delta-Rule Fast Weights.

DNA borrowed from `pathwaycom/bdh` (`bdh.py`):
  - High-dimensional sparse positive cortical population (`ReLU` + k-WTA).
  - Softmax-free linear Hebbian associative memory.

Key upgrade for eternal 24x7 living brain:
  - Converts parallel `(QR @ KR^T) @ V` into a strictly O(1) recurrent fast-weight
    matrix `sigma` [n_heads, d_v, d_k] updated inline via Lyapunov-stable Delta Rule:
        sigma_t = (1 - alpha) * sigma_{t-1} + eta_eff * (v_t - sigma_{t-1} k_t) k_t^T
  - Zero global backpropagation, zero KV-cache growth, zero hot-path GPU-CPU sync.
"""

from __future__ import annotations

import math
from typing import Tuple
import torch

from brain.homeostasis import HomeostaticKWTA, cortical_normalized_entropy_t, normalize_rows_t_


class BDHPlasticCortex:
    """One sparse BDH cortical sheet with O(1) Delta-Rule associative fast memory."""

    def __init__(
        self,
        d_model: int,
        d_val: int,
        n_cortex: int,
        n_heads: int,
        target_sparsity: float = 0.05,
        homeo_lr: float = 0.08,
        homeo_ema: float = 0.02,
        fatigue_rate: float = 0.14,
        fatigue_decay: float = 0.85,
        eta_fast: float = 0.55,
        alpha_fast: float = 0.002,
        max_weight_norm: float = 2.5,
        error_deadzone: float = 1e-4,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> None:
        self.d_model = d_model
        self.d_val = d_val
        self.n_cortex = n_cortex
        self.n_heads = n_heads
        self.d_k = n_cortex // n_heads
        self.d_v = (d_val + n_heads - 1) // n_heads
        self.d_val_pad = self.d_v * n_heads

        self.eta_fast = eta_fast
        self.alpha_fast = alpha_fast
        self.max_weight_norm = max_weight_norm
        self.error_deadzone = error_deadzone
        self.device = torch.device(device)
        self.dtype = dtype

        # Slow structural cortical projection weights (no autograd)
        enc_scale = 1.0 / math.sqrt(d_model)
        dec_scale = 1.0 / math.sqrt(max(1, int(round(n_cortex * target_sparsity))))
        self.W_enc = (
            torch.randn((d_model, n_cortex), generator=generator, dtype=torch.float32) * enc_scale
        ).to(device=self.device, dtype=self.dtype)
        self.W_dec = (
            torch.randn((n_cortex, d_model), generator=generator, dtype=torch.float32) * dec_scale
        ).to(device=self.device, dtype=self.dtype)
        normalize_rows_t_(self.W_enc.T, max_weight_norm)
        normalize_rows_t_(self.W_dec, max_weight_norm)

        # O(1) constant-memory Hebbian fast-weight associative state
        self.sigma = torch.zeros(
            (n_heads, self.d_v, self.d_k), device=self.device, dtype=self.dtype
        )

        # Biological lateral inhibition & threshold homeostasis
        self.homeostasis = HomeostaticKWTA(
            n_neurons=n_cortex,
            target_sparsity=target_sparsity,
            homeo_lr=homeo_lr,
            homeo_ema=homeo_ema,
            fatigue_rate=fatigue_rate,
            fatigue_decay=fatigue_decay,
            device=self.device,
            dtype=self.dtype,
        )

        self.last_sparse = torch.zeros(n_cortex, device=self.device, dtype=self.dtype)
        self.last_keys = torch.zeros((n_heads, self.d_k), device=self.device, dtype=self.dtype)
        self.last_entropy_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self._zero_scalar = torch.zeros((), device=self.device, dtype=self.dtype)

    @property
    def last_entropy(self) -> float:
        return float(self.last_entropy_t.item())

    def _pad_val(self, v: torch.Tensor) -> torch.Tensor:
        if self.d_val_pad == self.d_val:
            return v.view(self.n_heads, self.d_v)
        padded = torch.zeros(self.d_val_pad, device=self.device, dtype=self.dtype)
        padded[: self.d_val] = v
        return padded.view(self.n_heads, self.d_v)

    @torch.no_grad()
    def encode(self, z: torch.Tensor, update_homeostasis: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project cortical state z -> sparse positive code s and unit-norm per-head keys k."""
        pre = torch.matmul(z, self.W_enc)
        sparse = self.homeostasis(pre, update_stats=update_homeostasis)
        keys = sparse.view(self.n_heads, self.d_k)
        norms = keys.norm(dim=-1, keepdim=True)
        keys = keys / (norms + 1e-6)

        self.last_sparse.copy_(sparse)
        self.last_keys.copy_(keys)
        self.last_entropy_t.copy_(cortical_normalized_entropy_t(sparse, self.homeostasis.k))
        return self.last_sparse, self.last_keys

    @torch.no_grad()
    def predict(self, keys: torch.Tensor | None = None) -> torch.Tensor:
        """O(1) associative readout v_hat = sigma @ k."""
        k = self.last_keys if keys is None else keys
        v_hat_h = torch.einsum("hvk,hk->hv", self.sigma, k)
        return v_hat_h.reshape(self.d_val_pad)[: self.d_val]

    @torch.no_grad()
    def residual(self, sparse: torch.Tensor | None = None) -> torch.Tensor:
        """BDH sparse-to-residual projection (normalized by active L2 norm)."""
        s = self.last_sparse if sparse is None else sparse
        s_norm = s / (s.norm() + 1e-6)
        return torch.matmul(s_norm, self.W_dec)

    @torch.no_grad()
    def update_fast_t(
        self,
        keys: torch.Tensor,
        v_target: torch.Tensor,
        modulator: torch.Tensor | float,
        plasticity_enabled: bool = True,
    ) -> torch.Tensor:
        """Zero-sync surprise-gated Delta-Rule inline fast-weight update (returns 0-D tensor)."""
        if not plasticity_enabled:
            return self._zero_scalar

        v_hat_h = torch.einsum("hvk,hk->hv", self.sigma, keys)
        v_tgt_h = self._pad_val(v_target)
        delta_h = v_tgt_h - v_hat_h
        err_mse = (delta_h * delta_h).mean()
        active = (err_mse >= self.error_deadzone).to(self.dtype)

        if isinstance(modulator, torch.Tensor):
            mod_t = modulator
        else:
            mod_t = torch.tensor(float(modulator), device=self.device, dtype=self.dtype)

        # Modulated learning rate strictly capped <= 0.95 for guaranteed contraction
        eta_eff = (self.eta_fast * (0.35 + 0.65 * mod_t)).clamp(max=0.95) * active
        alpha_eff = (self.alpha_fast * (0.5 + 0.5 * mod_t)) * active

        self.sigma.mul_(1.0 - alpha_eff)
        update = torch.einsum("hv,hk->hvk", delta_h, keys)
        self.sigma.add_(update * eta_eff)

        # Soft Frobenius norm guard against numerical drift over millions of ticks
        self.sigma.clamp_(-12.0, 12.0)
        return eta_eff * update.norm()

    @torch.no_grad()
    def update_fast(
        self,
        keys: torch.Tensor,
        v_target: torch.Tensor,
        modulator: torch.Tensor | float,
        plasticity_enabled: bool = True,
    ) -> float:
        return float(self.update_fast_t(keys, v_target, modulator, plasticity_enabled).item())

    @torch.no_grad()
    def decay_fast(self, factor: float = 0.998) -> None:
        """Gentle synaptic downscaling during sleep/dream consolidation."""
        self.sigma.mul_(factor)

    @torch.no_grad()
    def max_norm_t(self) -> torch.Tensor:
        return torch.maximum(
            torch.maximum(self.W_enc.norm(dim=0).max(), self.W_dec.norm(dim=1).max()),
            self.sigma.abs().max(),
        )

    def max_norm(self) -> float:
        return float(self.max_norm_t().item())

    def state_dict(self) -> dict:
        return {
            "W_enc": self.W_enc.clone(),
            "W_dec": self.W_dec.clone(),
            "sigma": self.sigma.clone(),
            "last_sparse": self.last_sparse.clone(),
            "last_keys": self.last_keys.clone(),
            "homeostasis": self.homeostasis.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.W_enc.copy_(state["W_enc"])
        self.W_dec.copy_(state["W_dec"])
        self.sigma.copy_(state["sigma"])
        self.last_sparse.copy_(state["last_sparse"])
        self.last_keys.copy_(state["last_keys"])
        self.homeostasis.load_state_dict(state["homeostasis"])
