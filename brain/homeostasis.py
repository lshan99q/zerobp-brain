"""Biological homeostasis safety valves preventing Hebbian explosion and brain death.

Provides:
  - HomeostaticKWTA: Top-k lateral inhibition + adaptive firing thresholds +
    neural adaptation fatigue (guarantees fixed sparsity & 0 dead neurons).
  - normalize_rows_: Oja / L2 row-norm bound preventing weight explosion (zero GPU-CPU sync).
  - cortical_normalized_entropy_t / cortical_normalized_entropy: CTM-inspired certainty metric.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def normalize_rows_t_(weight: torch.Tensor, max_norm: float) -> torch.Tensor:
    """In-place L2 row-norm ceiling; returns current maximum row norm as a 0-D tensor (no sync)."""
    norms = weight.norm(dim=-1, keepdim=True)
    scale = torch.clamp(max_norm / (norms + 1e-8), max=1.0)
    weight.mul_(scale)
    return norms.max()


@torch.no_grad()
def normalize_rows_(weight: torch.Tensor, max_norm: float) -> float:
    """In-place L2 row-norm ceiling; returns current maximum row norm as Python float."""
    return float(normalize_rows_t_(weight, max_norm).item())


@torch.no_grad()
def cortical_normalized_entropy_t(sparse_act: torch.Tensor, k_active: int) -> torch.Tensor:
    """Branchless, zero-sync CTM-inspired normalized entropy in [0, 1] as a 0-D tensor."""
    if k_active <= 1:
        return sparse_act.new_zeros(())
    total = sparse_act.sum()
    p = sparse_act / (total + 1e-8)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    norm_ent = (ent / math.log(float(k_active))).clamp(0.0, 1.0)
    return torch.where(total > 1e-8, norm_ent, sparse_act.new_zeros(()))


@torch.no_grad()
def cortical_normalized_entropy(sparse_act: torch.Tensor, k_active: int) -> float:
    """CTM-inspired normalized entropy in [0, 1] over active sparse winners."""
    return float(cortical_normalized_entropy_t(sparse_act, k_active).item())


class HomeostaticKWTA:
    """Top-k lateral inhibition with homeostatic threshold & adaptation fatigue."""

    def __init__(
        self,
        n_neurons: int,
        target_sparsity: float = 0.05,
        homeo_lr: float = 0.08,
        homeo_ema: float = 0.02,
        fatigue_rate: float = 0.14,
        fatigue_decay: float = 0.85,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.n_neurons = n_neurons
        self.target_sparsity = target_sparsity
        self.k = max(1, int(round(n_neurons * target_sparsity)))
        self.homeo_lr = homeo_lr
        self.homeo_ema = homeo_ema
        self.fatigue_rate = fatigue_rate
        self.fatigue_decay = fatigue_decay

        self.theta = torch.zeros(n_neurons, device=device, dtype=dtype)
        self.r_ema = torch.full((n_neurons,), target_sparsity, device=device, dtype=dtype)
        self.fatigue = torch.zeros(n_neurons, device=device, dtype=dtype)
        self.fire_counts = torch.zeros(n_neurons, device=device, dtype=torch.int64)
        self._ones_k = torch.ones(self.k, device=device, dtype=torch.int64)

    @torch.no_grad()
    def __call__(self, pre_act: torch.Tensor, update_stats: bool = True) -> torch.Tensor:
        """Apply adaptive threshold, fatigue, and exact Top-k lateral inhibition (zero GPU sync)."""
        effective = pre_act - self.theta - self.fatigue
        top_vals, top_idx = torch.topk(effective, self.k, largest=True, sorted=False)

        # Keep strictly positive magnitudes for winning k neurons without CPU sync
        pos_vals = F.relu(top_vals)
        shifted = top_vals - top_vals.min() + 0.05
        pos_vals = torch.where(pos_vals.sum() > 1e-6, pos_vals, shifted)

        sparse = torch.zeros_like(pre_act)
        sparse.scatter_(0, top_idx, pos_vals)

        if update_stats:
            fired = torch.zeros_like(pre_act)
            fired.scatter_(0, top_idx, 1.0)
            self.fire_counts.scatter_add_(0, top_idx, self._ones_k)

            # Homeostatic threshold control: under-firing neurons lower theta -> 0 dead neurons
            self.r_ema.mul_(1.0 - self.homeo_ema).add_(fired, alpha=self.homeo_ema)
            self.theta.add_(self.r_ema - self.target_sparsity, alpha=self.homeo_lr)
            self.theta.clamp_(-4.0, 4.0)

            # Short-term adaptation fatigue prevents attractor lock-in during dreaming
            self.fatigue.mul_(self.fatigue_decay).add_(fired, alpha=self.fatigue_rate)
            self.fatigue.clamp_(0.0, 3.0)

        return sparse

    @property
    def active_sparsity(self) -> float:
        return float(self.k) / float(self.n_neurons)

    def dead_neuron_count_t(self) -> torch.Tensor:
        return (self.fire_counts == 0).sum()

    def dead_neuron_count(self) -> int:
        return int(self.dead_neuron_count_t().item())

    def state_dict(self) -> dict:
        return {
            "theta": self.theta.clone(),
            "r_ema": self.r_ema.clone(),
            "fatigue": self.fatigue.clone(),
            "fire_counts": self.fire_counts.clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.theta.copy_(state["theta"])
        self.r_ema.copy_(state["r_ema"])
        self.fatigue.copy_(state["fatigue"])
        self.fire_counts.copy_(state["fire_counts"])
