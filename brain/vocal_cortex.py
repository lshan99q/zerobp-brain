"""Zero-BP 32-Word Infant Vocal Cortex (Echoic Delta-Rule + Social 3-Factor Reinforcement).

Completely local @torch.no_grad() submodule mounted inside LivingBrain:
  - Reuses cortex_L.last_keys, cortex_H.last_keys, slow state z_H, and interoception
  - Two outputs: speak_gate in [0, 1] (strong default silence + 60-tick refractory) & vocal_logits [32]
  - Rule 1 (Echoic Mirror Grounding): when audio_32[w] > 0.5, local Delta-Rule binds
    (keys_L, keys_H, z_H, intero) -> word w into M_vocal_L / M_vocal_H / W_vocal
  - Rule 2 (Social 3-Factor Reinforcement): speaking word w writes a long-decay eligibility
    trace (0.97^t ~ 3s window); subsequent interoceptive relief or social reply reinforces it.
Zero backpropagation, zero torch.optim, zero hot-path GPU-CPU sync, CUDA-Graph safe."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn.functional as F

from brain.config import BrainConfig
from brain.homeostasis import normalize_rows_t_


class VocalCortex:
    """Pure zero-BP sparse associative vocal cortex for 32 grounded proto-language primitives."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        self.vocab_size = int(cfg.vocal_vocab_size)
        self.n_heads = int(cfg.n_heads)
        self.d_k_L = int(cfg.n_cortex_L // cfg.n_heads)
        self.d_k_H = int(cfg.n_cortex_H // cfg.n_heads)
        self.ctx_dim = int(cfg.d_H + cfg.d_intero)

        self._noise_gen = torch.Generator(device=self.device).manual_seed(cfg.seed + 31337)

        # BDH sparse associative vocal memories [n_heads, V, d_k] (zero-initialized for backward compat)
        self.M_vocal_L = torch.zeros(
            (self.n_heads, self.vocab_size, self.d_k_L), device=self.device, dtype=self.dtype
        )
        self.M_vocal_H = torch.zeros(
            (self.n_heads, self.vocab_size, self.d_k_H), device=self.device, dtype=self.dtype
        )
        # Slow context -> vocal weights [d_H + d_intero, V] & tonic bias [V]
        self.W_vocal = torch.zeros((self.ctx_dim, self.vocab_size), device=self.device, dtype=self.dtype)
        self.b_vocal = torch.zeros(self.vocab_size, device=self.device, dtype=self.dtype)

        # Long-decay social eligibility traces (0.97^t ~ 3s social response window)
        self.e_vocal = torch.zeros_like(self.W_vocal)
        self.e_vocal_H = torch.zeros_like(self.M_vocal_H)

        # Pure GPU scalar states (CUDA-Graph safe, zero hot-path .item() sync)
        self.refractory_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self.heard_tension_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self.last_speak_gate_t = torch.zeros((), device=self.device, dtype=self.dtype)
        self.last_word_id_t = torch.full((), -1.0, device=self.device, dtype=self.dtype)
        self.last_logits = torch.zeros(self.vocab_size, device=self.device, dtype=self.dtype)
        # WP-3C: Per-word biological firing fatigue (sensory-specific vocal habituation)
        self.word_fatigue = torch.zeros(self.vocab_size, device=self.device, dtype=self.dtype)

        self._prev_fe_intero = torch.zeros((), device=self.device, dtype=self.dtype)
        self._prev_fe_ext = torch.zeros((), device=self.device, dtype=self.dtype)
        self._has_prev_t = torch.zeros((), device=self.device, dtype=self.dtype)

        # Preallocated constants for branchless GPU execution
        self._zero_scalar = torch.zeros((), device=self.device, dtype=self.dtype)
        self._neg_one_scalar = torch.full((), -1.0, device=self.device, dtype=self.dtype)
        self._refractory_val = torch.full(
            (), float(max(1, cfg.vocal_refractory_ticks)), device=self.device, dtype=self.dtype
        )
        self._vocab_indices = torch.arange(self.vocab_size, device=self.device, dtype=torch.long)

    @torch.no_grad()
    def reset_transient_state(self) -> None:
        """Clear transient refractory/tension/eligibility without touching learned vocal weights."""
        self.refractory_t.zero_()
        self.heard_tension_t.zero_()
        self.last_speak_gate_t.zero_()
        self.last_word_id_t.fill_(-1.0)
        self.e_vocal.zero_()
        self.e_vocal_H.zero_()
        self.word_fatigue.zero_()
        self._has_prev_t.zero_()

    @torch.no_grad()
    def compute_logits_clean(
        self, z_H: torch.Tensor, intero: torch.Tensor, keys_L: torch.Tensor, keys_H: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Noise-free forward vocal logits [V] from sparse BDH memories + slow context."""
        ctx = torch.cat([z_H, intero], dim=0)
        recall_L = torch.einsum("hvk,hk->hv", self.M_vocal_L, keys_L).mean(dim=0)
        recall_H = torch.einsum("hvk,hk->hv", self.M_vocal_H, keys_H).mean(dim=0)
        slow = torch.matmul(ctx, self.W_vocal) + self.b_vocal
        logits = 0.45 * recall_L + 0.55 * recall_H + slow
        return logits, ctx

    @torch.no_grad()
    def step_tensors(
        self,
        z_H: torch.Tensor,
        keys_L: torch.Tensor,
        keys_H: torch.Tensor,
        audio_32: torch.Tensor,
        intero: torch.Tensor,
        modulator: torch.Tensor,
        fe_intero_eff: torch.Tensor,
        fe_ext: torch.Tensor,
        is_dreaming: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync pure-GPU vocal tick returning (speak_gate_t, speak_word_id_t, vocal_logits)."""
        cfg = self.cfg
        logits_clean, ctx = self.compute_logits_clean(z_H, intero, keys_L, keys_H)

        # Dreaming: remain silent and gently consolidate sparse vocal memory into slow W_vocal
        if is_dreaming:
            self.refractory_t.copy_(F.relu(self.refractory_t - 1.0))
            self.heard_tension_t.mul_(0.90)
            self.word_fatigue.mul_(0.98)
            self.e_vocal.mul_(cfg.vocal_trace_decay)
            self.e_vocal_H.mul_(cfg.vocal_trace_decay)
            if cfg.plasticity_enabled:
                recall_H = torch.einsum("hvk,hk->hv", self.M_vocal_H, keys_H).mean(dim=0)
                slow = torch.matmul(ctx, self.W_vocal)
                ctx_norm = (ctx * ctx).sum() + 1.0
                self.W_vocal.add_(
                    torch.outer(ctx, recall_H - slow) * (cfg.vocal_dream_consolidate / ctx_norm)
                )
                normalize_rows_t_(self.W_vocal.T, cfg.max_weight_norm)
            self.last_logits.copy_(logits_clean)
            self.last_speak_gate_t.zero_()
            self.last_word_id_t.fill_(-1.0)
            return self.last_speak_gate_t, self.last_word_id_t, self.last_logits

        # Ensure audio vector aligns with vocab size
        aud = audio_32[: self.vocab_size]
        heard_mask = (aud > cfg.vocal_echo_threshold).to(self.dtype)
        has_heard = heard_mask.max()

        # WP-3C: Exponential recovery of per-word biological vocal fatigue
        self.word_fatigue.mul_(cfg.vocal_word_fatigue_decay)

        # --- Rule 2: 3-Factor Social Reinforcement on prior spoken utterance ---
        if cfg.plasticity_enabled:
            pain_relief = (self._prev_fe_intero - fe_intero_eff).clamp(-1.0, 1.0)
            social_lp = (self._prev_fe_ext - fe_ext).clamp(-0.5, 0.5)
            # Attenuate pure reply bonus under vocal fatigue to prevent unrewarded spam loops
            fatigue_sum = self.word_fatigue.sum()
            social_reply_bonus = (0.30 * has_heard) / (1.0 + fatigue_sum)
            social_signal = (
                (pain_relief + 0.35 * social_lp + social_reply_bonus).clamp(-1.0, 1.0)
                * self._has_prev_t
            )
            self.W_vocal.add_(self.e_vocal * (cfg.eta_vocal_social * social_signal))
            self.M_vocal_H.add_(self.e_vocal_H * (cfg.eta_vocal_social_sparse * social_signal))
            self.M_vocal_H.clamp_(-cfg.vocal_sparse_max_val, cfg.vocal_sparse_max_val)
            # Homeostatic tonic vocal bias relaxation (preserves context weights W_vocal & M_vocal)
            self.b_vocal.mul_(cfg.b_vocal_online_decay).clamp_(-cfg.b_vocal_max_abs, cfg.b_vocal_max_abs)
            normalize_rows_t_(self.W_vocal.T, cfg.max_weight_norm)

        self._prev_fe_intero.copy_(fe_intero_eff)
        self._prev_fe_ext.copy_(fe_ext)
        self._has_prev_t.fill_(1.0)

        # Decay long social eligibility traces (0.97^t ~ 3s window at 20Hz)
        self.e_vocal.mul_(cfg.vocal_trace_decay)
        self.e_vocal_H.mul_(cfg.vocal_trace_decay)

        # --- Rule 1: Echoic Mirror Grounding (Local Delta-Rule: heard word <-> current cortex keys) ---
        if cfg.plasticity_enabled:
            pred_probs = torch.sigmoid(logits_clean)
            delta_echo = (heard_mask - pred_probs) * has_heard
            eta_e = cfg.eta_vocal_echo * has_heard
            alpha_e = cfg.alpha_vocal_echo * has_heard
            self.M_vocal_L.mul_(1.0 - alpha_e)
            self.M_vocal_H.mul_(1.0 - alpha_e)
            self.M_vocal_L.add_(torch.einsum("v,hk->hvk", delta_echo, keys_L) * eta_e)
            self.M_vocal_H.add_(torch.einsum("v,hk->hvk", delta_echo, keys_H) * eta_e)
            self.M_vocal_L.clamp_(-cfg.vocal_sparse_max_val, cfg.vocal_sparse_max_val)
            self.M_vocal_H.clamp_(-cfg.vocal_sparse_max_val, cfg.vocal_sparse_max_val)

            ctx_norm = (ctx * ctx).sum() + 1.0
            slow_lr = cfg.eta_vocal_slow * has_heard
            self.W_vocal.add_(torch.outer(ctx, delta_echo) * (slow_lr / ctx_norm))
            self.b_vocal.add_(delta_echo * (0.25 * slow_lr)).clamp_(-cfg.b_vocal_max_abs, cfg.b_vocal_max_abs)
            normalize_rows_t_(self.W_vocal.T, cfg.max_weight_norm)

        # Refresh clean logits after echoic grounding; apply per-word firing fatigue & babbling exploration
        logits_post, _ = self.compute_logits_clean(z_H, intero, keys_L, keys_H)
        logits_eff = logits_post - self.word_fatigue
        babble_noise = (
            torch.randn(self.vocab_size, generator=self._noise_gen, device=self.device, dtype=self.dtype)
            * cfg.vocal_babble_std
        )
        logits_noisy = logits_eff + babble_noise
        self.last_logits.copy_(logits_post)

        # Update auditory social reply tension (peaks when companion speaks, decays gently)
        self.heard_tension_t.copy_(torch.maximum(self.heard_tension_t * 0.94, has_heard))

        # --- Output 1: speak_gate in [0, 1] with strong silence bias + refractory + vocal fatigue ---
        ready = (self.refractory_t <= 0.5).to(self.dtype)
        health_d = 1.0 - intero[0].clamp(0.0, 1.0)
        hunger_d = 1.0 - intero[1].clamp(0.0, 1.0)
        air_d = 1.0 - intero[2].clamp(0.0, 1.0)
        dark_d = F.relu(0.35 - intero[3].clamp(0.0, 1.0))
        intero_urgency = 1.6 * health_d + 1.2 * hunger_d + 1.6 * air_d + 0.9 * dark_d
        surprise_drive = F.relu(modulator - 0.55) * 1.4
        social_drive = self.heard_tension_t * 1.75
        recall_conf = (F.relu(logits_eff.max() - 0.35) * 0.85).clamp(max=cfg.vocal_recall_conf_max)
        vocal_effort_fatigue = cfg.vocal_effort_fatigue_weight * self.word_fatigue.sum().clamp(max=4.0)
        gate_noise = torch.randn((), generator=self._noise_gen, device=self.device, dtype=self.dtype)
        # Rare spontaneous infant babbling impulse (~1% tail) so quiet world still yields occasional words
        babble_impulse = F.relu(gate_noise - 2.35) * 1.7

        raw_gate = (
            cfg.vocal_silence_bias
            + intero_urgency
            + surprise_drive
            + social_drive
            + recall_conf
            + babble_impulse
            - vocal_effort_fatigue
        )
        speak_gate = torch.sigmoid(raw_gate) * ready
        fire = (speak_gate > cfg.vocal_gate_threshold).to(self.dtype)

        # --- Output 2: selected word ID (-1 when silent, 0..31 when gate opens) ---
        chosen_idx = torch.argmax(logits_noisy)
        word_id_t = torch.where(fire > 0.5, chosen_idx.to(self.dtype), self._neg_one_scalar)

        # Write eligibility trace & accumulate biological per-word firing fatigue (branchless)
        spoken_one_hot = (self._vocab_indices == chosen_idx).to(self.dtype) * fire
        self.word_fatigue.add_(spoken_one_hot * cfg.vocal_word_fatigue_step).clamp_(
            0.0, cfg.vocal_word_fatigue_max
        )
        ctx_norm = (ctx * ctx).sum() + 1.0
        self.e_vocal.add_(torch.outer(ctx, spoken_one_hot) / ctx_norm)
        self.e_vocal_H.add_(torch.einsum("v,hk->hvk", spoken_one_hot, keys_H))

        # Advance refractory counter and release heard tension upon replying
        next_ref = torch.where(fire > 0.5, self._refractory_val, F.relu(self.refractory_t - 1.0))
        self.refractory_t.copy_(next_ref)
        self.heard_tension_t.mul_(1.0 - 0.85 * fire)

        self.last_speak_gate_t.copy_(speak_gate)
        self.last_word_id_t.copy_(word_id_t)
        return self.last_speak_gate_t, self.last_word_id_t, self.last_logits

    def state_dict(self) -> dict:
        return {
            "M_vocal_L": self.M_vocal_L.clone(),
            "M_vocal_H": self.M_vocal_H.clone(),
            "W_vocal": self.W_vocal.clone(),
            "b_vocal": self.b_vocal.clone(),
            "e_vocal": self.e_vocal.clone(),
            "e_vocal_H": self.e_vocal_H.clone(),
            "word_fatigue": self.word_fatigue.clone(),
            "refractory": float(self.refractory_t.item()),
            "heard_tension": float(self.heard_tension_t.item()),
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        for name in ("M_vocal_L", "M_vocal_H", "W_vocal", "b_vocal", "e_vocal", "e_vocal_H", "word_fatigue"):
            tensor = getattr(self, name)
            if name in state and tuple(state[name].shape) == tuple(tensor.shape):
                tensor.copy_(state[name].to(device=self.device, dtype=self.dtype))
            else:
                tensor.zero_()
        self.refractory_t.fill_(float(state.get("refractory", 0.0)))
        self.heard_tension_t.fill_(float(state.get("heard_tension", 0.0)))
        self._has_prev_t.zero_()
