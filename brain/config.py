"""Configuration dataclasses and hardware-safe presets for Project LivingBrain."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple
import torch


RetinaMode = Literal["v1_prewired", "raw"]


@dataclass
class BrainConfig:
    """Hyperparameters for the zero-backprop, O(1)-memory LivingBrain core.

    Defaults target cloud 2x Tesla V100-SXM2-16GB (Volta sm_70, FP16/FP32 only)
    connected to persistent Minecraft 1.21.1 at 1280x720 (720p) @ 20Hz.
    """

    # --- Retina & Sensory Interface (Hot-Upgradable Resolution) ---
    retina_mode: RetinaMode = "v1_prewired"
    default_render_size: Tuple[int, int] = (1280, 720)   # 720p default
    default_fovea_size: int = 192                        # lossless center crop from 720p
    default_periph_size: Tuple[int, int] = (128, 72)     # 16:9 wide periphery
    d_vis: int = 768                                     # fixed optic-nerve fibers
    d_audio: int = 32
    d_proprio: int = 8
    d_intero: int = 4
    intero_setpoint: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.7)
    direct_sensory_dim: Optional[int] = None             # set for WP-1 synthetic stream

    # --- Dual-Timescale BDH x HRM Cortex ---
    d_L: int = 256
    d_H: int = 256
    n_cortex_L: int = 2048
    n_cortex_H: int = 1024
    n_heads: int = 8
    fast_substeps: int = 5
    tau_L: float = 2.0
    tau_H: float = 10.0
    dt: float = 0.5

    # --- Biological Homeostasis (Day-1 Safety Valves) ---
    target_sparsity: float = 0.05
    homeo_lr: float = 0.08
    homeo_ema: float = 0.02
    fatigue_rate: float = 0.14
    fatigue_decay: float = 0.85
    max_weight_norm: float = 2.5
    error_deadzone: float = 1e-4

    # --- Zero-BP Plasticity & MCPC Dreaming ---
    plasticity_enabled: bool = True
    eta_fast: float = 0.55
    alpha_fast: float = 0.002
    eta_slow: float = 0.004
    eta_consolidate: float = 0.001
    trace_decay: float = 0.75
    awake_noise_std: float = 0.015
    dream_noise_std: float = 0.09

    # --- Third-Factor Modulator & Active Inference Motor ---
    gamma_ext: float = 2.0
    gamma_intero: float = 4.0
    gamma_entropy: float = 0.5
    motor_dim: int = 8
    eta_motor: float = 0.015
    motor_damping: float = 0.35
    motor_explore_std: float = 0.18
    beta_curiosity: float = 0.25
    lambda_action_cost: float = 0.01
    # --- WP-2.1 Biological Neck Comfort, Goldilocks Curiosity & Vestibular Balance ---
    neck_comfort_threshold: float = 0.35
    neck_strain_weight: float = 0.60
    neck_recenter_gain: float = 0.08
    vis_richness_good: float = 0.08
    vis_richness_bore: float = 0.06
    boredom_penalty_weight: float = 0.35
    yaw_spin_ema_alpha: float = 0.08
    vestibular_dizzy_weight: float = 0.50
    camera_cost_multiplier: float = 2.5
    camera_weight_decay: float = 0.9995
    # --- WP-3A BDH Sparse Associative Motor Memory & Basal Ganglia Sustained Hold ---
    hold_dim: int = 2
    eta_motor_sparse: float = 0.22
    alpha_motor_sparse: float = 3e-6
    motor_sparse_max_val: float = 8.0
    # WP-3A+ scarce active-action positive-sample salience calibration (imitate_tensors only)
    imitate_pos_weight_jump: float = 3.5
    imitate_pos_weight_sneak: float = 2.5
    imitate_pos_weight_use: float = 2.5
    imitate_pos_weight_hold_use: float = 2.5
    motor_sparse_scale: float = 1.0
    eta_motor_imitate_slow: float = 0.025
    hold_gate_threshold: float = 0.55
    hold_damping_active: float = 0.08
    hold_camera_noise_damp: float = 0.50
    hold_drive_boost: float = 0.45
    motor_sparse_dream_decay: float = 0.9999
    eta_motor_consolidate: float = 0.0008
    # --- WP-3B Underwater Interoception, Brainstem Swim Reflex & Online Hold Decay ---
    water_vy_target: float = 0.06
    water_submerge_weight: float = 1.0
    water_reflex_gain: float = 1.8
    water_reflex_air_thresh: float = 0.95
    water_reflex_vy_thresh: float = 0.06
    b_hold_online_decay: float = 0.9998
    # --- WP-3C Motor & Vocal Tonic Bias Homeostasis (Anti-Lockup) ---
    b_motor_online_decay: float = 0.9995
    b_motor_imitate_decay: float = 0.9985
    b_motor_max_abs: float = 1.2
    eta_motor_bias: float = 0.008
    # --- WP-3B Unshackled Jump Bias, Dual-Timescale Eligibility & Blocked Exploration ---
    jump_rest_offset: float = -0.4
    jump_bias_min: float = -0.4
    trace_decay_slow: float = 0.94
    slow_trace_weight: float = 0.45
    blocked_explore_gain: float = 0.85
    blocked_discomfort_weight: float = 0.15
    # --- WP-3B Zero-BP 32-Word Infant Vocal Cortex ---
    vocal_vocab_size: int = 32
    vocal_refractory_ticks: int = 60
    vocal_gate_threshold: float = 0.65
    vocal_silence_bias: float = -2.35
    vocal_babble_std: float = 0.28
    vocal_echo_threshold: float = 0.50
    eta_vocal_echo: float = 0.30
    alpha_vocal_echo: float = 1e-4
    eta_vocal_slow: float = 0.02
    eta_vocal_social: float = 0.035
    eta_vocal_social_sparse: float = 0.14
    vocal_trace_decay: float = 0.97
    vocal_sparse_max_val: float = 6.0
    vocal_dream_consolidate: float = 0.001
    # --- WP-3C Vocal Bias Homeostasis & Per-Word Firing Fatigue ---
    b_vocal_online_decay: float = 0.9995
    b_vocal_max_abs: float = 1.2
    vocal_recall_conf_max: float = 1.5
    vocal_word_fatigue_step: float = 1.6
    vocal_word_fatigue_decay: float = 0.9975
    vocal_word_fatigue_max: float = 6.0
    vocal_effort_fatigue_weight: float = 0.65

    # --- Runtime & V100 Safety ---
    device: str = "cpu"
    dtype: str = "float32"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.dtype == "bfloat16":
            raise ValueError(
                "bfloat16 is forbidden by hardware contract (Tesla V100 sm_70 lacks native BF16)."
            )
        if self.dtype not in ("float32", "float16"):
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")
        if self.n_cortex_L % self.n_heads != 0 or self.n_cortex_H % self.n_heads != 0:
            raise ValueError("n_cortex_L and n_cortex_H must be divisible by n_heads")
        if not (0.0 < self.target_sparsity < 1.0):
            raise ValueError("target_sparsity must lie in (0, 1)")
        if not (0.0 <= self.eta_fast <= 0.98):
            raise ValueError("eta_fast must lie in [0, 0.98] for Lyapunov stability")
        if not (0.0 <= self.eta_motor_sparse <= 0.85):
            raise ValueError("eta_motor_sparse must lie in [0, 0.85] for Lyapunov stability")
        if not (0.0 <= self.eta_vocal_echo <= 0.85):
            raise ValueError("eta_vocal_echo must lie in [0, 0.85] for Lyapunov stability")

    @property
    def sensory_dim(self) -> int:
        if self.direct_sensory_dim is not None:
            return int(self.direct_sensory_dim)
        return self.d_vis + self.d_audio + self.d_proprio + self.d_intero

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float16 if self.dtype == "float16" else torch.float32

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @classmethod
    def wp1_smoke(cls, direct_sensory_dim: int = 64, device: str = "cpu", seed: int = 42) -> "BrainConfig":
        """Compact preset for rapid WP-1 zero-BP & dreaming verification on CPU/GPU."""
        return cls(
            direct_sensory_dim=direct_sensory_dim,
            d_L=128,
            d_H=128,
            n_cortex_L=1024,
            n_cortex_H=512,
            n_heads=8,
            fast_substeps=4,
            device=device,
            dtype="float32",
            seed=seed,
        )

    @classmethod
    def v100_minecraft_720p(cls, device: str = "cuda:0", dtype: str = "float32", seed: int = 42) -> "BrainConfig":
        """Full 24x7 Minecraft 1.21.1 720p cloud V100 preset (~18M synapses, <2GB VRAM)."""
        return cls(
            retina_mode="v1_prewired",
            default_render_size=(1280, 720),
            default_fovea_size=192,
            default_periph_size=(128, 72),
            d_vis=768,
            d_L=512,
            d_H=512,
            n_cortex_L=8192,
            n_cortex_H=4096,
            n_heads=8,
            fast_substeps=5,
            device=device,
            dtype=dtype,
            seed=seed,
        )
