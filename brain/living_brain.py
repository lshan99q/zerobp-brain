"""Top-level autonomous LivingBrain runtime (zero-BP, O(1) VRAM, hot-upgradable retina, CUDA Graph accelerated)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Sequence, Tuple
import torch

from brain.active_motor import ActiveInferenceMotor
from brain.config import BrainConfig
from brain.hierarchy_pc import DualTimescalePCHierarchy
from brain.retina import RetinaV1
from brain.vocal_cortex import VocalCortex
from contracts.io_contract import BrainTelemetry, MotorCommand, SensoryPacket


class LivingBrain:
    """Always-on autonomous embodied micro-brain.

    Strict architectural invariants:
      1. Zero global backpropagation (`torch.no_grad()` everywhere).
      2. Strict O(1) tensor count and O(1) VRAM across unlimited ticks.
      3. Biological efference copy (`prev_motor` -> cortex prediction loop).
      4. Zero hot-path `.item()` syncs + optional CUDA Graph replay on Volta/CUDA GPUs
         eliminating Python per-kernel dispatch overhead (single batched GPU->CPU read per tick).
      5. Local zero-BP mirror-neuron imitation (`imitate_step`) with BDH sparse associative motor memory
         and slow-cortex basal ganglia sustained hold gates.
    """

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype

        self.retina = RetinaV1(cfg) if cfg.direct_sensory_dim is None else None
        self.hierarchy = DualTimescalePCHierarchy(cfg)
        self.motor = ActiveInferenceMotor(cfg)
        self.vocal = VocalCortex(cfg)
        self._default_intero = torch.tensor(
            cfg.intero_setpoint, device=self.device, dtype=self.dtype
        )
        self._zero_audio = torch.zeros(cfg.d_audio, device=self.device, dtype=self.dtype)
        self._zero_proprio = torch.zeros(cfg.d_proprio, device=self.device, dtype=self.dtype)
        self._zero_scalar = torch.zeros((), device=self.device, dtype=self.dtype)
        self._neg_one_scalar = torch.full((), -1.0, device=self.device, dtype=self.dtype)
        # Biological efference copy buffer: motor vector emitted on previous tick
        self._prev_motor = torch.zeros(cfg.motor_dim, device=self.device, dtype=self.dtype)

        # CUDA Graph state (awake core step + norm enforcement + imitation core)
        self._use_cuda_graph: bool = self.device.type == "cuda" and torch.cuda.is_available()
        self._cg_ready: bool = False
        self._cg_warmup_count: int = 0
        self._cg_plasticity_flag: bool = cfg.plasticity_enabled
        self._cg_has_vision_flag: bool = cfg.direct_sensory_dim is None
        self._cg_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_norm_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_in_x: Optional[torch.Tensor] = None
        self._cg_in_intero: Optional[torch.Tensor] = None
        self._cg_in_audio: Optional[torch.Tensor] = None
        self._cg_in_pitch: Optional[torch.Tensor] = None
        self._cg_in_vy: Optional[torch.Tensor] = None
        self._cg_in_water: Optional[torch.Tensor] = None
        self._cg_in_hspeed: Optional[torch.Tensor] = None
        self._cg_in_ground: Optional[torch.Tensor] = None
        self._cg_in_rich: Optional[torch.Tensor] = None
        self._cg_out_packed: Optional[torch.Tensor] = None
        self._cg_out_pred: Optional[torch.Tensor] = None

        # Separate CUDA Graph state for zero-BP mirror imitation
        self._cg_imi_ready: bool = False
        self._cg_imi_warmup_count: int = 0
        self._cg_imi_key: Optional[Tuple[bool, bool]] = None
        self._cg_imi_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_imi_norm_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_imi_in_x: Optional[torch.Tensor] = None
        self._cg_imi_in_intero: Optional[torch.Tensor] = None
        self._cg_imi_in_pitch: Optional[torch.Tensor] = None
        self._cg_imi_in_rich: Optional[torch.Tensor] = None
        self._cg_imi_in_act: Optional[torch.Tensor] = None
        self._cg_imi_in_ha: Optional[torch.Tensor] = None
        self._cg_imi_in_hu: Optional[torch.Tensor] = None
        self._cg_imi_out_packed: Optional[torch.Tensor] = None
        self._cg_imi_out_pred: Optional[torch.Tensor] = None

    def _invalidate_cuda_graphs(self) -> None:
        self._cg_ready = False
        self._cg_graph = None
        self._cg_norm_graph = None
        self._cg_imi_ready = False
        self._cg_imi_graph = None
        self._cg_imi_norm_graph = None

    @torch.no_grad()
    def reset_temporal_context(self) -> None:
        """Reset transient inter-frame context (between clips / GUI pauses) without touching learned weights."""
        if self.retina is not None:
            self.retina.reset_temporal_state()
        self._prev_motor.zero_()
        self.motor.motor_state.zero_()
        self.motor.hold_state.zero_()
        self.motor.yaw_spin_ema_t.zero_()
        self.motor.blocked_ema_t.zero_()
        self.vocal.reset_transient_state()

    @torch.no_grad()
    def _assemble_sensory(
        self, packet: SensoryPacket
    ) -> Tuple[
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        intero = (
            packet.intero.to(device=self.device, dtype=self.dtype).reshape(self.cfg.d_intero)
            if packet.intero is not None
            else self._default_intero
        )
        audio = (
            packet.audio_fft.to(device=self.device, dtype=self.dtype).reshape(self.cfg.d_audio)
            if packet.audio_fft is not None and packet.audio_fft.numel() == self.cfg.d_audio
            else self._zero_audio
        )
        if not packet.sensory_present:
            return (
                None,
                intero,
                self._zero_audio,
                self._zero_scalar,
                self._zero_scalar,
                self._zero_scalar,
                self._zero_scalar,
                self._zero_scalar,
                self._zero_scalar,
                False,
            )

        proprio = (
            packet.proprio.to(device=self.device, dtype=self.dtype).reshape(-1)
            if packet.proprio is not None
            else self._zero_proprio
        )
        pitch_norm = proprio[0].clamp(-1.0, 1.0) if proprio.numel() > 0 else self._zero_scalar
        vy = proprio[4] if proprio.numel() > 4 else self._zero_scalar
        horiz_speed = (
            torch.sqrt(proprio[3] * proprio[3] + proprio[5] * proprio[5] + 1e-8)
            if proprio.numel() > 5
            else self._zero_scalar
        )
        on_ground = proprio[6] if proprio.numel() > 6 else self._zero_scalar
        in_water = proprio[7] if proprio.numel() > 7 else self._zero_scalar

        if self.cfg.direct_sensory_dim is not None:
            if packet.direct_sensory is None:
                raise ValueError("direct_sensory_dim is set, but packet.direct_sensory is None")
            x = packet.direct_sensory.to(device=self.device, dtype=self.dtype).reshape(
                self.cfg.direct_sensory_dim
            )
            return x, intero, audio, pitch_norm, vy, in_water, horiz_speed, on_ground, self._zero_scalar, False

        assert self.retina is not None
        vis = self.retina.encode(packet)
        vis_richness = self.retina.last_vis_richness
        x = torch.cat([vis, audio, proprio, intero], dim=0)
        return x, intero, audio, pitch_norm, vy, in_water, horiz_speed, on_ground, vis_richness, True

    @torch.no_grad()
    def _core_awake_tensors(
        self,
        x_sens: torch.Tensor,
        intero: torch.Tensor,
        audio: torch.Tensor,
        pitch_norm: torch.Tensor,
        vy: torch.Tensor,
        in_water: torch.Tensor,
        horiz_speed: torch.Tensor,
        on_ground: torch.Tensor,
        vis_richness: torch.Tensor,
        has_vision: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync pure-GPU awake core step suitable for CUDA Graph capture."""
        metrics = self.hierarchy.step_tensors(
            x_sens=x_sens,
            intero=intero,
            sensory_present=True,
            prev_motor=self._prev_motor,
            run_norm_guard=False,
        )
        air_t = intero[2]
        motor_vec, fe_intero_eff, yaw_spin_ema = self.motor.step_tensors(
            z_L=self.hierarchy.z_L,
            z_H=self.hierarchy.z_H,
            modulator=metrics.modulator,
            fe_intero=metrics.fe_intero,
            fe_ext=metrics.fe_ext,
            is_dreaming=False,
            pitch_norm=pitch_norm,
            vis_richness=vis_richness,
            has_vision=has_vision,
            keys_L=self.hierarchy.cortex_L.last_keys,
            keys_H=self.hierarchy.cortex_H.last_keys,
            in_water=in_water,
            vy=vy,
            air=air_t,
            horiz_speed=horiz_speed,
            on_ground=on_ground,
        )
        speak_gate_t, speak_word_id_t, _ = self.vocal.step_tensors(
            z_H=self.hierarchy.z_H,
            keys_L=self.hierarchy.cortex_L.last_keys,
            keys_H=self.hierarchy.cortex_H.last_keys,
            audio_32=audio,
            intero=intero,
            modulator=metrics.modulator,
            fe_intero_eff=fe_intero_eff,
            fe_ext=metrics.fe_ext,
            is_dreaming=False,
        )
        self._prev_motor.copy_(motor_vec)
        packed = torch.cat([
            torch.stack([
                metrics.fe_ext,
                fe_intero_eff,
                metrics.fe_hier,
                metrics.modulator,
                metrics.cortical_entropy,
                metrics.fast_delta_l,
                metrics.fast_delta_h,
                metrics.slow_delta,
                self.hierarchy.max_weight_norm_t(),
                self.hierarchy.cortex_L.homeostasis.dead_neuron_count_t().to(self.dtype),
                self.hierarchy.cortex_H.homeostasis.dead_neuron_count_t().to(self.dtype),
                vis_richness,
                pitch_norm,
                yaw_spin_ema,
                self.motor.hold_state[0],
                self.motor.hold_state[1],
            ]),
            motor_vec.to(self.dtype),
            torch.stack([
                speak_gate_t,
                speak_word_id_t,
                in_water,
                air_t,
            ]),
        ])
        return packed, metrics.predicted_sensory

    @torch.no_grad()
    def _core_imitate_tensors(
        self,
        x_sens: torch.Tensor,
        intero: torch.Tensor,
        pitch_norm: torch.Tensor,
        vis_richness: torch.Tensor,
        target_action_8: torch.Tensor,
        hold_attack_t: torch.Tensor,
        hold_use_t: torch.Tensor,
        update_motor: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync pure-GPU mirror-neuron imitation core suitable for CUDA Graph capture."""
        metrics = self.hierarchy.step_tensors(
            x_sens=x_sens,
            intero=intero,
            sensory_present=True,
            prev_motor=self._prev_motor,
            run_norm_guard=False,
        )
        pred_10 = self.motor.imitate_tensors(
            z_L=self.hierarchy.z_L,
            z_H=self.hierarchy.z_H,
            keys_L=self.hierarchy.cortex_L.last_keys,
            keys_H=self.hierarchy.cortex_H.last_keys,
            target_action_8=target_action_8,
            hold_attack=hold_attack_t,
            hold_use=hold_use_t,
            modulator=metrics.modulator,
            plasticity_enabled=(self.cfg.plasticity_enabled and update_motor),
        )
        self._prev_motor.copy_(target_action_8)
        packed = torch.cat([
            torch.stack([
                metrics.fe_ext,
                metrics.fe_intero,
                metrics.fe_hier,
                metrics.modulator,
                metrics.cortical_entropy,
                metrics.fast_delta_l,
                metrics.fast_delta_h,
                metrics.slow_delta,
                self.hierarchy.max_weight_norm_t(),
                self.hierarchy.cortex_L.homeostasis.dead_neuron_count_t().to(self.dtype),
                self.hierarchy.cortex_H.homeostasis.dead_neuron_count_t().to(self.dtype),
                vis_richness,
                pitch_norm,
                self.motor.yaw_spin_ema_t,
                pred_10[self.cfg.motor_dim],
                pred_10[self.cfg.motor_dim + 1],
            ]),
            pred_10[: self.cfg.motor_dim].to(self.dtype),
            torch.stack([
                self._zero_scalar,
                self._neg_one_scalar,
                self._zero_scalar,
                intero[2],
            ]),
        ])
        return packed, metrics.predicted_sensory

    @torch.no_grad()
    def _capture_awake_graphs(
        self,
        x_sens: torch.Tensor,
        intero: torch.Tensor,
        audio: torch.Tensor,
        pitch_norm: torch.Tensor,
        vy: torch.Tensor,
        in_water: torch.Tensor,
        horiz_speed: torch.Tensor,
        on_ground: torch.Tensor,
        vis_richness: torch.Tensor,
        has_vision: bool,
    ) -> None:
        self._cg_in_x = x_sens.detach().clone()
        self._cg_in_intero = intero.detach().clone()
        self._cg_in_audio = audio.detach().clone()
        self._cg_in_pitch = pitch_norm.detach().clone()
        self._cg_in_vy = vy.detach().clone()
        self._cg_in_water = in_water.detach().clone()
        self._cg_in_hspeed = horiz_speed.detach().clone()
        self._cg_in_ground = on_ground.detach().clone()
        self._cg_in_rich = vis_richness.detach().clone()
        self._cg_plasticity_flag = self.cfg.plasticity_enabled
        self._cg_has_vision_flag = has_vision

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            p0, pred0 = self._core_awake_tensors(
                self._cg_in_x,
                self._cg_in_intero,
                self._cg_in_audio,
                self._cg_in_pitch,
                self._cg_in_vy,
                self._cg_in_water,
                self._cg_in_hspeed,
                self._cg_in_ground,
                self._cg_in_rich,
                has_vision,
            )
            self.hierarchy._enforce_weight_norms_t()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.hierarchy.tick -= 1
        self._cg_out_packed = torch.empty_like(p0)
        self._cg_out_pred = torch.empty_like(pred0)

        g = torch.cuda.CUDAGraph()
        g.register_generator_state(self.hierarchy._noise_gen)
        g.register_generator_state(self.motor._noise_gen)
        g.register_generator_state(self.vocal._noise_gen)
        with torch.cuda.graph(g):
            p_cap, pred_cap = self._core_awake_tensors(
                self._cg_in_x,
                self._cg_in_intero,
                self._cg_in_audio,
                self._cg_in_pitch,
                self._cg_in_vy,
                self._cg_in_water,
                self._cg_in_hspeed,
                self._cg_in_ground,
                self._cg_in_rich,
                has_vision,
            )
            self._cg_out_packed.copy_(p_cap)
            self._cg_out_pred.copy_(pred_cap)
        self.hierarchy.tick -= 1

        g_norm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_norm, pool=g.pool()):
            self.hierarchy._enforce_weight_norms_t()

        self._cg_graph = g
        self._cg_norm_graph = g_norm
        self._cg_ready = True

    @torch.no_grad()
    def _capture_imitate_graphs(
        self,
        x_sens: torch.Tensor,
        intero: torch.Tensor,
        pitch_norm: torch.Tensor,
        vis_richness: torch.Tensor,
        target_action_8: torch.Tensor,
        hold_attack_t: torch.Tensor,
        hold_use_t: torch.Tensor,
        update_motor: bool,
    ) -> None:
        self._cg_imi_in_x = x_sens.detach().clone()
        self._cg_imi_in_intero = intero.detach().clone()
        self._cg_imi_in_pitch = pitch_norm.detach().clone()
        self._cg_imi_in_rich = vis_richness.detach().clone()
        self._cg_imi_in_act = target_action_8.detach().clone()
        self._cg_imi_in_ha = hold_attack_t.detach().clone()
        self._cg_imi_in_hu = hold_use_t.detach().clone()
        self._cg_imi_key = (bool(self.cfg.plasticity_enabled), bool(update_motor))

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            p0, pred0 = self._core_imitate_tensors(
                self._cg_imi_in_x,
                self._cg_imi_in_intero,
                self._cg_imi_in_pitch,
                self._cg_imi_in_rich,
                self._cg_imi_in_act,
                self._cg_imi_in_ha,
                self._cg_imi_in_hu,
                update_motor,
            )
            self.hierarchy._enforce_weight_norms_t()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.hierarchy.tick -= 1
        self._cg_imi_out_packed = torch.empty_like(p0)
        self._cg_imi_out_pred = torch.empty_like(pred0)

        g = torch.cuda.CUDAGraph()
        g.register_generator_state(self.hierarchy._noise_gen)
        with torch.cuda.graph(g):
            p_cap, pred_cap = self._core_imitate_tensors(
                self._cg_imi_in_x,
                self._cg_imi_in_intero,
                self._cg_imi_in_pitch,
                self._cg_imi_in_rich,
                self._cg_imi_in_act,
                self._cg_imi_in_ha,
                self._cg_imi_in_hu,
                update_motor,
            )
            self._cg_imi_out_packed.copy_(p_cap)
            self._cg_imi_out_pred.copy_(pred_cap)
        self.hierarchy.tick -= 1

        g_norm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_norm, pool=g.pool()):
            self.hierarchy._enforce_weight_norms_t()

        self._cg_imi_graph = g
        self._cg_imi_norm_graph = g_norm
        self._cg_imi_ready = True

    def _unpack_outputs(
        self,
        packed: torch.Tensor,
        pred_sens: torch.Tensor,
        sensory_present: bool,
        is_dreaming: bool,
        dt_ms: float,
        return_snapshots: bool,
    ) -> Tuple[MotorCommand, BrainTelemetry]:
        vals = packed.detach().to("cpu", dtype=torch.float32).tolist()
        speak_gate = float(vals[24]) if len(vals) > 24 else 0.0
        speak_word_id = int(round(vals[25])) if len(vals) > 25 else -1
        in_water = float(vals[26]) if len(vals) > 26 else 0.0
        air_level = float(vals[27]) if len(vals) > 27 else 1.0
        cmd = MotorCommand(
            d_yaw=float(vals[16]),
            d_pitch=float(vals[17]),
            move_fb=float(vals[18]),
            move_lr=float(vals[19]),
            jump=float(vals[20]),
            sneak=float(vals[21]),
            attack=float(vals[22]),
            use=float(vals[23]),
            speak_word_id=speak_word_id,
            speak_gate=speak_gate,
        )
        telemetry = BrainTelemetry(
            tick=self.hierarchy.tick,
            sensory_present=sensory_present,
            free_energy_ext=float(vals[0]),
            free_energy_intero=float(vals[1]),
            free_energy_hier=float(vals[2]),
            modulator_surprise=float(vals[3]),
            cortical_entropy=float(vals[4]),
            sparsity_l=self.hierarchy.cortex_L.homeostasis.active_sparsity,
            sparsity_h=self.hierarchy.cortex_H.homeostasis.active_sparsity,
            fast_weight_delta_l=float(vals[5]),
            fast_weight_delta_h=float(vals[6]),
            slow_weight_delta=float(vals[7]),
            max_weight_norm=float(vals[8]),
            dead_neurons_l=int(round(vals[9])),
            dead_neurons_h=int(round(vals[10])),
            step_ms=dt_ms,
            is_dreaming=is_dreaming,
            vis_richness=float(vals[11]),
            pitch_norm=float(vals[12]),
            yaw_spin_ema=float(vals[13]),
            hold_attack=float(vals[14]),
            hold_use=float(vals[15]),
            speak_gate=speak_gate,
            speak_word_id=speak_word_id,
            in_water=in_water,
            air_level=air_level,
            predicted_sensory=pred_sens.detach().clone() if return_snapshots else None,
            z_h_snapshot=self.hierarchy.z_H.detach().clone() if return_snapshots else None,
        )
        return cmd, telemetry

    @torch.no_grad()
    def step(
        self,
        packet: SensoryPacket,
        return_snapshots: bool = False,
    ) -> Tuple[MotorCommand, BrainTelemetry]:
        """Advance the living brain by one biological tick (zero backprop, O(1) memory, 1 GPU sync)."""
        t0 = time.perf_counter()
        (
            x_sens,
            intero,
            audio,
            pitch_norm,
            vy,
            in_water,
            horiz_speed,
            on_ground,
            vis_richness,
            has_vision,
        ) = self._assemble_sensory(packet)
        is_dreaming = (not packet.sensory_present) or (x_sens is None)

        if not is_dreaming and self._use_cuda_graph:
            assert x_sens is not None
            if self._cg_ready and (
                self._cg_plasticity_flag != self.cfg.plasticity_enabled
                or self._cg_has_vision_flag != has_vision
            ):
                self._cg_ready = False
                self._cg_graph = None
                self._cg_norm_graph = None

            if not self._cg_ready and self.motor._has_prev and self._cg_warmup_count >= 2:
                try:
                    self._capture_awake_graphs(
                        x_sens,
                        intero,
                        audio,
                        pitch_norm,
                        vy,
                        in_water,
                        horiz_speed,
                        on_ground,
                        vis_richness,
                        has_vision,
                    )
                except Exception:
                    self._use_cuda_graph = False

            if self._cg_ready and self._cg_graph is not None:
                assert self._cg_in_x is not None and self._cg_in_intero is not None
                assert self._cg_in_audio is not None and self._cg_in_pitch is not None
                assert self._cg_in_vy is not None and self._cg_in_water is not None
                assert self._cg_in_hspeed is not None and self._cg_in_ground is not None
                assert self._cg_in_rich is not None
                assert self._cg_out_packed is not None and self._cg_out_pred is not None
                self._cg_in_x.copy_(x_sens)
                self._cg_in_intero.copy_(intero)
                self._cg_in_audio.copy_(audio)
                self._cg_in_pitch.copy_(pitch_norm)
                self._cg_in_vy.copy_(vy)
                self._cg_in_water.copy_(in_water)
                self._cg_in_hspeed.copy_(horiz_speed)
                self._cg_in_ground.copy_(on_ground)
                self._cg_in_rich.copy_(vis_richness)
                self.hierarchy.tick += 1
                self._cg_graph.replay()
                if self.hierarchy.tick % 8 == 0 and self._cg_norm_graph is not None:
                    self._cg_norm_graph.replay()
                packed = self._cg_out_packed
                pred_sens = self._cg_out_pred
            else:
                self._cg_warmup_count += 1
                packed, pred_sens = self._core_awake_tensors(
                    x_sens,
                    intero,
                    audio,
                    pitch_norm,
                    vy,
                    in_water,
                    horiz_speed,
                    on_ground,
                    vis_richness,
                    has_vision,
                )
                if self.hierarchy.tick % 8 == 0:
                    self.hierarchy._enforce_weight_norms_t()
        elif not is_dreaming:
            assert x_sens is not None
            packed, pred_sens = self._core_awake_tensors(
                x_sens,
                intero,
                audio,
                pitch_norm,
                vy,
                in_water,
                horiz_speed,
                on_ground,
                vis_richness,
                has_vision,
            )
            if self.hierarchy.tick % 8 == 0:
                self.hierarchy._enforce_weight_norms_t()
        else:
            metrics = self.hierarchy.step_tensors(
                x_sens=None,
                intero=intero,
                sensory_present=False,
                prev_motor=None,
                run_norm_guard=True,
            )
            motor_vec, fe_intero_eff, yaw_spin_ema = self.motor.step_tensors(
                z_L=self.hierarchy.z_L,
                z_H=self.hierarchy.z_H,
                modulator=metrics.modulator,
                fe_intero=metrics.fe_intero,
                fe_ext=metrics.fe_ext,
                is_dreaming=True,
                pitch_norm=pitch_norm,
                vis_richness=vis_richness,
                has_vision=False,
                keys_L=self.hierarchy.cortex_L.last_keys,
                keys_H=self.hierarchy.cortex_H.last_keys,
            )
            speak_gate_t, speak_word_id_t, _ = self.vocal.step_tensors(
                z_H=self.hierarchy.z_H,
                keys_L=self.hierarchy.cortex_L.last_keys,
                keys_H=self.hierarchy.cortex_H.last_keys,
                audio_32=self._zero_audio,
                intero=intero,
                modulator=metrics.modulator,
                fe_intero_eff=fe_intero_eff,
                fe_ext=metrics.fe_ext,
                is_dreaming=True,
            )
            self._prev_motor.zero_()
            packed = torch.cat([
                torch.stack([
                    metrics.fe_ext,
                    fe_intero_eff,
                    metrics.fe_hier,
                    metrics.modulator,
                    metrics.cortical_entropy,
                    metrics.fast_delta_l,
                    metrics.fast_delta_h,
                    metrics.slow_delta,
                    self.hierarchy.max_weight_norm_t(),
                    self.hierarchy.cortex_L.homeostasis.dead_neuron_count_t().to(self.dtype),
                    self.hierarchy.cortex_H.homeostasis.dead_neuron_count_t().to(self.dtype),
                    vis_richness,
                    pitch_norm,
                    yaw_spin_ema,
                    self.motor.hold_state[0],
                    self.motor.hold_state[1],
                ]),
                motor_vec.to(self.dtype),
                torch.stack([
                    speak_gate_t,
                    speak_word_id_t,
                    self._zero_scalar,
                    intero[2],
                ]),
            ])
            pred_sens = metrics.predicted_sensory

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self._unpack_outputs(
            packed, pred_sens, packet.sensory_present, is_dreaming, dt_ms, return_snapshots
        )

    @torch.no_grad()
    def imitate_step(
        self,
        packet: SensoryPacket,
        human_action: torch.Tensor | Sequence[float] | MotorCommand,
        is_sustained_attack: bool | float = False,
        is_sustained_use: bool | float = False,
        *,
        update_motor: bool = True,
        return_snapshots: bool = False,
    ) -> Tuple[MotorCommand, BrainTelemetry]:
        """Zero-BP local mirror-neuron imitation step (full retina + PC hierarchy + sparse motor Delta-Rule).

        Returns (predicted_motor_before_update, telemetry_with_predicted_hold_gates).
        """
        t0 = time.perf_counter()
        x_sens, intero, _audio, pitch_norm, _vy, _in_water, _hs, _og, vis_richness, _ = self._assemble_sensory(packet)
        if x_sens is None:
            raise ValueError("imitate_step requires sensory_present=True and valid sensory payload")

        if isinstance(human_action, MotorCommand):
            target_action_8 = human_action.to_tensor(device=self.device, dtype=self.dtype)
        elif isinstance(human_action, torch.Tensor):
            target_action_8 = human_action.to(device=self.device, dtype=self.dtype).reshape(
                self.cfg.motor_dim
            )
        else:
            target_action_8 = torch.tensor(
                list(human_action), device=self.device, dtype=self.dtype
            ).reshape(self.cfg.motor_dim)

        ha_t = torch.tensor(float(is_sustained_attack), device=self.device, dtype=self.dtype)
        hu_t = torch.tensor(float(is_sustained_use), device=self.device, dtype=self.dtype)

        imi_key = (bool(self.cfg.plasticity_enabled), bool(update_motor))
        if self._use_cuda_graph:
            if self._cg_imi_ready and self._cg_imi_key != imi_key:
                self._cg_imi_ready = False
                self._cg_imi_graph = None
                self._cg_imi_norm_graph = None
                self._cg_imi_warmup_count = 0

            if not self._cg_imi_ready and self._cg_imi_warmup_count >= 2:
                try:
                    self._capture_imitate_graphs(
                        x_sens, intero, pitch_norm, vis_richness, target_action_8, ha_t, hu_t, update_motor
                    )
                except Exception:
                    self._use_cuda_graph = False

            if self._cg_imi_ready and self._cg_imi_graph is not None:
                assert self._cg_imi_in_x is not None and self._cg_imi_in_intero is not None
                assert self._cg_imi_in_pitch is not None and self._cg_imi_in_rich is not None
                assert self._cg_imi_in_act is not None and self._cg_imi_in_ha is not None
                assert self._cg_imi_in_hu is not None
                assert self._cg_imi_out_packed is not None and self._cg_imi_out_pred is not None
                self._cg_imi_in_x.copy_(x_sens)
                self._cg_imi_in_intero.copy_(intero)
                self._cg_imi_in_pitch.copy_(pitch_norm)
                self._cg_imi_in_rich.copy_(vis_richness)
                self._cg_imi_in_act.copy_(target_action_8)
                self._cg_imi_in_ha.copy_(ha_t)
                self._cg_imi_in_hu.copy_(hu_t)
                self.hierarchy.tick += 1
                self._cg_imi_graph.replay()
                if self.hierarchy.tick % 8 == 0 and self._cg_imi_norm_graph is not None:
                    self._cg_imi_norm_graph.replay()
                packed = self._cg_imi_out_packed
                pred_sens = self._cg_imi_out_pred
            else:
                self._cg_imi_warmup_count += 1
                packed, pred_sens = self._core_imitate_tensors(
                    x_sens, intero, pitch_norm, vis_richness, target_action_8, ha_t, hu_t, update_motor
                )
                if self.hierarchy.tick % 8 == 0:
                    self.hierarchy._enforce_weight_norms_t()
        else:
            packed, pred_sens = self._core_imitate_tensors(
                x_sens, intero, pitch_norm, vis_richness, target_action_8, ha_t, hu_t, update_motor
            )
            if self.hierarchy.tick % 8 == 0:
                self.hierarchy._enforce_weight_norms_t()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self._unpack_outputs(
            packed, pred_sens, True, False, dt_ms, return_snapshots
        )

    @torch.no_grad()
    def decode_dream_preview(self, telemetry: BrainTelemetry) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Decode fovea & periphery RGB dream preview from a telemetry snapshot."""
        if self.retina is None or telemetry.predicted_sensory is None:
            return None
        return self.retina.decode_dream_rgb(telemetry.predicted_sensory[: self.cfg.d_vis])

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist complete living state (slow weights, fast weights, efference copy, homeostasis, tick)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.__dict__,
                "hierarchy": self.hierarchy.state_dict(),
                "motor": self.motor.state_dict(),
                "vocal": self.vocal.state_dict(),
                "prev_motor": self._prev_motor.clone(),
            },
            p,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore complete living state without resetting memory (backward-compatible)."""
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.hierarchy.load_state_dict(payload["hierarchy"])
        self.motor.load_state_dict(payload["motor"])
        if "vocal" in payload:
            self.vocal.load_state_dict(payload["vocal"])
        else:
            # Graceful zero-init for pre-WP-3B checkpoints (preserves all VPT weights)
            self.vocal.load_state_dict({})
            self.vocal.reset_transient_state()
        if "prev_motor" in payload:
            self._prev_motor.copy_(payload["prev_motor"])
        else:
            self._prev_motor.zero_()
        self._invalidate_cuda_graphs()
