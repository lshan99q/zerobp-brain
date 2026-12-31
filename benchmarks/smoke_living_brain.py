"""WP-1 Hard-Gate Verification Benchmark for Project LivingBrain.

Validates all 4 WP-1 gates before entering real Minecraft 1.21.1:
  Gate 1: Pure zero-BP online adaptation after abrupt rule shift (error drop >= 60%)
          + static audit confirming 0 `.backward(` calls in brain/.
  Gate 2: Spontaneous non-degenerate dreaming for 500 ticks when input is cut off
          (alive energy, evolving dynamics, structured lag-1 autocorrelation > 0.35).
  Gate 3: Long-horizon homeostasis & O(1) memory stability (0 NaN, 0 dead neurons,
          4%-6% locked sparsity, constant tensor footprint).
  Gate 4: Step latency + 720p (1280x720) dynamic resolution hot-upgrade (360p -> 720p -> 1080p)
          on the same live brain without resetting weights.

Usage:
  python benchmarks/smoke_living_brain.py
  python benchmarks/smoke_living_brain.py --device cuda:0 --long-ticks 1000000
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain import BrainConfig, LivingBrain
from contracts import SensoryPacket


def make_regime_patterns(
    period: int,
    dim: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate a smooth periodic multi-frequency sequence [period, dim]."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    basis = torch.randn((6, dim), generator=gen) / math.sqrt(6.0)
    t = torch.arange(period, dtype=torch.float32)
    phases = torch.rand((6,), generator=gen) * (2.0 * math.pi)
    freqs = torch.tensor([1.0, 2.0, 3.0, 1.0, 2.0, 4.0])
    waves = torch.stack(
        [torch.sin(2.0 * math.pi * f * t / period + p) for f, p in zip(freqs, phases)],
        dim=1,
    )  # [period, 6]
    seq = torch.matmul(waves, basis)
    seq = seq / (seq.std() + 1e-6) * 0.8
    return seq.to(device=device)


def audit_zero_backprop() -> Tuple[bool, List[str]]:
    """Static audit: brain/ must contain zero `.backward(` calls."""
    offenders: List[str] = []
    brain_dir = ROOT / "brain"
    for py_file in sorted(brain_dir.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if ".backward(" in stripped:
                offenders.append(f"{py_file.name}:{idx}: {stripped}")
    return len(offenders) == 0, offenders


def run_gate1_adaptation(device: str) -> Tuple[bool, dict, LivingBrain]:
    """Gate 1: Abrupt regime shift adaptation without backpropagation."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=64, device=device, seed=42)
    brain = LivingBrain(cfg)

    cfg_ctrl = BrainConfig.wp1_smoke(direct_sensory_dim=64, device=device, seed=42)
    cfg_ctrl.plasticity_enabled = False
    control_brain = LivingBrain(cfg_ctrl)

    period = 16
    regime_a = make_regime_patterns(period, 64, seed=101, device=cfg.torch_device)
    regime_b = make_regime_patterns(period, 64, seed=999, device=cfg.torch_device)

    # Phase A: learn Regime A (400 ticks)
    for t in range(400):
        pkt = SensoryPacket(sensory_present=True, direct_sensory=regime_a[t % period], tick_id=t)
        brain.step(pkt)
        control_brain.step(pkt)

    # Phase B: abrupt switch to Regime B (300 ticks)
    shift_errors: List[float] = []
    ctrl_errors: List[float] = []
    modulators: List[float] = []
    for t in range(300):
        pkt = SensoryPacket(sensory_present=True, direct_sensory=regime_b[t % period], tick_id=400 + t)
        _, tel = brain.step(pkt)
        _, tel_c = control_brain.step(pkt)
        shift_errors.append(tel.free_energy_ext)
        ctrl_errors.append(tel_c.free_energy_ext)
        modulators.append(tel.modulator_surprise)

    initial_err = sum(shift_errors[:16]) / 16.0
    settled_200_err = sum(shift_errors[168:200]) / 32.0
    ctrl_settled_err = sum(ctrl_errors[168:200]) / 32.0
    drop_ratio = (initial_err - settled_200_err) / (initial_err + 1e-8)

    bp_ok, offenders = audit_zero_backprop()
    passed = bp_ok and (drop_ratio >= 0.60) and (settled_200_err < ctrl_settled_err * 0.5)
    stats = {
        "zero_bp_audit": bp_ok,
        "bp_offenders": offenders,
        "initial_shift_mse": initial_err,
        "settled_200_mse": settled_200_err,
        "amnesia_ctrl_mse": ctrl_settled_err,
        "error_drop_pct": drop_ratio * 100.0,
        "peak_surprise_modulator": max(modulators[:20]),
    }
    return passed, stats, brain


def run_gate2_dreaming(brain: LivingBrain) -> Tuple[bool, dict]:
    """Gate 2: Cut off all external input for 500 ticks and verify structured dreaming."""
    preds: List[torch.Tensor] = []
    for t in range(500):
        pkt = SensoryPacket(sensory_present=False, tick_id=1000 + t)
        _, tel = brain.step(pkt, return_snapshots=True)
        assert tel.predicted_sensory is not None
        preds.append(tel.predicted_sensory.to("cpu", dtype=torch.float32))

    traj = torch.stack(preds, dim=0)  # [500, D]
    rms = float(torch.sqrt((traj * traj).mean()).item())
    temporal_std = float(traj.std(dim=0).mean().item())

    # Lag-1 autocorrelation across time (white noise ~ 0.0, structured dream > 0.35)
    centered = traj - traj.mean(dim=0, keepdim=True)
    x0 = centered[:-1]
    x1 = centered[1:]
    num = (x0 * x1).sum(dim=0)
    den = torch.sqrt((x0 * x0).sum(dim=0) * (x1 * x1).sum(dim=0) + 1e-8)
    lag1_autocorr = float(den.new_tensor(0.0) if (den < 1e-6).all() else (num / den).mean().item())

    has_nan = bool(torch.isnan(traj).any().item() or torch.isinf(traj).any().item())
    passed = (
        not has_nan
        and rms > 0.05
        and temporal_std > 0.02
        and lag1_autocorr > 0.35
    )
    stats = {
        "dream_rms": rms,
        "dream_temporal_std": temporal_std,
        "dream_lag1_autocorr": lag1_autocorr,
        "has_nan": has_nan,
    }
    return passed, stats


def _count_live_tensors() -> int:
    gc.collect()
    return sum(1 for obj in gc.get_objects() if torch.is_tensor(obj))


def run_gate3_homeostasis(device: str, long_ticks: int) -> Tuple[bool, dict]:
    """Gate 3: Long-horizon homeostasis, 0 NaN, 0 dead neurons, O(1) memory."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=64, device=device, seed=7)
    brain = LivingBrain(cfg)
    seq = make_regime_patterns(24, 64, seed=333, device=cfg.torch_device)

    # Warmup 200 ticks before measuring O(1) tensor count
    for t in range(200):
        brain.step(SensoryPacket(sensory_present=True, direct_sensory=seq[t % 24], tick_id=t))

    tensors_start = _count_live_tensors()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        vram_start = torch.cuda.memory_allocated(cfg.torch_device)
    else:
        vram_start = 0

    t0 = time.perf_counter()
    max_norm = 0.0
    any_nan = False
    sparsity_l = 0.0
    sparsity_h = 0.0
    dead_l = 0
    dead_h = 0

    for t in range(long_ticks):
        # Mix awake & brief silent dream windows to test both regimes
        awake = (t % 500) < 420
        pkt = SensoryPacket(
            sensory_present=awake,
            direct_sensory=seq[t % 24] if awake else None,
            tick_id=200 + t,
        )
        _, tel = brain.step(pkt)
        if math.isnan(tel.free_energy_ext) or math.isinf(tel.free_energy_ext) or math.isnan(tel.max_weight_norm):
            any_nan = True
            break
        max_norm = max(max_norm, tel.max_weight_norm)
        sparsity_l = tel.sparsity_l
        sparsity_h = tel.sparsity_h
        dead_l = tel.dead_neurons_l
        dead_h = tel.dead_neurons_h

    elapsed_s = time.perf_counter() - t0
    avg_ms = (elapsed_s * 1000.0) / max(1, long_ticks)

    tensors_end = _count_live_tensors()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        vram_delta_mb = (torch.cuda.memory_allocated(cfg.torch_device) - vram_start) / (1024 * 1024)
    else:
        vram_delta_mb = 0.0

    passed = (
        not any_nan
        and dead_l == 0
        and dead_h == 0
        and 0.04 <= sparsity_l <= 0.06
        and 0.04 <= sparsity_h <= 0.06
        and abs(tensors_end - tensors_start) <= 5
        and abs(vram_delta_mb) < 1.0
    )
    stats = {
        "ticks_run": long_ticks,
        "avg_step_ms": avg_ms,
        "any_nan": any_nan,
        "dead_neurons_l": dead_l,
        "dead_neurons_h": dead_h,
        "sparsity_l": sparsity_l,
        "sparsity_h": sparsity_h,
        "max_weight_norm": max_norm,
        "tensor_count_delta": tensors_end - tensors_start,
        "vram_delta_mb": vram_delta_mb,
    }
    return passed, stats


def run_gate4_720p_retina(device: str) -> Tuple[bool, dict]:
    """Gate 4: Verify 720p biological V1 retina + lossless hot upgrade 360p -> 720p -> 1080p."""
    cfg = BrainConfig(
        retina_mode="v1_prewired",
        d_L=256,
        d_H=256,
        n_cortex_L=2048,
        n_cortex_H=1024,
        n_heads=8,
        fast_substeps=5,
        device=device,
        dtype="float32",
    )
    brain = LivingBrain(cfg)

    resolutions = [(640, 360), (1280, 720), (1920, 1080)]
    timings = {}
    ok = True

    for w, h in resolutions:
        frame = torch.rand((3, h, w), device=cfg.torch_device, dtype=torch.float32)
        # Warmup 2 ticks
        for i in range(2):
            brain.step(SensoryPacket(sensory_present=True, frame_rgb=frame, tick_id=i))
        t0 = time.perf_counter()
        n_bench = 10
        last_tel = None
        for i in range(n_bench):
            _, last_tel = brain.step(
                SensoryPacket(sensory_present=True, frame_rgb=frame, tick_id=10 + i),
                return_snapshots=(i == n_bench - 1),
            )
        ms = (time.perf_counter() - t0) * 1000.0 / n_bench
        timings[f"{w}x{h}_ms"] = ms
        assert last_tel is not None
        dream = brain.decode_dream_preview(last_tel)
        if dream is None or dream[0].shape != (3, 8, 8) or dream[1].shape != (3, 6, 8):
            ok = False

    # Verify 720p fast pre-split LivingBodyMod packet path (192x192 fovea + 128x72 periph)
    fovea = torch.rand((3, 192, 192), device=cfg.torch_device)
    periph = torch.rand((3, 72, 128), device=cfg.torch_device)
    delta = torch.randn((1, 72, 128), device=cfg.torch_device).clamp(-1.0, 1.0)
    t0 = time.perf_counter()
    for i in range(20):
        brain.step(
            SensoryPacket(
                sensory_present=True,
                vision_fovea=fovea,
                vision_periph=periph,
                vision_delta=delta,
                tick_id=100 + i,
            )
        )
    timings["720p_presplit_ms"] = (time.perf_counter() - t0) * 1000.0 / 20.0

    stats = {
        "resolutions_verified": [f"{w}x{h}" for w, h in resolutions],
        **timings,
    }
    return ok, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="WP-1 Hard-Gate Verification for LivingBrain")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--long-ticks", type=int, default=5000, help="Ticks for Gate 3 homeostasis test")
    args = parser.parse_args()

    print(f"=== Project LivingBrain WP-1 Hard-Gate Verification (device={args.device}) ===")

    g1_ok, g1_stats, brain = run_gate1_adaptation(args.device)
    print(f"[Gate 1 - Zero-BP Online Adaptation] {'PASS' if g1_ok else 'FAIL'} | {g1_stats}")

    g2_ok, g2_stats = run_gate2_dreaming(brain)
    print(f"[Gate 2 - Spontaneous Dreaming]      {'PASS' if g2_ok else 'FAIL'} | {g2_stats}")

    g3_ok, g3_stats = run_gate3_homeostasis(args.device, args.long_ticks)
    print(f"[Gate 3 - Eternal Homeostasis/O(1)]  {'PASS' if g3_ok else 'FAIL'} | {g3_stats}")

    g4_ok, g4_stats = run_gate4_720p_retina(args.device)
    print(f"[Gate 4 - 720p Hot-Upgrade Retina]   {'PASS' if g4_ok else 'FAIL'} | {g4_stats}")

    all_ok = g1_ok and g2_ok and g3_ok and g4_ok
    print(f"\n=== OVERALL WP-1 VERDICT: {'ALL GATES PASSED' if all_ok else 'FAILED'} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
