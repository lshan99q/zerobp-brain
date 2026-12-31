"""Unit and hard-gate tests for Project LivingBrain WP-1."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from benchmarks.smoke_living_brain import (
    audit_zero_backprop,
    run_gate1_adaptation,
    run_gate2_dreaming,
    run_gate3_homeostasis,
    run_gate4_720p_retina,
)
from brain import BrainConfig, LivingBrain
from bridge import (
    decode_motor_command,
    decode_sensory_packet,
    encode_motor_command,
    encode_sensory_packet,
)
from contracts import MotorCommand, SensoryPacket


def test_zero_backprop_static_invariant() -> None:
    ok, offenders = audit_zero_backprop()
    assert ok, f"Found forbidden .backward() calls in brain/: {offenders}"


def test_v100_rejects_bfloat16() -> None:
    with pytest.raises(ValueError, match="bfloat16"):
        BrainConfig(dtype="bfloat16")


def test_binary_protocol_roundtrip_720p_and_1080p() -> None:
    for fovea_sz, periph_hw in [(192, (72, 128)), (288, (108, 192))]:
        pkt = SensoryPacket(
            sensory_present=True,
            vision_fovea=torch.rand((3, fovea_sz, fovea_sz)),
            vision_periph=torch.rand((3, periph_hw[0], periph_hw[1])),
            vision_delta=torch.randn((1, periph_hw[0], periph_hw[1])).clamp(-1.0, 1.0),
            audio_fft=torch.rand(32),
            proprio=torch.randn(8),
            intero=torch.tensor([0.9, 0.8, 1.0, 0.6]),
            tick_id=12345,
        )
        raw = encode_sensory_packet(pkt)
        dec = decode_sensory_packet(raw)
        assert dec.tick_id == 12345
        assert dec.sensory_present is True
        assert dec.vision_fovea is not None and dec.vision_fovea.shape == (3, fovea_sz, fovea_sz)
        assert dec.vision_periph is not None and dec.vision_periph.shape == (3, periph_hw[0], periph_hw[1])
        assert dec.vision_delta is not None and dec.vision_delta.shape == (1, periph_hw[0], periph_hw[1])
        assert dec.audio_fft is not None and dec.audio_fft.shape == (32,)
        assert dec.proprio is not None and dec.proprio.shape == (8,)
        assert dec.intero is not None and torch.allclose(dec.intero, pkt.intero, atol=1e-5)

    cmd = MotorCommand(d_yaw=0.25, d_pitch=-0.1, move_fb=0.8, move_lr=-0.2, jump=0.9, sneak=0.05, attack=0.1, use=0.6)
    tick_out, cmd_out = decode_motor_command(encode_motor_command(cmd, tick_id=77))
    assert tick_out == 77
    assert pytest.approx(cmd_out.d_yaw, abs=1e-5) == 0.25
    assert pytest.approx(cmd_out.use, abs=1e-5) == 0.6


def test_checkpoint_preserves_living_state(tmp_path: Path) -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=11)
    brain = LivingBrain(cfg)
    x = torch.randn(32)
    for t in range(30):
        brain.step(SensoryPacket(sensory_present=True, direct_sensory=x, tick_id=t))

    ckpt = tmp_path / "brain_state.pt"
    brain.save_checkpoint(ckpt)

    restored = LivingBrain(cfg)
    restored.load_checkpoint(ckpt)
    assert restored.hierarchy.tick == brain.hierarchy.tick
    assert torch.allclose(restored.hierarchy.z_L, brain.hierarchy.z_L)
    assert torch.allclose(restored.hierarchy.cortex_L.sigma, brain.hierarchy.cortex_L.sigma)


def test_raw_retina_mode_also_works_at_720p() -> None:
    cfg = BrainConfig(retina_mode="raw", d_L=128, d_H=128, n_cortex_L=1024, n_cortex_H=512, n_heads=8)
    brain = LivingBrain(cfg)
    frame = torch.rand((3, 720, 1280))
    cmd, tel = brain.step(SensoryPacket(sensory_present=True, frame_rgb=frame, tick_id=1), return_snapshots=True)
    assert -1.0 <= cmd.d_yaw <= 1.0
    assert 0.0 <= cmd.jump <= 1.0
    dream = brain.decode_dream_preview(tel)
    assert dream is not None and dream[0].shape == (3, 12, 12)


def test_active_motor_damping_and_pain_relief_plasticity() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=5)
    brain = LivingBrain(cfg)
    w_before = brain.motor.W_motor.clone()
    x = torch.randn(32)
    # High pain -> then pain relieved -> motor weights must update locally without backprop
    brain.step(SensoryPacket(sensory_present=True, direct_sensory=x, intero=torch.tensor([0.2, 0.2, 0.2, 0.5]), tick_id=1))
    brain.step(SensoryPacket(sensory_present=True, direct_sensory=x, intero=torch.tensor([1.0, 1.0, 1.0, 0.7]), tick_id=2))
    assert not torch.allclose(brain.motor.W_motor, w_before)


def test_wp1_all_hard_gates() -> None:
    g1_ok, g1_stats, brain = run_gate1_adaptation("cpu")
    assert g1_ok, f"Gate 1 failed: {g1_stats}"

    g2_ok, g2_stats = run_gate2_dreaming(brain)
    assert g2_ok, f"Gate 2 failed: {g2_stats}"

    g3_ok, g3_stats = run_gate3_homeostasis("cpu", long_ticks=2500)
    assert g3_ok, f"Gate 3 failed: {g3_stats}"

    g4_ok, g4_stats = run_gate4_720p_retina("cpu")
    assert g4_ok, f"Gate 4 failed: {g4_stats}"
