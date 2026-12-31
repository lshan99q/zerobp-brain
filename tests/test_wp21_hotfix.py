"""WP-2.1 Unit & Static Audit Tests: Efference Copy, Neck Comfort, Goldilocks Curiosity, Vestibular Dizziness, Zero-Sync."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import torch

from brain import BrainConfig, LivingBrain
from contracts import SensoryPacket

REPO = Path(__file__).resolve().parents[1]


def test_efference_copy_affects_prediction_and_backward_compat_checkpoint(tmp_path: Path) -> None:
    """W_eff must make prediction action-conditioned and load pre-WP-2.1 checkpoints cleanly."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=64, device="cpu", seed=123)
    b1 = LivingBrain(cfg)
    b2 = LivingBrain(cfg)

    x = torch.randn(64, generator=torch.Generator().manual_seed(7))
    intero = torch.tensor([1.0, 1.0, 1.0, 0.7])
    m_zero = torch.zeros(cfg.motor_dim)
    m_turn = torch.tensor([1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0])

    met1 = b1.hierarchy.step_tensors(x, intero, sensory_present=True, prev_motor=m_zero)
    met2 = b2.hierarchy.step_tensors(x, intero, sensory_present=True, prev_motor=m_turn)

    pred_diff = float((met1.predicted_sensory - met2.predicted_sensory).abs().max().item())
    z_diff = float((b1.hierarchy.z_L - b2.hierarchy.z_L).abs().max().item())
    assert pred_diff > 1e-3, f'Efference copy did not alter predicted_sensory (diff={pred_diff})'
    assert z_diff > 1e-3, f'Efference copy did not alter z_L dynamics (diff={z_diff})'
    assert float(b2.hierarchy.W_eff.norm(dim=-1).max().item()) <= cfg.max_weight_norm + 1e-4

    # Simulate loading a legacy WP-2 checkpoint missing W_eff, e_eff, prev_motor, yaw_spin_ema
    ckpt = tmp_path / 'legacy_wp2.pt'
    b1.save_checkpoint(ckpt)
    raw = torch.load(ckpt, map_location='cpu', weights_only=False)
    raw['hierarchy'].pop('W_eff', None)
    raw['hierarchy'].pop('e_eff', None)
    raw['motor'].pop('yaw_spin_ema', None)
    raw.pop('prev_motor', None)
    torch.save(raw, ckpt)

    b3 = LivingBrain(cfg)
    b3.load_checkpoint(ckpt)
    assert b3.hierarchy.tick == b1.hierarchy.tick
    assert float(b3._prev_motor.abs().max().item()) == 0.0


def test_neck_comfort_discomfort_and_horizon_recovery() -> None:
    """Staring at zenith (-0.95) increases neck strain & naturally returns pitch toward horizon."""
    cfg = BrainConfig.v100_minecraft_720p(device="cpu", dtype="float32", seed=42)
    b = LivingBrain(cfg)

    # Rich synthetic terrain frame
    gen = torch.Generator().manual_seed(9)
    fov = torch.rand(3, 64, 64, generator=gen)
    per = torch.rand(3, 36, 64, generator=gen)
    delta = torch.zeros(1, 36, 64)
    intero = torch.tensor([1.0, 1.0, 1.0, 0.7])

    # Compare effective interoceptive FE at horizon vs staring straight up
    p_horizon = torch.zeros(8)
    p_sky = torch.tensor([-0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    _, tel_h = b.step(SensoryPacket(True, vision_fovea=fov, vision_periph=per, vision_delta=delta, proprio=p_horizon, intero=intero))
    _, tel_s = b.step(SensoryPacket(True, vision_fovea=fov, vision_periph=per, vision_delta=delta, proprio=p_sky, intero=intero))
    assert tel_s.free_energy_intero > tel_h.free_energy_intero + 0.5

    # Closed-loop 300-tick pitch simulation starting from staring straight up (pitch=-85 deg)
    b_sim = LivingBrain(cfg)
    pitch_deg = -85.0
    pitches: list[float] = []
    sky_fov = torch.tensor([0.48, 0.67, 1.0]).view(3, 1, 1).expand(3, 64, 64).clone()
    sky_per = torch.tensor([0.48, 0.67, 1.0]).view(3, 1, 1).expand(3, 36, 64).clone()
    for t in range(300):
        pn = max(-1.0, min(1.0, pitch_deg / 90.0))
        is_sky = pitch_deg < -40.0
        cur_fov = sky_fov if is_sky else fov
        cur_per = sky_per if is_sky else per
        prop = torch.tensor([pn, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        cmd, tel = b_sim.step(SensoryPacket(True, vision_fovea=cur_fov, vision_periph=cur_per, vision_delta=delta, proprio=prop, intero=intero, tick_id=t))
        pitch_deg = max(-89.0, min(89.0, pitch_deg + cmd.d_pitch * 3.0))
        if t >= 150:
            pitches.append(pitch_deg / 90.0)
    mean_pitch = sum(pitches) / len(pitches)
    assert abs(mean_pitch) < 0.35, f'Pitch failed to recover toward horizon: mean_pitch_norm={mean_pitch:.3f}'


def test_goldilocks_curiosity_penalizes_blank_blue_sky() -> None:
    """Blank blue sky (vis_richness < 0.06) incurs boredom discomfort vs rich terrain (>= 0.08)."""
    cfg = BrainConfig.v100_minecraft_720p(device="cpu", dtype="float32", seed=17)
    b_sky = LivingBrain(cfg)
    b_ter = LivingBrain(cfg)

    sky_fov = torch.tensor([0.48, 0.67, 1.0]).view(3, 1, 1).expand(3, 64, 64).clone()
    sky_per = torch.tensor([0.48, 0.67, 1.0]).view(3, 1, 1).expand(3, 36, 64).clone()
    gen = torch.Generator().manual_seed(21)
    ter_fov = torch.rand(3, 64, 64, generator=gen)
    ter_per = torch.rand(3, 36, 64, generator=gen)
    delta = torch.zeros(1, 36, 64)
    prop = torch.zeros(8)
    intero = torch.tensor([1.0, 1.0, 1.0, 0.7])

    _, tel_sky = b_sky.step(SensoryPacket(True, vision_fovea=sky_fov, vision_periph=sky_per, vision_delta=delta, proprio=prop, intero=intero))
    _, tel_ter = b_ter.step(SensoryPacket(True, vision_fovea=ter_fov, vision_periph=ter_per, vision_delta=delta, proprio=prop, intero=intero))

    assert tel_sky.vis_richness < cfg.vis_richness_bore
    assert tel_ter.vis_richness >= cfg.vis_richness_good
    assert tel_sky.free_energy_intero > tel_ter.free_energy_intero + 0.20


def test_vestibular_dizziness_and_camera_bias_decay() -> None:
    """Sustained unidirectional yaw spin raises dizziness discomfort and camera weights gently regress."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=64, device="cpu", seed=33)
    b = LivingBrain(cfg)
    z_L = torch.randn(cfg.d_L)
    z_H = torch.randn(cfg.d_H)

    # Inject artificial sustained spin into yaw_spin_ema and check fe_intero_eff rises
    b.motor.yaw_spin_ema_t.fill_(0.0)
    _, fe_calm, _ = b.motor.step_tensors(z_L, z_H, 0.5, 0.02, 0.1, False, pitch_norm=0.0)
    b.motor.yaw_spin_ema_t.fill_(0.9)
    _, fe_dizzy, _ = b.motor.step_tensors(z_L, z_H, 0.5, 0.02, 0.1, False, pitch_norm=0.0)
    assert float(fe_dizzy.item()) > float(fe_calm.item()) + 0.30

    # Confirm camera weight decay gently shrinks extreme unidirectional bias when eta_motor=0
    b.cfg.eta_motor = 0.0
    b.motor.W_motor[:, 0].fill_(0.5)
    norm_before = float(b.motor.W_motor[:, 0].norm().item())
    for _ in range(100):
        b.motor.step_tensors(z_L, z_H, 0.5, 0.02, 0.1, False, pitch_norm=0.0)
    norm_after = float(b.motor.W_motor[:, 0].norm().item())
    assert norm_after < norm_before * 0.97


def test_hot_path_zero_item_sync_and_zero_backward_audit() -> None:
    """Verify hot-path GPU step functions contain 0 .item()/.cpu() calls and repo has 0 .backward()/torch.optim."""
    hot_functions = {
        'brain/homeostasis.py': {'normalize_rows_t_', 'cortical_normalized_entropy_t', '__call__'},
        'brain/cortex_bdh.py': {'encode', 'predict', 'residual', 'update_fast_t', 'max_norm_t'},
        'brain/hierarchy_pc.py': {'_soft_rms_bound_', '_enforce_weight_norms_t', 'step_tensors', 'max_weight_norm_t'},
        'brain/active_motor.py': {'step_tensors'},
        'brain/retina.py': {'_normalize_image', '_extract_streams', 'encode'},
    }
    sync_violations: list[str] = []
    for rel, fn_names in hot_functions.items():
        tree = ast.parse((REPO / rel).read_text(encoding='utf-8'), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr in ('item', 'cpu', 'tolist'):
                            sync_violations.append(f'{rel}:{node.name}:{sub.lineno}:.{sub.func.attr}()')
    assert not sync_violations, f'Hot-path GPU-CPU sync violations: {sync_violations}'

    # Static zero-backprop & zero-torch.optim audit across runtime dirs
    bp_hits: list[str] = []
    optim_hits: list[str] = []
    for d in ('brain', 'daemon', 'monitor', 'bridge', 'deploy'):
        pdir = REPO / d
        if not pdir.exists():
            continue
        for py in sorted(pdir.rglob('*.py')):
            tree = ast.parse(py.read_text(encoding='utf-8'), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'backward':
                    bp_hits.append(f'{py.relative_to(REPO)}:{node.lineno}')
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if 'torch.optim' in alias.name:
                            optim_hits.append(f'{py.relative_to(REPO)}:{node.lineno}')
                if isinstance(node, ast.ImportFrom) and node.module and 'torch.optim' in node.module:
                    optim_hits.append(f'{py.relative_to(REPO)}:{node.lineno}')
    assert not bp_hits, f'Forbidden .backward() calls: {bp_hits}'
    assert not optim_hits, f'Forbidden torch.optim imports: {optim_hits}'
