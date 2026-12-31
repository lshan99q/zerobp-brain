"""WP-3A unit tests: BDH sparse motor memory, basal ganglia sustained hold, zero-BP imitate_step, VPT alignment, backward compat, and AST redline audit."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import torch

from brain.config import BrainConfig
from brain.living_brain import LivingBrain
from contracts.io_contract import SensoryPacket
from scripts.vpt_dataset import (
    MAX_PITCH_DEG,
    MAX_YAW_DEG,
    parse_vpt_jsonl_rows,
    wrap_degrees,
)

REPO = Path(__file__).resolve().parents[1]


def _make_sparse_unit_keys(n_heads: int, d_k: int, active_offset: int, k_active: int = 4) -> torch.Tensor:
    keys = torch.zeros((n_heads, d_k), dtype=torch.float32)
    for h in range(n_heads):
        idx = [(active_offset + i) % d_k for i in range(k_active)]
        keys[h, idx] = 1.0 / (k_active ** 0.5)
    return keys


def test_bdh_sparse_motor_memory_anti_interference() -> None:
    """Distinct sparse BDH contexts recall distinct 10-DOF motor targets without overwriting each other."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=101)
    cfg.eta_motor_sparse = 0.50
    cfg.alpha_motor_sparse = 1e-5
    cfg.eta_motor_imitate_slow = 0.0  # isolate BDH sparse associative memory capacity
    brain = LivingBrain(cfg)
    motor = brain.motor
    motor.W_motor.zero_()
    motor.W_hold.zero_()

    z_L = torch.zeros(cfg.d_L)
    z_H = torch.zeros(cfg.d_H)

    # 4 distinct ecological scenes with orthogonal sparse BDH keys
    scenes = [
        # (offset, action_8, hold_attack, hold_use)
        # 0: facing tree trunk -> steady sustained mining (attack=1, hold_attack=1)
        (0, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), 1.0, 0.0),
        # 1: fell into water -> swim forward + jump
        (16, torch.tensor([0.2, -0.3, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 0.0, 0.0),
        # 2: open meadow -> walk forward + turn left
        (32, torch.tensor([-0.6, 0.1, 1.0, -0.5, 0.0, 0.0, 0.0, 0.0]), 0.0, 0.0),
        # 3: eating food -> sustained use (use=1, hold_use=1)
        (48, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]), 0.0, 1.0),
    ]

    # Train sequentially (scene 0 then 1 then 2 then 3) to test catastrophic interference resistance
    for offset, act, ha, hu in scenes:
        kL = _make_sparse_unit_keys(cfg.n_heads, motor.d_k_L, offset)
        kH = _make_sparse_unit_keys(cfg.n_heads, motor.d_k_H, offset)
        for _ in range(18):
            motor.imitate_tensors(z_L, z_H, kL, kH, act, ha, hu, modulator=1.0, plasticity_enabled=True)

    # Recall scene 0 (tree trunk) even after 3 other scenes were learned afterwards
    p0 = motor.predict_10_tensors(
        z_L, z_H,
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_L, 0),
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_H, 0),
    )
    p1 = motor.predict_10_tensors(
        z_L, z_H,
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_L, 16),
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_H, 16),
    )
    p2 = motor.predict_10_tensors(
        z_L, z_H,
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_L, 32),
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_H, 32),
    )
    p3 = motor.predict_10_tensors(
        z_L, z_H,
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_L, 48),
        _make_sparse_unit_keys(cfg.n_heads, motor.d_k_H, 48),
    )

    # Scene 0: attack & hold_attack high, jump/use low
    assert float(p0[6]) > 0.80 and float(p0[8]) > 0.80 and float(p0[4]) < 0.25
    # Scene 1: move_fb > 0.7 & jump > 0.8, attack low
    assert float(p1[2]) > 0.70 and float(p1[4]) > 0.80 and float(p1[6]) < 0.25
    # Scene 2: negative d_yaw < -0.4 & move_fb > 0.7, attack low
    assert float(p2[0]) < -0.40 and float(p2[2]) > 0.70 and float(p2[6]) < 0.25
    # Scene 3: sneak > 0.8, use > 0.8, hold_use > 0.8, attack low
    assert float(p3[5]) > 0.80 and float(p3[7]) > 0.80 and float(p3[9]) > 0.80 and float(p3[6]) < 0.25


def test_basal_ganglia_sustained_hold_inertia_and_camera_stabilization() -> None:
    """When hold_attack > 0.55, attack muscle inertia drops from 0.35->0.08 and camera jitter is damped."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=77)
    cfg.plasticity_enabled = False
    cfg.motor_explore_std = 0.0  # deterministic inertia check first
    brain_no_hold = LivingBrain(cfg)
    brain_hold = LivingBrain(cfg)
    for b in (brain_no_hold, brain_hold):
        b.motor.W_motor.zero_()
        b.motor.W_hold.zero_()
        b.motor.motor_state.zero_()
        b.motor.motor_state[6] = 0.90  # currently holding attack

    z_L = torch.zeros(cfg.d_L)
    z_H = torch.ones(cfg.d_H) * 0.5
    # Drive hold_attack strongly ON in brain_hold via slow cortex W_hold
    brain_hold.motor.W_hold[:, 0].fill_(0.15)
    brain_hold.motor.hold_state[0] = 0.90
    brain_no_hold.motor.hold_state[0] = 0.10

    # Step 10 ticks with zero attack drive: no_hold decays fast (0.35), hold stays > 0.55 much longer
    att_no_hold = []
    att_hold = []
    for _ in range(12):
        m0, _, _ = brain_no_hold.motor.step_tensors(z_L, z_H, 0.5, 0.0, 0.0, False)
        m1, _, _ = brain_hold.motor.step_tensors(z_L, z_H, 0.5, 0.0, 0.0, False)
        att_no_hold.append(float(m0[6]))
        att_hold.append(float(m1[6]))

    # After 8 ticks, no_hold has dropped well below 0.40 while sustained hold remains > 0.55
    assert att_no_hold[7] < 0.40
    assert att_hold[7] > 0.55
    assert att_hold[-1] > att_no_hold[-1] + 0.25

    # Camera jitter suppression check: with explore noise ON, hold_attack > 0.55 reduces d_yaw/d_pitch std
    cfg_n = BrainConfig.wp1_smoke(direct_sensory_dim=32, device='cpu', seed=99)
    cfg_n.plasticity_enabled = False
    cfg_n.motor_explore_std = 0.40
    b_free = LivingBrain(cfg_n)
    b_held = LivingBrain(cfg_n)
    for b in (b_free, b_held):
        b.motor.W_motor.zero_()
        b.motor.W_hold.zero_()
    b_held.motor.W_hold[:, 0].fill_(0.20)
    b_held.motor.hold_state[0] = 0.95
    yaw_free, yaw_held = [], []
    for _ in range(200):
        mf, _, _ = b_free.motor.step_tensors(z_L, z_H, 1.0, 0.0, 0.0, False)
        mh, _, _ = b_held.motor.step_tensors(z_L, z_H, 1.0, 0.0, 0.0, False)
        yaw_free.append(float(mf[0]))
        yaw_held.append(float(mh[0]))
    std_free = torch.tensor(yaw_free).std().item()
    std_held = torch.tensor(yaw_held).std().item()
    assert std_held < std_free * 0.72, f'Expected camera jitter damping: free={std_free:.4f} held={std_held:.4f}'


def test_imitate_step_zero_bp_convergence_and_360p_to_720p_seamlessly() -> None:
    """imitate_step converges locally on 360p frames without backprop and transfers seamlessly to 720p step()."""
    cfg = BrainConfig(
        retina_mode="v1_prewired",
        d_L=128,
        d_H=128,
        n_cortex_L=1024,
        n_cortex_H=512,
        n_heads=8,
        fast_substeps=3,
        device="cpu",
        dtype="float32",
        seed=55,
    )
    cfg.eta_motor_sparse = 0.45
    brain = LivingBrain(cfg)

    gen = torch.Generator().manual_seed(1234)
    # Two distinct synthetic 360p scenes (tree-like vertical stripes vs sky/grass)
    frame_tree_360 = torch.zeros((3, 360, 640), dtype=torch.uint8)
    frame_tree_360[0, :, 240:400] = 130
    frame_tree_360[1, :, 240:400] = 90
    frame_tree_360[2, :, 240:400] = 50
    act_tree = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    errs_early = []
    errs_late = []
    for t in range(60):
        pkt = SensoryPacket(sensory_present=True, frame_rgb=frame_tree_360, tick_id=t)
        pred_cmd, tel = brain.imitate_step(pkt, act_tree, is_sustained_attack=True, is_sustained_use=False)
        mse = (pred_cmd.attack - 1.0) ** 2 + (tel.hold_attack - 1.0) ** 2
        if t < 5:
            errs_early.append(mse)
        if t >= 45:
            errs_late.append(mse)

    assert sum(errs_late) / len(errs_late) < (sum(errs_early) / len(errs_early)) * 0.20
    assert tel.hold_attack > 0.75 and tel.hold_use < 0.25

    # Seamless 360p -> 720p handoff without shape mismatch or NaN
    frame_tree_720 = torch.zeros((3, 720, 1280), dtype=torch.uint8)
    frame_tree_720[0, :, 480:800] = 130
    frame_tree_720[1, :, 480:800] = 90
    frame_tree_720[2, :, 480:800] = 50
    cmd720, tel720 = brain.step(SensoryPacket(sensory_present=True, frame_rgb=frame_tree_720, tick_id=61))
    assert torch.isfinite(cmd720.to_tensor()).all()
    assert tel720.tick == 61
    # Learned 360p sustained-attack instinct transfers seamlessly to 720p without shape mismatch or amnesia
    assert tel720.hold_attack > 0.70 and cmd720.attack > 0.55


def test_vpt_alignment_matches_living_body_mod_java() -> None:
    """Verify VPT parser signs, angle limits, GUI filtering, and >=3-frame hold gates match LivingBodyMod.java."""
    body_cfg_src = (REPO / "bridge/fabric-living-body/src/main/java/ai/zerobp/livingbody/BodyConfig.java").read_text()
    body_mod_src = (REPO / "bridge/fabric-living-body/src/main/java/ai/zerobp/livingbody/LivingBodyMod.java").read_text()

    m_yaw = re.search(r"maxYawDeg\s*=\s*([0-9.]+)f", body_cfg_src)
    m_pitch = re.search(r"maxPitchDeg\s*=\s*([0-9.]+)f", body_cfg_src)
    assert m_yaw is not None and abs(float(m_yaw.group(1)) - MAX_YAW_DEG) < 1e-5
    assert m_pitch is not None and abs(float(m_pitch.group(1)) - MAX_PITCH_DEG) < 1e-5

    # Confirm LivingBodyMod sign definitions directly from Java source
    assert "forwardKey.setPressed(cmd.moveFb > 0.20f)" in body_mod_src
    assert "backKey.setPressed(cmd.moveFb < -0.20f)" in body_mod_src
    assert "rightKey.setPressed(cmd.moveLr > 0.20f)" in body_mod_src
    assert "leftKey.setPressed(cmd.moveLr < -0.20f)" in body_mod_src
    assert "player.setYaw(player.getYaw() + dYawDeg)" in body_mod_src
    assert "player.setPitch(clamp(player.getPitch() + dPitchDeg" in body_mod_src

    # Dynamic parse test: +-180 wrap, GUI skip & streak reset, >=3-frame sustained attack/use
    rows = [
        {"isGuiOpen": False, "yaw": 179.0, "pitch": 10.0, "mouse": {"dx": 15.0, "dy": 10.0, "buttons": [0]}, "keyboard": {"keys": ["key.keyboard.w", "key.keyboard.d"]}},
        {"isGuiOpen": False, "yaw": -178.75, "pitch": 11.5, "mouse": {"dx": 0.0, "dy": 0.0, "buttons": [0]}, "keyboard": {"keys": ["key.keyboard.s", "key.keyboard.a", "key.keyboard.space"]}},
        {"isGuiOpen": False, "yaw": -178.75, "pitch": 11.5, "mouse": {"dx": -30.0, "dy": -20.0, "buttons": [0]}, "keyboard": {"keys": ["key.keyboard.left.shift"]}},
        {"isGuiOpen": True, "yaw": -183.25, "pitch": 8.5, "mouse": {"dx": 200.0, "dy": 200.0, "buttons": [0, 1]}, "keyboard": {"keys": ["key.keyboard.w"]}},
        {"isGuiOpen": False, "yaw": -183.25, "pitch": 8.5, "mouse": {"dx": 0.0, "dy": 0.0, "buttons": [0, 1]}, "keyboard": {"keys": []}},
        {"isGuiOpen": False, "yaw": -183.25, "pitch": 8.5, "mouse": {"dx": 0.0, "dy": 0.0, "buttons": [1]}, "keyboard": {"keys": []}},
        {"isGuiOpen": False, "yaw": -183.25, "pitch": 8.5, "mouse": {"dx": 0.0, "dy": 0.0, "buttons": [1]}, "keyboard": {"keys": []}},
    ]
    parsed = parse_vpt_jsonl_rows(rows)
    assert len(parsed) == 7
    # Row 0: wrap180(-178.75 - 179.0) = +2.25 deg => d_yaw = +0.5, dpitch = +1.5 deg => d_pitch = +0.5
    assert abs(wrap_degrees(-178.75 - 179.0) - 2.25) < 1e-6
    assert parsed[0].valid and abs(parsed[0].action_8[0] - 0.5) < 1e-5 and abs(parsed[0].action_8[1] - 0.5) < 1e-5
    assert parsed[0].action_8[2] == 1.0 and parsed[0].action_8[3] == 1.0  # W=+1, D=+1
    assert parsed[0].action_8[6] == 1.0 and parsed[0].hold_attack == 0.0  # streak=1
    # Row 1: S=-1, A=-1, jump=1, streak=2 => hold_attack still 0
    assert parsed[1].action_8[2] == -1.0 and parsed[1].action_8[3] == -1.0 and parsed[1].action_8[4] == 1.0
    assert parsed[1].hold_attack == 0.0
    # Row 2: streak=3 => hold_attack == 1.0; next row is GUI so fallback dx=-30*0.15=-4.5 => d_yaw=-1.0
    assert parsed[2].hold_attack == 1.0 and parsed[2].action_8[5] == 1.0
    assert abs(parsed[2].action_8[0] - (-1.0)) < 1e-5 and abs(parsed[2].action_8[1] - (-1.0)) < 1e-5
    # Row 3: GUI open => invalid and resets streaks
    assert not parsed[3].valid and parsed[3].is_gui_open
    # Row 4..6: attack streak restarted (only 1), use streak reaches 3 on row 6
    assert parsed[4].valid and parsed[4].hold_attack == 0.0 and parsed[4].hold_use == 0.0
    assert parsed[5].hold_use == 0.0 and parsed[6].hold_use == 1.0


def test_wp21_checkpoint_backward_compatibility(tmp_path: Path) -> None:
    """Loading a legacy WP-2.1 checkpoint (without M_motor_L/M_motor_H/W_hold/hold_state) succeeds gracefully."""
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=19)
    old_brain = LivingBrain(cfg)
    x = torch.randn(32)
    for t in range(10):
        old_brain.step(SensoryPacket(sensory_present=True, direct_sensory=x, tick_id=t))

    legacy_path = tmp_path / "wp21_legacy.pt"
    old_brain.save_checkpoint(legacy_path)
    payload = torch.load(legacy_path, map_location='cpu', weights_only=False)
    # Strip all WP-3A keys to simulate genuine WP-2.1 checkpoint
    for k in ("M_motor_L", "M_motor_H", "W_hold", "hold_state"):
        payload["motor"].pop(k, None)
    torch.save(payload, legacy_path)

    new_brain = LivingBrain(cfg)
    new_brain.motor.M_motor_L.fill_(3.14)
    new_brain.load_checkpoint(legacy_path)
    assert new_brain.hierarchy.tick == old_brain.hierarchy.tick
    assert torch.allclose(new_brain.motor.W_motor, old_brain.motor.W_motor)
    assert float(new_brain.motor.M_motor_L.abs().max()) == 0.0
    assert float(new_brain.motor.M_motor_H.abs().max()) == 0.0
    assert float(new_brain.motor.W_hold.abs().max()) == 0.0
    assert float(new_brain.motor.hold_state.abs().max()) == 0.0
    cmd, tel = new_brain.step(SensoryPacket(sensory_present=True, direct_sensory=x, tick_id=11))
    assert torch.isfinite(cmd.to_tensor()).all() and tel.tick == old_brain.hierarchy.tick + 1


def test_wp3a_full_repo_ast_redline_audit() -> None:
    """Static AST audit across entire repo (including scripts/): 0 .backward(), 0 torch.optim, 0 hot-path .item()."""
    hot_functions = {
        "brain/homeostasis.py": {"normalize_rows_t_", "cortical_normalized_entropy_t", "__call__"},
        "brain/cortex_bdh.py": {"encode", "predict", "residual", "update_fast_t", "max_norm_t"},
        "brain/hierarchy_pc.py": {"_soft_rms_bound_", "_enforce_weight_norms_t", "step_tensors", "max_weight_norm_t"},
        "brain/active_motor.py": {"_compute_raw_drives", "_drives_to_action_10", "predict_10_tensors", "imitate_tensors", "step_tensors"},
        "brain/living_brain.py": {"_core_awake_tensors", "_core_imitate_tensors"},
        "brain/retina.py": {"_normalize_image", "_extract_streams", "encode"},
    }
    sync_violations: list[str] = []
    for rel, fn_names in hot_functions.items():
        tree = ast.parse((REPO / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr in ("item", "cpu", "tolist"):
                            sync_violations.append(f"{rel}:{node.name}:{sub.lineno}:.{sub.func.attr}()")
    assert not sync_violations, f"Hot-path GPU-CPU sync violations: {sync_violations}"

    bp_hits: list[str] = []
    optim_hits: list[str] = []
    bf16_hits: list[str] = []
    for d in ("brain", "daemon", "monitor", "bridge", "deploy", "scripts", "benchmarks", "contracts"):
        pdir = REPO / d
        if not pdir.exists():
            continue
        for py in sorted(pdir.rglob("*.py")):
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "backward":
                    bp_hits.append(f"{py.relative_to(REPO)}:{node.lineno}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "torch.optim" in alias.name:
                            optim_hits.append(f"{py.relative_to(REPO)}:{node.lineno}")
                if isinstance(node, ast.ImportFrom) and node.module and "torch.optim" in node.module:
                    optim_hits.append(f"{py.relative_to(REPO)}:{node.lineno}")
                if isinstance(node, ast.Attribute) and node.attr == "bfloat16":
                    bf16_hits.append(f"{py.relative_to(REPO)}:{node.lineno}")
    assert not bp_hits, f"Forbidden .backward() calls: {bp_hits}"
    assert not optim_hits, f"Forbidden torch.optim imports: {optim_hits}"
    assert not bf16_hits, f"Forbidden torch.bfloat16 usage: {bf16_hits}"
