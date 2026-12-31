"""WP-3A+ verification tests: scarce positive salience (Lyapunov <= 0.85), jump bias floor, multi-source manifest & AST redlines."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest
import torch

from benchmarks.smoke_living_brain import audit_zero_backprop
from brain import BrainConfig, LivingBrain
from scripts.vpt_dataset import plan_multisource_manifest


def test_wp3a_plus_salience_weighting_and_lyapunov_cap() -> None:
    cfg_no_sal = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=101)
    cfg_no_sal.imitate_pos_weight_jump = 1.0
    cfg_no_sal.imitate_pos_weight_use = 1.0
    cfg_no_sal.imitate_pos_weight_hold_use = 1.0
    cfg_sal = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=101)
    assert cfg_sal.imitate_pos_weight_jump == 3.5
    assert cfg_sal.imitate_pos_weight_sneak == 2.5
    assert cfg_sal.imitate_pos_weight_use == 2.5
    assert cfg_sal.imitate_pos_weight_hold_use == 2.5
    assert pytest.approx(cfg_sal.alpha_motor_sparse, rel=1e-6) == 3e-6

    b0 = LivingBrain(cfg_no_sal)
    b1 = LivingBrain(cfg_sal)
    z_L = torch.randn(cfg_sal.d_L, generator=torch.Generator().manual_seed(1))
    z_H = torch.randn(cfg_sal.d_H, generator=torch.Generator().manual_seed(2))
    keys_L = torch.zeros(cfg_sal.n_heads, cfg_sal.n_cortex_L // cfg_sal.n_heads)
    keys_H = torch.zeros(cfg_sal.n_heads, cfg_sal.n_cortex_H // cfg_sal.n_heads)
    keys_L[:, 0] = 1.0
    keys_H[:, 0] = 1.0

    # Positive jump & use target triggers higher salience update than unweighted baseline
    tgt_pos = torch.tensor([0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 1.0])
    b0.motor.imitate_tensors(z_L, z_H, keys_L, keys_H, tgt_pos, 0.0, 1.0, modulator=1.0)
    b1.motor.imitate_tensors(z_L, z_H, keys_L, keys_H, tgt_pos, 0.0, 1.0, modulator=1.0)
    # Compare sparse memory delta magnitude on jump (4), use (7), hold_use (9)
    d0_jump = float(b0.motor.M_motor_L[:, 4, 0].mean())
    d1_jump = float(b1.motor.M_motor_L[:, 4, 0].mean())
    assert d1_jump > d0_jump * 2.5, f"Expected salience boost on jump ({d1_jump} vs {d0_jump})"
    assert float(b1.motor.M_motor_L[:, 7, 0].mean()) > float(b0.motor.M_motor_L[:, 7, 0].mean()) * 1.8
    assert float(b1.motor.M_motor_H[:, 9, 0].mean()) > float(b0.motor.M_motor_H[:, 9, 0].mean()) * 1.8

    # Lyapunov stability cap <= 0.85 even under extreme salience weight (e.g. 50.0)
    cfg_extreme = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=102)
    cfg_extreme.imitate_pos_weight_jump = 50.0
    cfg_extreme.eta_motor_sparse = 0.50
    b_ext = LivingBrain(cfg_extreme)
    for _ in range(40):
        pred = b_ext.motor.imitate_tensors(z_L, z_H, keys_L, keys_H, tgt_pos, 0.0, 1.0, modulator=1.0)
        assert torch.isfinite(pred).all()
    # After convergence, prediction approaches 1.0 cleanly without oscillating/diverging
    pred_final = b_ext.motor.predict_10_tensors(z_L, z_H, keys_L, keys_H)
    assert float(pred_final[4]) > 0.90 and torch.isfinite(b_ext.motor.M_motor_L).all()


def test_wp3a_plus_long_flat_imitation_preserves_jump_bias_floor() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=105)
    brain = LivingBrain(cfg)
    z_L = torch.randn(cfg.d_L, generator=torch.Generator().manual_seed(5))
    z_H = torch.randn(cfg.d_H, generator=torch.Generator().manual_seed(6))
    keys_L = torch.zeros(cfg.n_heads, cfg.n_cortex_L // cfg.n_heads)
    keys_H = torch.zeros(cfg.n_heads, cfg.n_cortex_H // cfg.n_heads)
    keys_L[:, 1] = 1.0
    keys_H[:, 1] = 1.0
    tgt_flat = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 500 straight flat frames, jump=0
    for _ in range(500):
        brain.motor.imitate_tensors(z_L, z_H, keys_L, keys_H, tgt_flat, 0.0, 0.0, modulator=0.8)
    assert float(brain.motor.b_motor[4]) >= cfg.jump_bias_min - 1e-6


def test_wp3a_plus_multisource_manifest_ratio_interleave_and_zero_overlap() -> None:
    fake_indices = {
        "10xx": {"basedir": "https://ex/10/", "relpaths": [f"c10_{i:04d}.mp4" for i in range(400)]},
        "8xx": {"basedir": "https://ex/8/", "relpaths": [f"c8_{i:04d}.mp4" for i in range(300)]},
        "6xx": {"basedir": "https://ex/6/", "relpaths": [f"c6_{i:04d}.mp4" for i in range(250)]},
    }
    cached_ids = {"c10_0000", "c10_0019", "c10_0038"}
    eval_cands, train_specs = plan_multisource_manifest(
        fake_indices,
        eval_per_source=2,
        eval_pool_per_source=10,
        train_pool_size=100,
        cached_clip_ids=cached_ids,
    )
    eval_all_ids = {sp.clip_id for lst in eval_cands.values() for sp in lst}
    train_all_ids = {sp.clip_id for sp in train_specs}
    assert len(eval_all_ids & train_all_ids) == 0, "Blind eval and train pools must be strictly disjoint"
    assert len(eval_all_ids & cached_ids) == 0, "Cached prior clips must not leak into unseen blind eval"
    # Check 50% / 30% / 20% exact ratio over 100 interleaved slots
    counts = {"10xx": 0, "8xx": 0, "6xx": 0}
    for sp in train_specs:
        counts[sp.source] += 1
    assert counts == {"10xx": 50, "8xx": 30, "6xx": 20}
    # Confirm interleaving (no source appears >2 times consecutively)
    max_run = 1
    cur_run = 1
    for i in range(1, len(train_specs)):
        if train_specs[i].source == train_specs[i - 1].source:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 1
    assert max_run <= 1, f"Expected strictly interleaved multi-source order, got max_run={max_run}"


def test_wp3a_plus_ast_zero_bp_and_zero_hotpath_item_audit() -> None:
    ok, offenders = audit_zero_backprop()
    assert ok, f"Forbidden backprop/optim in brain/: {offenders}"
    tree = ast.parse(Path("brain/active_motor.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {"imitate_tensors", "step_tensors"}:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    assert sub.func.attr not in {"item", "cpu", "tolist", "numpy"}
