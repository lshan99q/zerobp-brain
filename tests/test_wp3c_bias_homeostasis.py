"""WP-3C verification tests: motor & vocal tonic bias homeostasis, 3-factor bias plasticity, vocal fatigue & AST redlines."""

from __future__ import annotations

import ast
from pathlib import Path
import torch

from benchmarks.smoke_living_brain import audit_zero_backprop
from brain import BrainConfig, LivingBrain
from contracts import SensoryPacket, encode_chat_to_audio32


def test_wp3c_motor_bias_homeostasis_breaks_lockup_and_preserves_jump_floor() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=301)
    brain = LivingBrain(cfg)
    # Simulate hijacked post-imitation b_motor from overnight MS114 run
    brain.motor.b_motor.copy_(torch.tensor([-0.472, 0.506, -1.298, -0.147, -0.213, -2.5, 1.935, -2.459]))
    brain.cfg.motor_explore_std = 0.0
    z_L = torch.zeros(cfg.d_L)
    z_H = torch.zeros(cfg.d_H)

    for _ in range(1500):
        brain.motor.step_tensors(z_L, z_H, 0.2, 0.2, 0.1, False)

    bm = brain.motor.b_motor
    assert float(bm.abs().max()) <= cfg.b_motor_max_abs + 1e-6
    # Extreme attack (+1.935) and use (-2.459) biases must relax smoothly toward neutral
    assert float(bm[6]) < 0.65, f'Expected b_motor[6] homeostatic relaxation, got {float(bm[6]):.3f}'
    assert float(bm[7]) > -0.65, f'Expected b_motor[7] homeostatic relaxation, got {float(bm[7]):.3f}'
    assert float(bm[2]) > -0.65, f'Expected b_motor[2] homeostatic relaxation, got {float(bm[2]):.3f}'
    assert float(bm[4]) >= cfg.jump_bias_min - 1e-6


def test_wp3c_motor_bias_3factor_and_imitation_bounds() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=302)
    brain = LivingBrain(cfg)
    z_L = torch.randn(cfg.d_L, generator=torch.Generator().manual_seed(11))
    z_H = torch.randn(cfg.d_H, generator=torch.Generator().manual_seed(12))
    keys_L = torch.zeros(cfg.n_heads, cfg.n_cortex_L // cfg.n_heads)
    keys_H = torch.zeros(cfg.n_heads, cfg.n_cortex_H // cfg.n_heads)
    keys_L[:, 0] = 1.0
    keys_H[:, 0] = 1.0

    # 1) Sustained one-sided imitation must stay bounded within [-b_motor_max_abs, b_motor_max_abs]
    tgt_dig = torch.tensor([0.0, 0.8, -0.8, 0.0, 0.0, 0.0, 1.0, 0.0])
    for _ in range(400):
        brain.motor.imitate_tensors(z_L, z_H, keys_L, keys_H, tgt_dig, 1.0, 0.0, modulator=0.8)
    assert float(brain.motor.b_motor.abs().max()) <= cfg.b_motor_max_abs + 1e-6
    assert float(brain.motor.b_hold.abs().max()) <= cfg.b_motor_max_abs + 1e-6
    assert float(brain.motor.b_motor[4]) >= cfg.jump_bias_min - 1e-6

    # 2) Online 3-factor bias plasticity updates b_motor when pain drops following exploration
    b2 = LivingBrain(cfg)
    b2.motor.e_bias.zero_()
    b2.motor.e_bias[2] = 1.0  # forward exploration trace
    b2.motor._prev_fe_intero_eff.fill_(1.5)
    b2.motor._prev_fe_ext.fill_(0.5)
    b2.motor._has_prev = True
    before = float(b2.motor.b_motor[2])
    b2.motor.step_tensors(z_L, z_H, 0.5, 0.2, 0.2, False)
    assert float(b2.motor.b_motor[2]) > before + 0.005


def test_wp3c_vocal_fatigue_and_homeostasis_stops_single_word_spam() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=303)
    brain = LivingBrain(cfg)
    # Simulate hijacked overnight state: word 5 (苹果) saturated in b_vocal & M_vocal_H
    brain.vocal.b_vocal[5] = 2.0
    brain.vocal.M_vocal_H[:, 5, :] = 6.0
    x_const = torch.ones(32) * 0.2
    intero_hungry = torch.tensor([1.0, 0.0, 1.0, 0.7])  # chronic hunger, never relieved
    audio_reply = encode_chat_to_audio32('给 苹果 吃 好')

    spoken = []
    for t in range(1200):
        # Simulate Tutor replying every time LivingBrain speaks
        aud = audio_reply if (spoken and spoken[-1][0] == t - 1) else torch.zeros(32)
        cmd, _ = brain.step(
            SensoryPacket(sensory_present=True, direct_sensory=x_const, audio_fft=aud, intero=intero_hungry, tick_id=t)
        )
        if cmd.speak_word_id >= 0:
            spoken.append((t, cmd.speak_word_id))

    # Old bug fired every 61 ticks (~19 times in 1200 ticks) locked on word 5.
    # With vocal fatigue + capped recall_conf + b_vocal decay, speaking rate drops dramatically.
    assert len(spoken) <= 6, f'Expected vocal fatigue to curb unrewarded spam, got {len(spoken)} utterances: {spoken}'
    assert float(brain.vocal.b_vocal[5]) < 0.85, f'Expected b_vocal homeostatic decay, got {float(brain.vocal.b_vocal[5]):.3f}'
    assert float(brain.vocal.b_vocal.abs().max()) <= cfg.b_vocal_max_abs + 1e-6


def test_wp3c_ast_zero_bp_and_zero_hotpath_sync() -> None:
    ok, offenders = audit_zero_backprop()
    assert ok, f'Forbidden backprop/optim in brain/: {offenders}'
    forbidden = {'item', 'cpu', 'tolist', 'numpy'}
    for path, fns in (
        ('brain/active_motor.py', {'step_tensors', 'imitate_tensors'}),
        ('brain/vocal_cortex.py', {'step_tensors', 'compute_logits_clean'}),
    ):
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        assert sub.func.attr not in forbidden
