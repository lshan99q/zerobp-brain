"""WP-3B verification tests: underwater reflex, LBM2/protolang, VocalCortex, zero-amnesia upgrade, Tutor & RO monitor."""

from __future__ import annotations

import ast
import http.client
import json
import re
from pathlib import Path
import pytest
import torch

from benchmarks.smoke_living_brain import audit_zero_backprop
from brain import BrainConfig, LivingBrain
from bridge.protocol import (
    MAGIC_MOTOR,
    MAGIC_MOTOR_V2,
    decode_motor_command,
    decode_sensory_packet,
    encode_motor_command,
    encode_motor_command_v2,
    encode_sensory_packet,
)
from contracts import (
    ID_TO_EN,
    ID_TO_ZH,
    PROTOLANG_TABLE,
    VOCAB_SIZE,
    MotorCommand,
    SensoryPacket,
    encode_chat_to_audio32,
    match_protolang_ids,
    word_id_to_text,
)
from daemon.telemetry_store import TelemetryStore
from daemon.time_chamber import TimeChamberController, build_arg_parser
from monitor.web_server import ReadOnlyMonitorServer


def test_wp3b_zero_backprop_and_no_hotpath_sync() -> None:
    ok, offenders = audit_zero_backprop()
    assert ok, f"Forbidden backprop/optim in brain/: {offenders}"

    forbidden_calls = {"item", "cpu", "tolist", "numpy"}
    hot_methods = {
        "brain/active_motor.py": {"step_tensors", "imitate_tensors", "_compute_raw_drives"},
        "brain/vocal_cortex.py": {"step_tensors", "compute_logits_clean"},
        "brain/living_brain.py": {"_core_awake_tensors", "_core_imitate_tensors"},
    }
    for rel_path, fn_names in hot_methods.items():
        tree = ast.parse(Path(rel_path).read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                found.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        assert sub.func.attr not in forbidden_calls, (
                            f"Forbidden GPU-CPU sync .{sub.func.attr}() in {rel_path}:{node.name}"
                        )
        assert found == fn_names, f"Missing checked functions in {rel_path}: {fn_names - found}"


def test_wp3b_underwater_instant_feedback_and_brainstem_reflex() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=7)
    brain = LivingBrain(cfg)
    z_L = torch.zeros(cfg.d_L)
    z_H = torch.zeros(cfg.d_H)

    # Instant underwater sinking/stagnation strain vs upward buoyancy relief
    _, fe_dry, _ = brain.motor.step_tensors(z_L, z_H, 0.2, 0.05, 0.1, False, in_water=0.0, vy=-0.1, air=0.6)
    _, fe_sink, _ = brain.motor.step_tensors(z_L, z_H, 0.2, 0.05, 0.1, False, in_water=1.0, vy=-0.08, air=0.6)
    _, fe_rise, _ = brain.motor.step_tensors(z_L, z_H, 0.2, 0.05, 0.1, False, in_water=1.0, vy=0.14, air=0.6)
    assert float(fe_sink) > float(fe_dry) + 0.15
    assert float(fe_sink) > float(fe_rise) + 0.15, "Swimming upward must deliver immediate interoceptive relief"

    # Brainstem kicking reflex drives jump > 0.50 when submerged & losing air/sinking
    b_swim = LivingBrain(cfg)
    b_swim.cfg.motor_explore_std = 0.0
    jumps_water = []
    for _ in range(12):
        m, _, _ = b_swim.motor.step_tensors(z_L, z_H, 0.3, 0.1, 0.1, False, in_water=1.0, vy=-0.10, air=0.45)
        jumps_water.append(float(m[4]))
    assert jumps_water[-1] > 0.55, f"Expected brainstem kick reflex jump > 0.55, got {jumps_water[-1]:.3f}"

    # Dry ground does not falsely fire underwater reflex
    b_dry = LivingBrain(cfg)
    b_dry.cfg.motor_explore_std = 0.0
    for _ in range(12):
        m_dry, _, _ = b_dry.motor.step_tensors(z_L, z_H, 0.3, 0.1, 0.1, False, in_water=0.0, vy=-0.10, air=0.45)
    assert float(m_dry[4]) < 0.40

    # Gentle online b_hold decay toward 0
    b_dry.motor.b_hold.fill_(1.0)
    for _ in range(25):
        b_dry.motor.step_tensors(z_L, z_H, 0.3, 0.1, 0.1, False)
    assert float(b_dry.motor.b_hold[0]) < 1.0 and float(b_dry.motor.b_hold[0]) > 0.99


def test_wp3b_protolang_bilingual_java_sync_and_lbm2_compat() -> None:
    assert VOCAB_SIZE == 32
    assert len(PROTOLANG_TABLE) == 32
    assert word_id_to_text(5) == "苹果" and word_id_to_text(5, lang="en") == "apple"
    assert word_id_to_text(-1) is None and word_id_to_text(32) is None

    # Bilingual matching + English word-boundary check ("know" must NOT match "no")
    assert match_protolang_ids("吃 苹果 APPLE torch") == [4, 5, 15]
    assert match_protolang_ids("I know water is UP!") == [6, 7]
    vec = encode_chat_to_audio32("火把 light")
    assert vec.shape == (32,) and float(vec[13]) == 1.0 and float(vec[15]) == 1.0 and float(vec[0]) == 0.0

    # Verify exact index-by-index parity with Java ProtoLang.java
    java_src = Path("bridge/fabric-living-body/src/main/java/ai/zerobp/livingbody/ProtoLang.java").read_text(encoding="utf-8")
    zh_block = re.search(r"ZH_WORDS = new String\[\]\{(.*?)\};", java_src, re.S)
    en_block = re.search(r"EN_WORDS = new String\[\]\{(.*?)\};", java_src, re.S)
    assert zh_block and en_block
    java_zh = tuple(re.findall(r"\"([^\"]+)\"", zh_block.group(1)))
    java_en = tuple(re.findall(r"\"([^\"]+)\"", en_block.group(1)))
    assert java_zh == ID_TO_ZH
    assert java_en == ID_TO_EN

    # LBM1 (44B) & LBM2 (52B) backward-compatible wire protocol
    cmd = MotorCommand(d_yaw=0.1, d_pitch=-0.2, move_fb=0.5, move_lr=0.0, jump=0.8, sneak=0.0, attack=0.2, use=0.9, speak_word_id=5, speak_gate=0.83)
    b1 = encode_motor_command(cmd, tick_id=99)
    assert len(b1) == 44 and b1[:4] == MAGIC_MOTOR
    t1, c1 = decode_motor_command(b1)
    assert t1 == 99 and c1.speak_word_id == -1 and c1.speak_gate == 0.0

    b2 = encode_motor_command_v2(cmd, tick_id=100)
    assert len(b2) == 52 and b2[:4] == MAGIC_MOTOR_V2
    t2, c2 = decode_motor_command(b2)
    assert t2 == 100 and c2.speak_word_id == 5 and pytest.approx(c2.speak_gate, abs=1e-5) == 0.83
    assert pytest.approx(c2.use, abs=1e-5) == 0.9

    # LBS1 supports_lbm2 flag bit 1 roundtrip
    pkt = SensoryPacket(sensory_present=True, audio_fft=vec, proprio=torch.zeros(8), intero=torch.ones(4), tick_id=7, supports_lbm2=True)
    dec = decode_sensory_packet(encode_sensory_packet(pkt))
    assert dec.supports_lbm2 is True and dec.audio_fft is not None and dec.audio_fft.shape == (32,)
    assert float(dec.audio_fft[15]) > 0.99


def test_wp3b_vocal_cortex_silence_refractory_echoic_and_social() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=19)
    brain = LivingBrain(cfg)
    x_calm = torch.zeros(32)
    intero_calm = torch.tensor([1.0, 1.0, 1.0, 0.8])

    # 1) Default calm silence (>=95% ticks silent)
    spoken_count = 0
    for t in range(200):
        cmd, _ = brain.step(SensoryPacket(sensory_present=True, direct_sensory=x_calm, intero=intero_calm, tick_id=t))
        if cmd.speak_word_id >= 0:
            spoken_count += 1
    assert spoken_count <= 10, f"Expected >=95% calm silence, spoke {spoken_count}/200 times"

    # 2) Echoic Delta-Rule binds heard word (5=苹果) to active cortical keys
    b_echo = LivingBrain(cfg)
    x_apple = torch.randn(32, generator=torch.Generator().manual_seed(123))
    audio_apple = encode_chat_to_audio32("苹果")
    for t in range(25):
        b_echo.step(SensoryPacket(sensory_present=True, direct_sensory=x_apple, audio_fft=audio_apple, intero=intero_calm, tick_id=t))
    logits_after, _ = b_echo.vocal.compute_logits_clean(
        b_echo.hierarchy.z_H, intero_calm, b_echo.hierarchy.cortex_L.last_keys, b_echo.hierarchy.cortex_H.last_keys
    )
    assert int(torch.argmax(logits_after).item()) == 5, f"Expected echoic argmax=5 (苹果), got {int(torch.argmax(logits_after).item())}"
    assert float(logits_after[5]) > float(logits_after.mean()) + 0.3

    # 3) Physiological refractory period (60 ticks silence after speaking)
    b_ref = LivingBrain(cfg)
    intero_urgent = torch.tensor([0.1, 0.1, 0.1, 0.0])  # high urgency forces vocal gate open
    first_spoke_tick = None
    for t in range(120):
        cmd, tel = b_ref.step(SensoryPacket(sensory_present=True, direct_sensory=x_apple, audio_fft=audio_apple, intero=intero_urgent, tick_id=t))
        if cmd.speak_word_id >= 0:
            if first_spoke_tick is None:
                first_spoke_tick = t
            else:
                assert (t - first_spoke_tick) >= cfg.vocal_refractory_ticks, (
                    f"Refractory violated: spoke at {first_spoke_tick} then {t}"
                )
                break
    assert first_spoke_tick is not None, "Urgent state + heard echo should open vocal gate"

    # 4) 3-Factor social reinforcement strengthens spoken word when interoceptive pain drops afterward
    b_soc = LivingBrain(cfg)
    b_soc.vocal.e_vocal.zero_()
    b_soc.vocal.e_vocal[:, 5] = 0.5  # simulate recent utterance of word 5 (苹果)
    b_soc.vocal._prev_fe_intero.fill_(1.5)
    b_soc.vocal._prev_fe_ext.fill_(0.5)
    b_soc.vocal._has_prev_t.fill_(1.0)
    w_before = float(b_soc.vocal.W_vocal[:, 5].sum())
    b_soc.vocal.step_tensors(
        z_H=torch.ones(cfg.d_H) * 0.1,
        keys_L=torch.zeros(cfg.n_heads, cfg.n_cortex_L // cfg.n_heads),
        keys_H=torch.zeros(cfg.n_heads, cfg.n_cortex_H // cfg.n_heads),
        audio_32=torch.zeros(32),
        intero=intero_calm,
        modulator=torch.tensor(0.2),
        fe_intero_eff=torch.tensor(0.2),  # big relief: 1.5 -> 0.2
        fe_ext=torch.tensor(0.3),
        is_dreaming=False,
    )
    w_after = float(b_soc.vocal.W_vocal[:, 5].sum())
    assert w_after > w_before + 0.05, "Interoceptive relief after speaking must reinforce spoken word synapses"


def test_wp3b_zero_amnesia_checkpoint_upgrade(tmp_path: Path) -> None:
    # 1) Synthetic pre-WP-3B checkpoint without "vocal" key
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=23)
    b_old = LivingBrain(cfg)
    x = torch.randn(32)
    for t in range(15):
        b_old.step(SensoryPacket(sensory_present=True, direct_sensory=x, tick_id=t))
    old_ckpt = tmp_path / "pre_wp3b.pt"
    torch.save(
        {
            "config": b_old.cfg.__dict__,
            "hierarchy": b_old.hierarchy.state_dict(),
            "motor": b_old.motor.state_dict(),
            "prev_motor": b_old._prev_motor.clone(),
        },
        old_ckpt,
    )
    b_new = LivingBrain(cfg)
    b_new.load_checkpoint(old_ckpt)
    assert b_new.hierarchy.tick == b_old.hierarchy.tick
    assert torch.allclose(b_new.motor.W_motor, b_old.motor.W_motor)
    assert torch.allclose(b_new.motor.M_motor_L, b_old.motor.M_motor_L)
    assert float(b_new.vocal.W_vocal.abs().max()) == 0.0

    # 2) Real cloud WP-3A checkpoint backward-compatibility check (if present on host)
    real_bkp = Path.home() / ".local/share/zerobp-brain/checkpoint_before_wp3b.pt"
    if real_bkp.exists():
        raw = torch.load(real_bkp, map_location="cpu", weights_only=False)
        cfg_full = BrainConfig.v100_minecraft_720p(device="cpu", dtype="float32")
        b_real = LivingBrain(cfg_full)
        b_real.load_checkpoint(real_bkp)
        assert b_real.hierarchy.tick == int(raw["hierarchy"]["tick"])
        assert b_real.hierarchy.tick > 0
        assert torch.allclose(b_real.motor.W_motor, raw["motor"]["W_motor"].float())
        assert torch.allclose(b_real.motor.M_motor_L, raw["motor"]["M_motor_L"].float())
        # Run 3 awake steps with audio + underwater proprio to confirm zero NaN
        pkt = SensoryPacket(
            sensory_present=True,
            vision_fovea=torch.rand((3, 192, 192)),
            vision_periph=torch.rand((3, 72, 128)),
            vision_delta=torch.zeros((1, 72, 128)),
            audio_fft=encode_chat_to_audio32("苹果 水"),
            proprio=torch.tensor([0.0, 0.0, 0.0, 0.0, -0.05, 0.0, 0.0, 1.0]),
            intero=torch.tensor([1.0, 0.8, 0.5, 0.7]),
            tick_id=1,
            supports_lbm2=True,
        )
        for i in range(3):
            pkt.tick_id = i + 1
            cmd, tel = b_real.step(pkt)
            assert torch.isfinite(torch.tensor(tel.free_energy_ext))
            assert tel.in_water > 0.5


def test_wp3b_time_chamber_ignores_tutor_and_monitor_readonly_405(tmp_path: Path) -> None:
    # TimeChamber ignores Tutor NPC so Hyperbolic Time Chamber still accelerates when no human is online
    args = build_arg_parser().parse_args([
        "--world-status-file", str(tmp_path / "ws.json"),
        "--npc-usernames", "Tutor",
        "--no-adaptive-lockstep",
    ])
    tc = TimeChamberController(args)
    calls = []
    class FakeRcon:
        def __init__(self, players_str: str) -> None:
            self.players_str = players_str
        def command(self, cmd: str) -> str:
            calls.append(cmd)
            if cmd == "list":
                return self.players_str
            return "ok"
        def close(self) -> None:
            pass

    tc.rcon = FakeRcon("There are 2 of a max of 8 players online: LivingBrain, Tutor")
    tc.step_once()
    ws = json.loads((tmp_path / "ws.json").read_text(encoding="utf-8"))
    assert ws["human_online"] is False
    assert ws["target_tps"] > 20.0

    tc.rcon = FakeRcon("There are 3 of a max of 8 players online: LivingBrain, Tutor, Han99p")
    tc.step_once()
    ws2 = json.loads((tmp_path / "ws.json").read_text(encoding="utf-8"))
    assert ws2["human_online"] is True
    assert ws2["target_tps"] == 20.0

    # Read-only monitor returns 405 on all mutating HTTP verbs and exposes WP-3B vocal telemetry
    store = TelemetryStore(d_h=64)
    srv = ReadOnlyMonitorServer("127.0.0.1", 0, store)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request(method, "/api/snapshot", body=b"{}")
            resp = conn.getresponse()
            assert resp.status == 405, f"Expected 405 for {method}, got {resp.status}"
            conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/api/snapshot")
        resp = conn.getresponse()
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["readonly"] is True
        assert "vocal_events" in data
        assert "speak_gate" in data["latest"]
        conn.close()
    finally:
        srv.stop()


def test_wp3b_tutor_terrain_ground_probe_and_unstuck() -> None:
    from deploy.tutor_npc.tutor_daemon import DigitalNannyTutor, ObservedWorldState, build_arg_parser as tutor_parser

    args = tutor_parser().parse_args(["--server-log", "/tmp/nonexistent_mc_latest.log"])
    tutor = DigitalNannyTutor(args)

    class FakeTerrainRcon:
        def __init__(self) -> None:
            self.cmds: list[str] = []
            self.safe_set = {(10, 66, -5), (12, 65, -5)}
            self.tutor_pos = "[10.5d, 63.0d, -4.5d]"  # stuck underground inside hill

        def command(self, cmd: str) -> str:
            self.cmds.append(cmd)
            if cmd.startswith("execute positioned "):
                parts = cmd.split()
                xyz = (int(parts[2]), int(parts[3]), int(parts[4]))
                return "Test passed" if xyz in self.safe_set else "Test failed"
            if cmd.startswith("data get entity Tutor Pos"):
                return f"Tutor has the following entity data: {self.tutor_pos}"
            if cmd.startswith("data get entity Tutor Health"):
                return "Tutor has the following entity data: 20.0f"
            if cmd.startswith("tp Tutor "):
                parts = cmd.split()
                self.tutor_pos = f"[{parts[2]}d, {parts[3]}d, {parts[4]}d]"
                return "Teleported Tutor"
            if cmd.startswith("spreadplayers "):
                self.tutor_pos = "[15.5d, 70.0d, -2.5d]"
                return "Spread 1 players"
            return "ok"

        def close(self) -> None:
            pass

    fake = FakeTerrainRcon()
    tutor.rcon = fake
    # 1) Ground probe scans ref_y-2 .. ref_y+8 and finds hillside surface y=66 (not clipping at y=63)
    assert tutor._find_safe_ground_y(10.3, -4.7, 63.0) == 66
    assert tutor._find_safe_ground_y(99.0, 99.0, 63.0) is None

    # 2) Stuck self-check detects Tutor buried at (10, 63, -5) and teleports onto safe surface
    obs = ObservedWorldState(online=True, x=9.5, y=63.0, z=-4.5)
    unstuck = tutor._self_check_stuck(obs)
    assert unstuck is True
    assert any(c.startswith("tp Tutor ") or c.startswith("spreadplayers ") for c in fake.cmds)

    # 3) When no local column is safe, fallback uses vanilla /spreadplayers
    fake.safe_set.clear()
    fake.cmds.clear()
    ok = tutor._escape_to_safe_surface(obs)
    assert ok is True
    assert any(c.startswith("spreadplayers ") for c in fake.cmds)
    assert tutor.client.y == 70.0


def test_wp3b_unshackled_jump_dual_trace_and_unbiased_blocked_exploration() -> None:
    cfg = BrainConfig.wp1_smoke(direct_sensory_dim=32, device="cpu", seed=31)
    b = LivingBrain(cfg)
    # 1) Jump resting offset is -0.4 (unshackled from -1.2), and load_state_dict clamps b_motor[4] >= -0.4
    assert pytest.approx(float(b.motor._prob_offset[0]), abs=1e-6) == -0.4
    assert pytest.approx(float(b.motor._prob_offset[1]), abs=1e-6) == -1.2
    st = b.motor.state_dict()
    st["b_motor"][4] = -2.3
    b.motor.load_state_dict(st)
    assert float(b.motor.b_motor[4]) >= -0.4 - 1e-6

    # 2) Dual-timescale eligibility trace: slow trace (0.94) retains 1-3s credit after fast trace (0.75) decays
    b2 = LivingBrain(cfg)
    z_L = torch.ones(cfg.d_L) * 0.2
    z_H = torch.ones(cfg.d_H) * 0.2
    b2.motor.step_tensors(z_L, z_H, 0.5, 0.5, 0.1, False)
    # Freeze exploration for 25 steps so only decay acts on the initial trace
    b2.cfg.motor_explore_std = 0.0
    for _ in range(25):
        b2.motor.step_tensors(z_L, z_H, 0.5, 0.5, 0.1, False)
    fast_norm = float(b2.motor.e_motor.norm())
    slow_norm = float(b2.motor.e_motor_slow.norm())
    assert slow_norm > fast_norm * 20.0, f"Slow trace should outlive fast trace over 25 ticks ({slow_norm} vs {fast_norm})"

    # 3) Blocked locomotion gently raises blocked_ema (widening unbiased exploration) without hardcoding jump=1
    b3 = LivingBrain(cfg)
    b3.cfg.motor_explore_std = 0.0
    b3.motor.motor_state[2] = 0.6
    for _ in range(15):
        b3.motor.motor_state[2] = 0.6
        m_blk, _, _ = b3.motor.step_tensors(z_L, z_H, 0.2, 0.1, 0.1, False, in_water=0.0, horiz_speed=0.0, on_ground=1.0)
    assert float(b3.motor.blocked_ema_t) > 0.7
    # With zero exploration noise, no hardcoded jump reflex overrides dry land
    assert float(m_blk[4]) < 0.50
