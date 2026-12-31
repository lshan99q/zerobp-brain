"""WP-2 integration tests: daemon lockstep protocol, auto-dreaming, checkpointing, and read-only :8088 monitor."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch

from bridge.protocol import decode_motor_command, encode_sensory_packet
from contracts.io_contract import SensoryPacket
from daemon.brain_daemon import LivingBrainDaemon, build_arg_parser
from daemon.time_chamber import parse_list_players


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        assert chunk, 'unexpected EOF'
        buf.extend(chunk)
    return bytes(buf)


def test_parse_list_players() -> None:
    assert parse_list_players('There are 0 of a max of 8 players online:') == []
    assert parse_list_players('There are 1 of a max of 8 players online: LivingBrain') == ['LivingBrain']
    assert parse_list_players('There are 2 of a max of 8 players online: LivingBrain, Alice') == ['LivingBrain', 'Alice']


def test_daemon_lockstep_dreaming_readonly_monitor_and_checkpoint(tmp_path: Path) -> None:
    tcp_port = _free_port()
    http_port = _free_port()
    ckpt_dir = tmp_path / 'ckpt'
    ws_file = tmp_path / 'world_status.json'
    ws_file.write_text(json.dumps({'target_tps': 100.0, 'multiplier': 5.0, 'label': '5.0x (100 TPS)', 'online_players': ['LivingBrain']}), encoding='utf-8')

    args = build_arg_parser().parse_args([
        '--host', '127.0.0.1',
        '--port', str(tcp_port),
        '--device', 'cpu',
        '--dtype', 'float32',
        '--dream-timeout', '0.5',
        '--dream-hz', '5.0',
        '--checkpoint-dir', str(ckpt_dir),
        '--checkpoint-interval', '5000',
        '--world-status-file', str(ws_file),
        '--monitor-host', '127.0.0.1',
        '--monitor-port', str(http_port),
        '--monitor-image-interval', '0.0',
        '--no-resume',
    ])
    daemon = LivingBrainDaemon(args)
    # Override signal registration since test runs daemon in a worker thread
    daemon._install_signals = lambda: None  # type: ignore[method-assign]
    th = threading.Thread(target=daemon.run, daemon=True)
    th.start()

    try:
        # Wait for HTTP healthz
        for _ in range(40):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{http_port}/healthz', timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        # 1) Verify read-only discipline: POST must return 405
        req = urllib.request.Request(f'http://127.0.0.1:{http_port}/api/snapshot', data=b'{}', method='POST')
        try:
            urllib.request.urlopen(req, timeout=2.0)
            raise AssertionError('POST should be rejected with 405')
        except urllib.error.HTTPError as e:
            assert e.code == 405

        # 2) Verify HTML index returns 200
        with urllib.request.urlopen(f'http://127.0.0.1:{http_port}/', timeout=2.0) as resp:
            assert resp.status == 200
            assert b'LivingBrain Observatory' in resp.read()

        # 3) Connect via TCP nerve trunk & exchange 3 lockstep LBS1->LBM1 frames
        pkt = SensoryPacket(
            sensory_present=True,
            vision_fovea=torch.full((3, 192, 192), 0.4, dtype=torch.float32),
            vision_periph=torch.full((3, 128, 72), 0.6, dtype=torch.float32),
            vision_delta=torch.zeros((1, 128, 72), dtype=torch.float32),
            proprio=torch.zeros(8, dtype=torch.float32),
            intero=torch.tensor([1.0, 1.0, 1.0, 0.7], dtype=torch.float32),
            tick_id=1,
        )
        with socket.create_connection(('127.0.0.1', tcp_port), timeout=5.0) as sock:
            for i in range(1, 4):
                pkt.tick_id = i
                raw = encode_sensory_packet(pkt)
                sock.sendall(struct.pack('<I', len(raw)) + raw)
                (mlen,) = struct.unpack('<I', _recv_exact(sock, 4))
                assert mlen == 44
                tid, cmd = decode_motor_command(_recv_exact(sock, mlen))
                assert tid == i
                assert -1.0 <= cmd.d_yaw <= 1.0

        # Check snapshot while awake
        with urllib.request.urlopen(f'http://127.0.0.1:{http_port}/api/snapshot', timeout=2.0) as resp:
            snap = json.loads(resp.read().decode('utf-8'))
        assert snap['readonly'] is True
        assert snap['latest']['is_dreaming'] is False
        assert snap['world_speed']['multiplier'] == 5.0
        assert snap['images']['real_fovea'].startswith('data:image/png;base64,')
        assert snap['images']['dream_fovea'].startswith('data:image/png;base64,')
        awake_tick = snap['latest']['tick']

        # 4) After disconnect > dream_timeout (0.5s), daemon must auto-enter DREAMING
        time.sleep(1.1)
        with urllib.request.urlopen(f'http://127.0.0.1:{http_port}/api/snapshot', timeout=2.0) as resp:
            dream_snap = json.loads(resp.read().decode('utf-8'))
        assert dream_snap['latest']['is_dreaming'] is True
        assert dream_snap['latest']['tick'] > awake_tick
        assert dream_snap['images']['dream_fovea'].startswith('data:image/png;base64,')

        # 5) Reconnect -> seamlessly back to AWAKE without losing tick continuity
        with socket.create_connection(('127.0.0.1', tcp_port), timeout=5.0) as sock:
            pkt.tick_id = 99
            raw = encode_sensory_packet(pkt)
            sock.sendall(struct.pack('<I', len(raw)) + raw)
            (mlen,) = struct.unpack('<I', _recv_exact(sock, 4))
            tid, _ = decode_motor_command(_recv_exact(sock, mlen))
            assert tid == 99
        with urllib.request.urlopen(f'http://127.0.0.1:{http_port}/api/snapshot', timeout=2.0) as resp:
            wake_snap = json.loads(resp.read().decode('utf-8'))
        assert wake_snap['latest']['is_dreaming'] is False
        assert wake_snap['latest']['tick'] > dream_snap['latest']['tick']
    finally:
        daemon._running = False
        th.join(timeout=10.0)

    # 6) Verify shutdown saved atomic checkpoint.pt and next instance restores it
    assert (ckpt_dir / 'checkpoint.pt').exists()
    saved_tick = daemon.brain.hierarchy.tick
    args2 = build_arg_parser().parse_args([
        '--device', 'cpu', '--checkpoint-dir', str(ckpt_dir), '--no-monitor'
    ])
    daemon2 = LivingBrainDaemon(args2)
    assert daemon2.brain.hierarchy.tick == saved_tick
