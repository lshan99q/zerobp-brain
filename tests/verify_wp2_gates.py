"""Automated WP-2 Hard-Gate Verifier (Gates 2, 3, 4, 5) with >=10min continuous closed-loop soak."""

from __future__ import annotations

import ast
import base64
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from daemon.time_chamber import RconClient

REPO = Path(__file__).resolve().parents[1]
STATE_DIR = Path(os.environ.get('ZEROBP_STATE_DIR', Path.home() / '.local/share/zerobp-brain'))
RUN_DIR = STATE_DIR / 'run'
LOG_DIR = STATE_DIR / 'logs'
PYTHON_BIN = sys.executable


def get_monitor_port() -> int:
    p = RUN_DIR / 'monitor_port'
    if p.exists():
        return int(p.read_text(encoding='utf-8').strip())
    return 8088


def http_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        assert r.status == 200
        return json.loads(r.read().decode('utf-8'))


def read_cpu_totals() -> Tuple[int, int]:
    line = Path('/proc/stat').read_text(encoding='utf-8').splitlines()[0]
    parts = [int(x) for x in line.split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    return sum(parts), idle


def read_nvidia_smi() -> List[Dict[str, Any]]:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
        text=True,
        timeout=5,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 5:
            rows.append({
                'index': int(parts[0]),
                'name': parts[1],
                'util_pct': float(parts[2]),
                'mem_used_mb': float(parts[3]),
                'mem_total_mb': float(parts[4]),
            })
    return rows


def read_brain_vram_mb(pid: int) -> Optional[float]:
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2 and int(parts[0]) == pid:
                return float(parts[1])
    except Exception:
        pass
    return None


def query_mc_tick() -> Dict[str, Any]:
    rc = RconClient('127.0.0.1', 25575, os.environ.get('ZEROBP_RCON_PASSWORD', 'zerobp_rcon_2026'), 3.0)
    try:
        reply = rc.command('tick query')
    finally:
        rc.close()
    m_rate = re.search(r'Target tick rate:\s*([0-9.]+)', reply)
    m_mspt = re.search(r'Average time per tick:\s*([0-9.]+)ms', reply)
    m_p95 = re.search(r'P95:\s*([0-9.]+)ms', reply)
    target = float(m_rate.group(1)) if m_rate else 0.0
    mspt = float(m_mspt.group(1)) if m_mspt else 0.0
    actual_tps = min(target, 1000.0 / mspt) if mspt > 0 else target
    return {'raw': reply, 'target_tps': target, 'avg_mspt': mspt, 'p95_mspt': float(m_p95.group(1)) if m_p95 else 0.0, 'actual_server_tps': round(actual_tps, 2)}


def read_latest_client_rtt() -> Optional[float]:
    log_path = LOG_DIR / 'mc_client.log'
    if not log_path.exists():
        return None
    lines = log_path.read_text(encoding='utf-8', errors='ignore').splitlines()
    for line in reversed(lines[-200:]):
        m = re.search(r'avg_rtt_ms=([0-9.]+)', line)
        if m:
            return float(m.group(1))
    return None


def read_proc_cpu_pct(pid: int) -> float:
    try:
        out = subprocess.check_output(['ps', '-p', str(pid), '-o', '%cpu='], text=True, timeout=3).strip()
        return float(out) if out else 0.0
    except Exception:
        return 0.0


def check_gate2_zero_backward() -> Dict[str, Any]:
    dirs = ['brain', 'daemon', 'monitor', 'bridge', 'deploy']
    backward_hits: List[str] = []
    optim_hits: List[str] = []
    files_scanned = 0
    for d in dirs:
        pdir = REPO / d
        if not pdir.exists():
            continue
        for py in sorted(pdir.rglob('*.py')):
            files_scanned += 1
            src = py.read_text(encoding='utf-8')
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'backward':
                    backward_hits.append(f'{py.relative_to(REPO)}:{node.lineno}')
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if 'torch.optim' in alias.name:
                            optim_hits.append(f'{py.relative_to(REPO)}:{node.lineno}')
                if isinstance(node, ast.ImportFrom) and node.module and 'torch.optim' in node.module:
                    optim_hits.append(f'{py.relative_to(REPO)}:{node.lineno}')
    return {
        'passed': len(backward_hits) == 0 and len(optim_hits) == 0,
        'files_scanned': files_scanned,
        'backward_hits': backward_hits,
        'optim_hits': optim_hits,
    }


def check_gate5a_readonly_panel(port: int) -> Dict[str, Any]:
    base = f'http://127.0.0.1:{port}'
    with urllib.request.urlopen(f'{base}/', timeout=5) as r:
        idx_status = r.status
        idx_body = r.read().decode('utf-8')
    health = http_json(f'{base}/healthz')
    snap1 = http_json(f'{base}/api/snapshot')
    time.sleep(1.2)
    snap2 = http_json(f'{base}/api/snapshot')

    post_status = None
    try:
        req = urllib.request.Request(f'{base}/api/snapshot', data=b'{}', method='POST')
        urllib.request.urlopen(req, timeout=3)
        post_status = 200
    except urllib.error.HTTPError as e:
        post_status = e.code

    img_sizes = {}
    for k in ('real_fovea', 'real_periph', 'dream_fovea', 'dream_periph'):
        uri = snap2.get('images', {}).get(k, '')
        if uri.startswith('data:image/png;base64,'):
            raw = base64.b64decode(uri.split(',', 1)[1])
            img_sizes[k] = len(raw) if raw[:8] == b'\x89PNG\r\n\x1a\n' else 0
        else:
            img_sizes[k] = 0

    passed = (
        idx_status == 200
        and 'LivingBrain Observatory' in idx_body
        and health.get('ok') is True
        and health.get('readonly') is True
        and post_status == 405
        and snap2['latest']['tick'] > snap1['latest']['tick']
        and all(v > 100 for v in img_sizes.values())
        and math.isfinite(snap2['latest']['free_energy_ext'])
    )
    return {
        'passed': passed,
        'port': port,
        'index_status': idx_status,
        'post_status': post_status,
        'tick_1': snap1['latest']['tick'],
        'tick_2': snap2['latest']['tick'],
        'image_png_bytes': img_sizes,
    }


def summarize_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not samples:
        return {'count': 0}
    return {
        'count': len(samples),
        'server_actual_tps_mean': round(statistics.mean(s['server_actual_tps'] for s in samples), 2),
        'server_mspt_mean': round(statistics.mean(s['server_mspt'] for s in samples), 2),
        'brain_measured_tps_mean': round(statistics.mean(s['brain_tps'] for s in samples), 2),
        'brain_step_ms_mean': round(statistics.mean(s['step_ms'] for s in samples), 2),
        'client_rtt_ms_mean': round(statistics.mean(s['client_rtt_ms'] for s in samples if s['client_rtt_ms'] is not None), 2),
        'host_cpu_pct_mean': round(statistics.mean(s['host_cpu_pct'] for s in samples), 2),
        'host_cpu_pct_max': round(max(s['host_cpu_pct'] for s in samples), 2),
        'gpu0_mem_used_mb_min': min(s['gpu0_mem_mb'] for s in samples),
        'gpu0_mem_used_mb_max': max(s['gpu0_mem_mb'] for s in samples),
        'brain_vram_mb_min': min(s['brain_vram_mb'] for s in samples if s['brain_vram_mb'] is not None),
        'brain_vram_mb_max': max(s['brain_vram_mb'] for s in samples if s['brain_vram_mb'] is not None),
        'free_energy_ext_first': samples[0]['fe_ext'],
        'free_energy_ext_last': samples[-1]['fe_ext'],
        'max_dead_neurons_l': max(s['dead_l'] for s in samples),
        'max_dead_neurons_h': max(s['dead_h'] for s in samples),
        'any_nan': any(s['any_nan'] for s in samples),
        'any_dreaming': any(s['is_dreaming'] for s in samples),
    }


def main() -> None:
    port = get_monitor_port()
    report: Dict[str, Any] = {'started_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'monitor_port': port}

    print('[Gate 2] Running AST + import static scan for .backward() / torch.optim...', flush=True)
    report['gate2_zero_backward'] = check_gate2_zero_backward()
    print('  -> Gate 2:', report['gate2_zero_backward'], flush=True)

    print(f'[Gate 5a] Checking read-only Web panel on :{port}...', flush=True)
    report['gate5a_readonly_panel'] = check_gate5a_readonly_panel(port)
    print('  -> Gate 5a:', report['gate5a_readonly_panel'], flush=True)

    brain_pid = int((RUN_DIR / 'brain_daemon.pid').read_text().strip())
    srv_pid = int((RUN_DIR / 'mc_server.pid').read_text().strip())
    cli_pid = int((RUN_DIR / 'mc_client.pid').read_text().strip())
    tc_pid = int((RUN_DIR / 'time_chamber.pid').read_text().strip())

    # Continuous >= 10 min (630s) soak test containing 5x -> 1x (Gate 4 human join 90s) -> 5x
    SOAK_TOTAL_SEC = 630.0
    HUMAN_JOIN_AT = 90.0
    HUMAN_HOLD_SEC = 90.0
    SAMPLE_EVERY = 10.0

    print(f'[Gate 3 & 4] Starting continuous {SOAK_TOTAL_SEC:.0f}s (>=10 min) closed-loop soak test...', flush=True)
    t0 = time.monotonic()
    prev_cpu_total, prev_cpu_idle = read_cpu_totals()
    time.sleep(1.0)

    samples_5x: List[Dict[str, Any]] = []
    samples_1x: List[Dict[str, Any]] = []
    human_proc: Optional[subprocess.Popen] = None
    human_joined = False
    human_left_at: Optional[float] = None
    gate4_events: Dict[str, Any] = {'switched_to_20': False, 'restored_to_100': False}
    prev_tick = -1
    monotonic_ok = True
    crashes: List[str] = []
    start_tick = http_json(f'http://127.0.0.1:{port}/api/snapshot')['latest']['tick']

    while True:
        elapsed = time.monotonic() - t0
        if elapsed >= SOAK_TOTAL_SEC:
            break

        # Trigger Gate 4 simulated human join at HUMAN_JOIN_AT
        if not human_joined and elapsed >= HUMAN_JOIN_AT:
            print(f'  [{elapsed:5.1f}s] [Gate 4] Launching simulated human player HumanTester for {HUMAN_HOLD_SEC:.0f}s...', flush=True)
            human_proc = subprocess.Popen(
                [PYTHON_BIN, str(REPO / 'tests/sim_human_join_1_21_1.py'), '--username', 'HumanTester', '--hold-sec', str(HUMAN_HOLD_SEC)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            human_joined = True

        # Reap simulated human player after it finishes
        if human_proc is not None and human_proc.poll() is not None:
            out_txt = human_proc.stdout.read() if human_proc.stdout else ''
            gate4_events['sim_human_rc'] = human_proc.returncode
            gate4_events['sim_human_output'] = out_txt.strip()
            human_left_at = time.monotonic()
            print(f'  [{elapsed:5.1f}s] [Gate 4] HumanTester disconnected (rc={human_proc.returncode}). Waiting for 5s cooldown -> 100 TPS...', flush=True)
            human_proc = None

        # Check process liveness
        for name, pid in (('brain_daemon', brain_pid), ('mc_server', srv_pid), ('mc_client', cli_pid), ('time_chamber', tc_pid)):
            try:
                os.kill(pid, 0)
            except OSError:
                crashes.append(f'{name}(pid={pid}) dead at {elapsed:.1f}s')

        snap = http_json(f'http://127.0.0.1:{port}/api/snapshot')
        lat = snap['latest']
        ws = snap['world_speed']
        tick_info = query_mc_tick()
        cur_cpu_total, cur_cpu_idle = read_cpu_totals()
        dt_cpu = max(1, cur_cpu_total - prev_cpu_total)
        di_cpu = cur_cpu_idle - prev_cpu_idle
        host_cpu_pct = round(100.0 * (1.0 - di_cpu / dt_cpu), 2)
        prev_cpu_total, prev_cpu_idle = cur_cpu_total, cur_cpu_idle

        gpus = read_nvidia_smi()
        gpu0_mem = gpus[0]['mem_used_mb'] if gpus else 0.0
        brain_vram = read_brain_vram_mb(brain_pid)
        cli_rtt = read_latest_client_rtt()

        cur_tick = int(lat['tick'])
        if cur_tick <= prev_tick:
            monotonic_ok = False
        prev_tick = cur_tick

        any_nan = any(not math.isfinite(float(lat[k])) for k in ('free_energy_ext', 'free_energy_intero', 'free_energy_hier', 'modulator_surprise', 'step_ms', 'max_weight_norm'))

        sample = {
            'elapsed_s': round(elapsed, 1),
            'tick': cur_tick,
            'mode': ws.get('mode'),
            'target_tps': tick_info['target_tps'],
            'server_actual_tps': tick_info['actual_server_tps'],
            'server_mspt': tick_info['avg_mspt'],
            'brain_tps': float(lat['measured_tps']),
            'step_ms': float(lat['step_ms']),
            'client_rtt_ms': cli_rtt,
            'host_cpu_pct': host_cpu_pct,
            'gpu0_mem_mb': gpu0_mem,
            'brain_vram_mb': brain_vram,
            'fe_ext': float(lat['free_energy_ext']),
            'dead_l': int(lat['dead_neurons_l']),
            'dead_h': int(lat['dead_neurons_h']),
            'is_dreaming': bool(lat['is_dreaming']),
            'any_nan': any_nan,
        }

        if ws.get('human_online') and tick_info['target_tps'] <= 20.5:
            if not gate4_events['switched_to_20']:
                gate4_events['switched_to_20'] = True
                gate4_events['switched_to_20_at_s'] = round(elapsed, 1)
            # Skip the very first transition sample so rolling brain_tps reflects steady 1x
            if elapsed >= HUMAN_JOIN_AT + 12.0:
                samples_1x.append(sample)
        elif (not ws.get('human_online')) and tick_info['target_tps'] >= 99.0:
            if human_left_at is not None and not gate4_events['restored_to_100']:
                gate4_events['restored_to_100'] = True
                gate4_events['restored_delay_s'] = round(time.monotonic() - human_left_at, 1)
            # Steady 5x samples (exclude 10s right after transition)
            if human_left_at is None or (time.monotonic() - human_left_at) >= 12.0:
                samples_5x.append(sample)

        if int(elapsed) % 60 < SAMPLE_EVERY or elapsed < 15.0 or (HUMAN_JOIN_AT <= elapsed <= HUMAN_JOIN_AT + HUMAN_HOLD_SEC + 20.0):
            print(
                f'  [{elapsed:5.1f}s] mode={sample["mode"]} srv_tps={sample["server_actual_tps"]:.1f} (tgt={sample["target_tps"]:.0f}) '
                f'brain_tps={sample["brain_tps"]:.1f} step_ms={sample["step_ms"]:.2f} rtt={sample["client_rtt_ms"]} '
                f'cpu={sample["host_cpu_pct"]:.1f}% vram={sample["brain_vram_mb"]}MB tick={cur_tick} dead={sample["dead_l"]}/{sample["dead_h"]}',
                flush=True,
            )
        time.sleep(SAMPLE_EVERY)

    end_tick = http_json(f'http://127.0.0.1:{port}/api/snapshot')['latest']['tick']
    soak_duration = round(time.monotonic() - t0, 1)

    # Verify server log evidence for Gate 4
    srv_log = (LOG_DIR / 'mc_server.log').read_text(encoding='utf-8', errors='ignore')
    gate4_log_lines = [
        ln for ln in srv_log.splitlines()
        if any(k in ln for k in ('HumanTester', 'Set the target tick rate to'))
    ][-12:]
    gate4_events['server_log_excerpt'] = gate4_log_lines
    gate4_events['passed'] = bool(gate4_events['switched_to_20'] and gate4_events['restored_to_100'])

    s5 = summarize_samples(samples_5x)
    s1 = summarize_samples(samples_1x)
    gate3_passed = (
        soak_duration >= 600.0
        and len(crashes) == 0
        and monotonic_ok
        and not s5.get('any_nan', True)
        and not s1.get('any_nan', True)
        and not s5.get('any_dreaming', True)
        and not s1.get('any_dreaming', True)
        and s5.get('max_dead_neurons_l', 1) == 0
        and s5.get('max_dead_neurons_h', 1) == 0
    )
    report['gate3_soak_10min'] = {
        'passed': gate3_passed,
        'duration_sec': soak_duration,
        'start_tick': start_tick,
        'end_tick': end_tick,
        'ticks_advanced': end_tick - start_tick,
        'monotonic_ok': monotonic_ok,
        'crashes': crashes,
        'mode_5x_summary': s5,
        'mode_1x_summary': s1,
        'gpu_snapshot': read_nvidia_smi(),
        'process_cpu_pct': {
            'brain_daemon': read_proc_cpu_pct(brain_pid),
            'mc_server': read_proc_cpu_pct(srv_pid),
            'mc_client': read_proc_cpu_pct(cli_pid),
            'time_chamber': read_proc_cpu_pct(tc_pid),
        },
    }
    report['gate4_human_auto_speed'] = gate4_events

    # Gate 5b: Temporarily stop mc_client for 6s -> confirm is_dreaming=True -> restart mc_client -> confirm is_dreaming=False & memory preserved
    print('[Gate 5b] Testing disconnect spontaneous dreaming & seamless reconnect...', flush=True)
    pre_stop_tick = http_json(f'http://127.0.0.1:{port}/api/snapshot')['latest']['tick']
    os.kill(cli_pid, signal.SIGTERM)
    for _ in range(20):
        try:
            os.kill(cli_pid, 0)
            time.sleep(0.25)
        except OSError:
            break
    (RUN_DIR / 'mc_client.pid').unlink(missing_ok=True)
    time.sleep(6.0)
    dream_snap = http_json(f'http://127.0.0.1:{port}/api/snapshot')
    dream_tick_1 = dream_snap['latest']['tick']
    time.sleep(2.0)
    dream_snap_2 = http_json(f'http://127.0.0.1:{port}/api/snapshot')
    dream_tick_2 = dream_snap_2['latest']['tick']
    dream_png_ok = dream_snap_2['images'].get('dream_fovea', '').startswith('data:image/png;base64,')

    # Restart mc_client via deploy/start_all.sh (idempotent; keeps brain_daemon/mc_server/time_chamber untouched)
    subprocess.check_call(['bash', str(REPO / 'deploy/start_all.sh')], cwd=str(REPO))
    awake_snap = None
    for _ in range(60):
        s = http_json(f'http://127.0.0.1:{port}/api/snapshot')
        if s['latest']['is_dreaming'] is False and s['latest']['tick'] > dream_tick_2 + 5:
            awake_snap = s
            break
        time.sleep(1.0)

    gate5b_passed = (
        dream_snap['latest']['is_dreaming'] is True
        and dream_tick_2 > dream_tick_1 >= pre_stop_tick
        and dream_png_ok
        and awake_snap is not None
        and awake_snap['latest']['is_dreaming'] is False
        and awake_snap['latest']['tick'] > dream_tick_2
    )
    report['gate5b_disconnect_dreaming'] = {
        'passed': gate5b_passed,
        'pre_stop_tick': pre_stop_tick,
        'dream_tick_1': dream_tick_1,
        'dream_tick_2': dream_tick_2,
        'dream_is_dreaming': dream_snap['latest']['is_dreaming'],
        'dream_png_ok': dream_png_ok,
        'recovered_tick': awake_snap['latest']['tick'] if awake_snap else None,
        'recovered_is_dreaming': awake_snap['latest']['is_dreaming'] if awake_snap else None,
    }

    out_json = STATE_DIR / 'wp2_verification_report.json'
    out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\n=== WP-2 VERIFICATION REPORT SAVED TO', out_json, '===', flush=True)
    print(json.dumps(report, indent=2), flush=True)
    all_ok = all([
        report['gate2_zero_backward']['passed'],
        report['gate3_soak_10min']['passed'],
        report['gate4_human_auto_speed']['passed'],
        report['gate5a_readonly_panel']['passed'],
        report['gate5b_disconnect_dreaming']['passed'],
    ])
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
