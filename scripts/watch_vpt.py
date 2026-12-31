"""WP-3A Automated Offline OpenAI VPT Zero-BP Mirror-Neuron Imitation & Blind Evaluation Engine.

Zero backpropagation, zero torch.optim, 100% @torch.no_grad():
  - Automatically backs up existing checkpoint -> checkpoint_before_vpt.pt
  - Splits last `--eval-clips` clips as a strict unseen blind evaluation set
  - Measures Baseline vs Post-VPT metrics with plasticity_enabled=False
  - Interleaves 200-tick silent MCPC dreaming after each training clip for fast->slow consolidation
  - Tracks real wall-clock FPS, VRAM stability (vram_delta_mb), NaN=0, and dead_neurons=0.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from brain.config import BrainConfig
from brain.living_brain import LivingBrain
from contracts.io_contract import SensoryPacket
from scripts.vpt_dataset import (
    DEFAULT_CACHE_DIR,
    VPTClip,
    ensure_vpt_clips,
    iter_vpt_clip,
)

LOGGER = logging.getLogger(__name__)

CONT_NAMES = ("d_yaw", "d_pitch", "move_fb", "move_lr")
BIN_NAMES = ("jump", "sneak", "attack", "use", "hold_attack", "hold_use")
BIN_THRESHOLDS = {"jump": 0.50, "sneak": 0.50, "attack": 0.55, "use": 0.55, "hold_attack": 0.55, "hold_use": 0.55}


def _pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return 0.0
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    st = float(yt.std())
    sp = float(yp.std())
    if st < 1e-12 or sp < 1e-12:
        return 0.0
    cov = float(((yt - yt.mean()) * (yp - yp.mean())).mean())
    return float(max(-1.0, min(1.0, cov / (st * sp))))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with average tie ranks (zero sklearn dependency)."""
    yb = (y_true > 0.5)
    n_pos = int(yb.sum())
    n_neg = int(yb.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    scores = y_score.astype(np.float64)
    order = np.argsort(scores, kind='mergesort')
    sorted_scores = scores[order]
    sorted_pos = yb[order]

    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    n = scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[sorted_pos].sum())
    auc = (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    yt = (y_true > 0.5)
    yp = (y_prob > threshold)
    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    tn = int((~yt & ~yp).sum())
    total = max(1, tp + fp + fn + tn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    brier = float(np.mean((y_prob.astype(np.float64) - yt.astype(np.float64)) ** 2))
    return {
        'accuracy': round(float(acc), 5),
        'precision': round(float(prec), 5),
        'recall': round(float(rec), 5),
        'f1': round(float(f1), 5),
        'auc': round(_roc_auc(y_true, y_prob), 5),
        'pearson_r': round(_pearson_r(y_true, y_prob), 5),
        'brier_mse': round(brier, 6),
        'pos_rate': round(float(yt.mean()), 5),
        'pred_mean': round(float(y_prob.mean()), 5),
    }


def _vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _snapshot_brain(brain: LivingBrain) -> Dict[str, Any]:
    return {
        'hierarchy': copy.deepcopy(brain.hierarchy.state_dict()),
        'motor': copy.deepcopy(brain.motor.state_dict()),
        'prev_motor': brain._prev_motor.clone(),
        'plasticity_enabled': brain.cfg.plasticity_enabled,
    }


def _restore_brain(brain: LivingBrain, snap: Dict[str, Any]) -> None:
    brain.hierarchy.load_state_dict(snap['hierarchy'])
    brain.motor.load_state_dict(snap['motor'])
    brain._prev_motor.copy_(snap['prev_motor'])
    brain.cfg.plasticity_enabled = bool(snap['plasticity_enabled'])
    brain._invalidate_cuda_graphs()


@torch.no_grad()
def evaluate_clips(
    brain: LivingBrain,
    clips: Sequence[VPTClip],
    max_frames_per_clip: int = 0,
) -> Dict[str, Any]:
    """Evaluate unseen VPT clips with plasticity_enabled=False without mutating brain weights."""
    snap = _snapshot_brain(brain)
    brain.cfg.plasticity_enabled = False
    brain._invalidate_cuda_graphs()

    y_true_list: List[np.ndarray] = []
    y_pred_list: List[np.ndarray] = []
    fe_ext_list: List[float] = []
    dead_l_max = 0
    dead_h_max = 0
    nan_count = 0
    skipped_gui = 0
    t0 = time.perf_counter()

    try:
        for clip in clips:
            brain.reset_temporal_context()
            for frame, act in iter_vpt_clip(clip, max_frames=max_frames_per_clip):
                if not act.valid:
                    brain.reset_temporal_context()
                    skipped_gui += 1
                    continue
                pkt = SensoryPacket(
                    sensory_present=True,
                    frame_rgb=frame,
                    proprio=torch.tensor(act.proprio_8, dtype=torch.float32),
                    tick_id=act.frame_idx,
                )
                pred_cmd, tel = brain.imitate_step(
                    pkt,
                    act.action_8,
                    is_sustained_attack=act.hold_attack,
                    is_sustained_use=act.hold_use,
                    update_motor=False,
                )
                pred_10 = np.array(
                    [
                        pred_cmd.d_yaw,
                        pred_cmd.d_pitch,
                        pred_cmd.move_fb,
                        pred_cmd.move_lr,
                        pred_cmd.jump,
                        pred_cmd.sneak,
                        pred_cmd.attack,
                        pred_cmd.use,
                        tel.hold_attack,
                        tel.hold_use,
                    ],
                    dtype=np.float32,
                )
                true_10 = np.array(
                    [*act.action_8, act.hold_attack, act.hold_use], dtype=np.float32
                )
                if (not np.all(np.isfinite(pred_10))) or (not math.isfinite(tel.free_energy_ext)):
                    nan_count += 1
                y_true_list.append(true_10)
                y_pred_list.append(pred_10)
                fe_ext_list.append(float(tel.free_energy_ext))
                dead_l_max = max(dead_l_max, int(tel.dead_neurons_l))
                dead_h_max = max(dead_h_max, int(tel.dead_neurons_h))
    finally:
        _restore_brain(brain, snap)

    elapsed = max(1e-6, time.perf_counter() - t0)
    n_frames = len(y_true_list)
    if n_frames == 0:
        raise RuntimeError("Evaluation set produced 0 valid frames")
    yt = np.stack(y_true_list, axis=0)
    yp = np.stack(y_pred_list, axis=0)

    cont_metrics: Dict[str, Dict[str, float]] = {}
    cont_mses: List[float] = []
    for i, name in enumerate(CONT_NAMES):
        mse = float(np.mean((yp[:, i] - yt[:, i]) ** 2))
        r = _pearson_r(yt[:, i], yp[:, i])
        cont_mses.append(mse)
        cont_metrics[name] = {'mse': round(mse, 6), 'pearson_r': round(r, 5)}

    bin_metrics: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(BIN_NAMES):
        idx = 4 + j
        bin_metrics[name] = _binary_metrics(yt[:, idx], yp[:, idx], BIN_THRESHOLDS[name])

    return {
        'num_clips': len(clips),
        'valid_frames': n_frames,
        'skipped_gui_frames': skipped_gui,
        'eval_fps': round(n_frames / elapsed, 2),
        'fe_ext_mean': round(float(np.mean(fe_ext_list)), 6),
        'cont_mse_mean': round(float(np.mean(cont_mses)), 6),
        'continuous': cont_metrics,
        'binary': bin_metrics,
        'nan_count': nan_count,
        'dead_neurons_l_max': dead_l_max,
        'dead_neurons_h_max': dead_h_max,
    }


@torch.no_grad()
def train_on_clips(
    brain: LivingBrain,
    train_clips: Sequence[VPTClip],
    epochs: int = 1,
    dream_ticks: int = 200,
    max_frames_per_clip: int = 0,
) -> Dict[str, Any]:
    """Stream VPT training clips through zero-BP imitate_step with inter-clip dreaming."""
    brain.cfg.plasticity_enabled = True
    brain._invalidate_cuda_graphs()

    vram_start = _vram_mb(brain.device)
    vram_peak = vram_start
    total_valid = 0
    total_gui_skipped = 0
    total_dream = 0
    nan_count = 0
    dead_l_max = 0
    dead_h_max = 0
    per_clip_logs: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for ep in range(max(1, epochs)):
        for ci, clip in enumerate(train_clips):
            brain.reset_temporal_context()
            t_clip = time.perf_counter()
            clip_valid = 0
            clip_gui = 0
            fe_sum = 0.0
            for frame, act in iter_vpt_clip(clip, max_frames=max_frames_per_clip):
                if not act.valid:
                    brain.reset_temporal_context()
                    clip_gui += 1
                    continue
                pkt = SensoryPacket(
                    sensory_present=True,
                    frame_rgb=frame,
                    proprio=torch.tensor(act.proprio_8, dtype=torch.float32),
                    tick_id=act.frame_idx,
                )
                _, tel = brain.imitate_step(
                    pkt,
                    act.action_8,
                    is_sustained_attack=act.hold_attack,
                    is_sustained_use=act.hold_use,
                    update_motor=True,
                )
                if not math.isfinite(tel.free_energy_ext):
                    nan_count += 1
                fe_sum += float(tel.free_energy_ext)
                dead_l_max = max(dead_l_max, int(tel.dead_neurons_l))
                dead_h_max = max(dead_h_max, int(tel.dead_neurons_h))
                clip_valid += 1

            # Inter-clip silent dreaming consolidation (sensory_present=False)
            for d_idx in range(max(0, dream_ticks)):
                _, dtel = brain.step(
                    SensoryPacket(sensory_present=False, tick_id=d_idx),
                    return_snapshots=False,
                )
                dead_l_max = max(dead_l_max, int(dtel.dead_neurons_l))
                dead_h_max = max(dead_h_max, int(dtel.dead_neurons_h))
                total_dream += 1

            clip_sec = max(1e-6, time.perf_counter() - t_clip)
            clip_fps = clip_valid / clip_sec
            vram_now = _vram_mb(brain.device)
            vram_peak = max(vram_peak, vram_now)
            total_valid += clip_valid
            total_gui_skipped += clip_gui
            log_entry = {
                'epoch': ep + 1,
                'clip_idx': ci + 1,
                'clip_id': clip.clip_id,
                'valid_frames': clip_valid,
                'gui_skipped': clip_gui,
                'dream_ticks': dream_ticks,
                'fe_ext_mean': round(fe_sum / max(1, clip_valid), 6),
                'fps': round(clip_fps, 2),
                'vram_mb': round(vram_now, 2),
            }
            per_clip_logs.append(log_entry)
            LOGGER.info(
                "[ep %d/%d clip %02d/%02d] %s valid=%d gui_skip=%d dream=%d fe_ext=%.5f fps=%.1f vram=%.1fMB",
                ep + 1,
                epochs,
                ci + 1,
                len(train_clips),
                clip.clip_id,
                clip_valid,
                clip_gui,
                dream_ticks,
                log_entry['fe_ext_mean'],
                clip_fps,
                vram_now,
            )

    vram_end = _vram_mb(brain.device)
    elapsed_all = max(1e-6, time.perf_counter() - t_all)
    return {
        'epochs': epochs,
        'train_clips': len(train_clips),
        'total_valid_frames': total_valid,
        'total_gui_skipped': total_gui_skipped,
        'total_dream_ticks': total_dream,
        'elapsed_sec': round(elapsed_all, 2),
        'train_fps': round(total_valid / elapsed_all, 2),
        'vram_start_mb': round(vram_start, 2),
        'vram_end_mb': round(vram_end, 2),
        'vram_peak_mb': round(vram_peak, 2),
        'vram_delta_mb': round(vram_end - vram_start, 2),
        'nan_count': nan_count,
        'dead_neurons_l_max': dead_l_max,
        'dead_neurons_h_max': dead_h_max,
        'clips': per_clip_logs,
    }


def atomic_save_checkpoint(brain: LivingBrain, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    brain.save_checkpoint(tmp)
    os.replace(tmp, path)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _print_comparison_table(base: Dict[str, Any], post: Dict[str, Any]) -> None:
    print("\n================ WP-3A Blind VPT Evaluation (Baseline vs Post-VPT) ================")
    fe0, fe1 = base['fe_ext_mean'], post['fe_ext_mean']
    fe_pct = ((fe1 - fe0) / max(1e-9, fe0)) * 100.0
    cm0, cm1 = base['cont_mse_mean'], post['cont_mse_mean']
    cm_pct = ((cm1 - cm0) / max(1e-9, cm0)) * 100.0
    print(f"Visual fe_ext mean      : {fe0:.6f} -> {fe1:.6f} ({fe_pct:+.2f}%)")
    print(f"Continuous 4-DOF MSE    : {cm0:.6f} -> {cm1:.6f} ({cm_pct:+.2f}%)")
    for name in CONT_NAMES:
        b, p = base['continuous'][name], post['continuous'][name]
        pct = ((p['mse'] - b['mse']) / max(1e-9, b['mse'])) * 100.0
        print(f"  - {name:8s} MSE={b['mse']:.5f}->{p['mse']:.5f} ({pct:+.1f}%)  r={b['pearson_r']:+.4f}->{p['pearson_r']:+.4f}")
    for name in ('attack', 'hold_attack', 'jump', 'use', 'hold_use'):
        b, p = base['binary'][name], post['binary'][name]
        print(
            f"  - {name:11s} acc={b['accuracy']:.4f}->{p['accuracy']:.4f} "
            f"F1={b['f1']:.4f}->{p['f1']:.4f} AUC={b['auc']:.4f}->{p['auc']:.4f} "
            f"r={b['pearson_r']:+.4f}->{p['pearson_r']:+.4f}"
        )
    print("===================================================================================\n")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WP-3A Automated VPT Zero-BP Mirror-Neuron Watch Engine")
    p.add_argument("--num-clips", type=int, default=25)
    p.add_argument("--eval-clips", type=int, default=3)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dtype", type=str, default="float32", choices=("float32", "float16"))
    p.add_argument("--checkpoint", type=str, default=str(Path.home() / ".local/share/zerobp-brain/checkpoint.pt"))
    p.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--dream-ticks", type=int, default=200)
    p.add_argument("--max-frames-per-clip", type=int, default=0)
    p.add_argument("--download-workers", type=int, default=4)
    p.add_argument("--stride", type=int, default=17)
    p.add_argument("--report-path", type=str, default=str(Path.home() / ".local/share/zerobp-brain/wp3a_vpt_report.json"))
    p.add_argument("--no-save", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.num_clips <= args.eval_clips:
        raise ValueError("--num-clips must be strictly greater than --eval-clips")

    ckpt_path = Path(args.checkpoint).expanduser()
    backup_path = ckpt_path.with_name('checkpoint_before_vpt.pt')
    if ckpt_path.exists() and not backup_path.exists():
        shutil.copy2(ckpt_path, backup_path)
        LOGGER.info("Backed up pre-VPT checkpoint to %s", backup_path)

    clips = ensure_vpt_clips(
        num_clips=args.num_clips,
        cache_dir=Path(args.cache_dir),
        workers=args.download_workers,
        stride=args.stride,
    )
    if len(clips) <= args.eval_clips:
        raise RuntimeError(f"Only obtained {len(clips)} valid VPT clips; need > {args.eval_clips}")

    train_clips = clips[: -args.eval_clips]
    eval_clips = clips[-args.eval_clips :]
    LOGGER.info("Prepared %d VPT clips (%d train, %d strict blind eval)", len(clips), len(train_clips), len(eval_clips))

    cfg = BrainConfig.v100_minecraft_720p(device=args.device, dtype=args.dtype)
    brain = LivingBrain(cfg)
    if ckpt_path.exists():
        brain.load_checkpoint(ckpt_path)
        LOGGER.info("Loaded starting checkpoint %s at tick=%d", ckpt_path, brain.hierarchy.tick)
    else:
        LOGGER.info("No existing checkpoint at %s; starting fresh brain", ckpt_path)

    LOGGER.info("Running Baseline blind evaluation (plasticity_enabled=False)...")
    baseline_eval = evaluate_clips(brain, eval_clips, max_frames_per_clip=args.max_frames_per_clip)

    LOGGER.info("Starting zero-BP mirror-neuron VPT watching (%d clips x %d epoch)...", len(train_clips), args.epochs)
    train_stats = train_on_clips(
        brain,
        train_clips,
        epochs=args.epochs,
        dream_ticks=args.dream_ticks,
        max_frames_per_clip=args.max_frames_per_clip,
    )

    LOGGER.info("Running Post-VPT blind evaluation (plasticity_enabled=False)...")
    post_eval = evaluate_clips(brain, eval_clips, max_frames_per_clip=args.max_frames_per_clip)
    _print_comparison_table(baseline_eval, post_eval)

    if not args.no_save:
        brain.reset_temporal_context()
        atomic_save_checkpoint(brain, ckpt_path)
        LOGGER.info("Atomically saved Post-VPT checkpoint to %s (tick=%d)", ckpt_path, brain.hierarchy.tick)

    report = {
        'config': {
            'num_clips': len(clips),
            'train_clips': [c.clip_id for c in train_clips],
            'eval_clips': [c.clip_id for c in eval_clips],
            'epochs': args.epochs,
            'dream_ticks': args.dream_ticks,
            'device': args.device,
            'dtype': args.dtype,
            'checkpoint': str(ckpt_path),
            'backup_checkpoint': str(backup_path),
        },
        'baseline_eval': baseline_eval,
        'train': train_stats,
        'post_eval': post_eval,
    }
    report_path = Path(args.report_path).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Saved WP-3A VPT report to %s", report_path)


if __name__ == "__main__":
    main()
