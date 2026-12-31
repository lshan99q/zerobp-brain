"""Automated OpenAI VPT 10.0 dataset downloader, cleaner, and high-throughput ffmpeg streamer.

Strict alignment with bridge/fabric-living-body LivingBodyMod.java & BodyConfig.java:
  - maxYawDeg   = 4.5 deg/tick (positive d_yaw  => yaw increases  => turn right)
  - maxPitchDeg = 3.0 deg/tick (positive d_pitch => pitch increases => look down)
  - move_fb: W = +1.0 (forwardKey > 0.20), S = -1.0 (backKey < -0.20)
  - move_lr: D = +1.0 (rightKey   > 0.20), A = -1.0 (leftKey < -0.20)
  - jump: Space (> 0.50), sneak: Shift (> 0.50)
  - attack: mouse button 0 (> 0.55), use: mouse button 1 (> 0.55)
  - hold_attack = 1.0 iff button 0 held continuously >= 3 non-GUI frames
  - hold_use    = 1.0 iff button 1 held continuously >= 3 non-GUI frames
  - GUI frames (isGuiOpen or isGuiInventory) are masked invalid (no motor imitation update)
  - All downloaded files live outside the Git repo (default: ~/.cache/zerobp-brain/vpt/).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Iterator, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)

VPT_INDEX_URL = "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_10xx_Jun_29.json"
VPT_MULTI_SOURCES: dict[str, str] = {
    "10xx": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_10xx_Jun_29.json",
    "8xx": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_8xx_Jun_29.json",
    "6xx": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_6xx_Jun_29.json",
}
# Interleave pattern per 10 training slots: 5x 10xx (50%) + 3x 8xx (30%) + 2x 6xx (20%)
DEFAULT_SOURCE_PATTERN: Tuple[str, ...] = (
    "10xx", "8xx", "10xx", "6xx", "10xx", "8xx", "10xx", "8xx", "10xx", "6xx",
)
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "zerobp-brain" / "vpt"

# Exact LivingBodyMod / BodyConfig physical calibration
MAX_YAW_DEG: float = 4.5
MAX_PITCH_DEG: float = 3.0
MC_MOUSE_DEG_PER_PX: float = 0.15
HOLD_STREAK_FRAMES: int = 3
VPT_WIDTH: int = 640
VPT_HEIGHT: int = 360


@dataclass(frozen=True)
class VPTClipSpec:
    """Remote/local candidate clip specification from a specific VPT source index."""

    source: str
    basedir: str
    relpath: str
    clip_id: str


@dataclass(frozen=True)
class VPTClip:
    """Local cached pair of synchronized 360p MP4 and 20Hz JSONL."""

    clip_id: str
    mp4_path: Path
    jsonl_path: Path
    relpath: str
    source: str = "10xx"


@dataclass(frozen=True)
class VPTFrameAction:
    """Cleaned, LivingBodyMod-aligned per-tick action, hold gate, and proprioception."""

    frame_idx: int
    valid: bool
    is_gui_open: bool
    action_8: Tuple[float, float, float, float, float, float, float, float]
    hold_attack: float
    hold_use: float
    proprio_8: Tuple[float, float, float, float, float, float, float, float]


def wrap_degrees(delta: float) -> float:
    """Wrap angle difference to [-180, 180) degrees (matching MC MathHelper.wrapDegrees)."""
    d = (float(delta) + 180.0) % 360.0 - 180.0
    return d


def _clamp(val: float, lo: float, hi: float) -> float:
    if val != val:
        return 0.0
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def parse_vpt_jsonl_rows(rows: Sequence[dict]) -> List[VPTFrameAction]:
    """Parse VPT 20Hz JSONL rows into LivingBodyMod-aligned actions, holds, and proprioception."""
    n = len(rows)
    out: List[VPTFrameAction] = []
    att_streak = 0
    use_streak = 0
    prev_dyaw_deg = 0.0
    prev_dpitch_deg = 0.0
    prev_pos: Optional[Tuple[float, float, float]] = None

    for i, row in enumerate(rows):
        is_gui = bool(row.get("isGuiOpen", False) or row.get("isGuiInventory", False))
        mouse = row.get("mouse") or {}
        kb = row.get("keyboard") or {}
        keys = set(kb.get("keys") or ())
        buttons = set(mouse.get("buttons") or ())

        yaw_cur = row.get("yaw")
        pitch_cur = row.get("pitch")
        pitch_val = float(pitch_cur) if pitch_cur is not None else 0.0

        # Relative velocity proprioception (strictly delta-only, never raw world XYZ)
        vx = vy = vz = 0.0
        if all(k in row and row[k] is not None for k in ("xpos", "ypos", "zpos")):
            cur_pos = (float(row["xpos"]), float(row["ypos"]), float(row["zpos"]))
            if prev_pos is not None and not is_gui:
                vx = _clamp(cur_pos[0] - prev_pos[0], -2.0, 2.0)
                vy = _clamp(cur_pos[1] - prev_pos[1], -2.0, 2.0)
                vz = _clamp(cur_pos[2] - prev_pos[2], -2.0, 2.0)
            prev_pos = cur_pos
        else:
            prev_pos = None

        if is_gui:
            att_streak = 0
            use_streak = 0
            prev_dyaw_deg = 0.0
            prev_dpitch_deg = 0.0
            out.append(
                VPTFrameAction(
                    frame_idx=i,
                    valid=False,
                    is_gui_open=True,
                    action_8=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    hold_attack=0.0,
                    hold_use=0.0,
                    proprio_8=(
                        _clamp(pitch_val / 90.0, -1.0, 1.0),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                    ),
                )
            )
            continue

        # Camera delta alignment: VPT mouse.dx/dy at frame t produces yaw/pitch at frame t+1.
        # Prefer actual next-frame yaw/pitch delta (with +-180 wrap); fall back to mouse.dx/dy * 0.15.
        dx_px = float(mouse.get("dx", 0.0) or 0.0)
        dy_px = float(mouse.get("dy", 0.0) or 0.0)
        dx_deg_fallback = dx_px * MC_MOUSE_DEG_PER_PX
        dy_deg_fallback = dy_px * MC_MOUSE_DEG_PER_PX

        dyaw_deg = dx_deg_fallback
        dpitch_deg = dy_deg_fallback
        if i + 1 < n:
            nxt = rows[i + 1]
            nxt_gui = bool(nxt.get("isGuiOpen", False) or nxt.get("isGuiInventory", False))
            if not nxt_gui and yaw_cur is not None and nxt.get("yaw") is not None:
                cand_dyaw = wrap_degrees(float(nxt["yaw"]) - float(yaw_cur))
                # Guard against respawn/teleport angular discontinuity
                if not (abs(cand_dyaw) > 90.0 and abs(dx_deg_fallback) < 45.0):
                    dyaw_deg = cand_dyaw
            if not nxt_gui and pitch_cur is not None and nxt.get("pitch") is not None:
                cand_dpitch = float(nxt["pitch"]) - float(pitch_cur)
                if not (abs(cand_dpitch) > 60.0 and abs(dy_deg_fallback) < 30.0):
                    dpitch_deg = cand_dpitch

        d_yaw = _clamp(dyaw_deg / MAX_YAW_DEG, -1.0, 1.0)
        d_pitch = _clamp(dpitch_deg / MAX_PITCH_DEG, -1.0, 1.0)

        # 8-DOF movement & button mapping (strictly matching LivingBodyMod.java lines 205-212)
        move_fb = (1.0 if "key.keyboard.w" in keys else 0.0) - (
            1.0 if "key.keyboard.s" in keys else 0.0
        )
        move_lr = (1.0 if "key.keyboard.d" in keys else 0.0) - (
            1.0 if "key.keyboard.a" in keys else 0.0
        )
        jump = 1.0 if "key.keyboard.space" in keys else 0.0
        sneak = (
            1.0
            if ("key.keyboard.left.shift" in keys or "key.keyboard.right.shift" in keys)
            else 0.0
        )
        attack = 1.0 if 0 in buttons else 0.0
        use = 1.0 if 1 in buttons else 0.0

        att_streak = att_streak + 1 if attack > 0.5 else 0
        use_streak = use_streak + 1 if use > 0.5 else 0
        hold_attack = 1.0 if att_streak >= HOLD_STREAK_FRAMES else 0.0
        hold_use = 1.0 if use_streak >= HOLD_STREAK_FRAMES else 0.0

        proprio = (
            _clamp(pitch_val / 90.0, -1.0, 1.0),
            _clamp(prev_dyaw_deg / 30.0, -1.0, 1.0),
            _clamp(prev_dpitch_deg / 30.0, -1.0, 1.0),
            vx,
            vy,
            vz,
            1.0 if abs(vy) < 0.05 else 0.0,
            0.0,
        )
        prev_dyaw_deg = dyaw_deg
        prev_dpitch_deg = dpitch_deg

        out.append(
            VPTFrameAction(
                frame_idx=i,
                valid=True,
                is_gui_open=False,
                action_8=(d_yaw, d_pitch, move_fb, move_lr, jump, sneak, attack, use),
                hold_attack=hold_attack,
                hold_use=hold_use,
                proprio_8=proprio,
            )
        )
    return out


def load_vpt_actions(jsonl_path: Path) -> List[VPTFrameAction]:
    """Load and clean an entire VPT JSONL file."""
    rows: List[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return parse_vpt_jsonl_rows(rows)


def _download_file(url: str, dst: Path, timeout_sec: float = 45.0, min_bytes: int = 1024) -> bool:
    """Download URL to dst with resume support and atomic rename; returns True on success."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return True

    part = dst.with_name(dst.name + ".part")
    for attempt in range(3):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "zerobp-brain-wp3a/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = getattr(resp, 'status', 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                with open(part, mode) as out_fp:
                    shutil.copyfileobj(resp, out_fp, length=256 * 1024)
            if part.exists() and part.stat().st_size >= min_bytes:
                os.replace(part, dst)
                return True
        except (urllib.error.HTTPError,) as exc:
            if exc.code in (404, 403, 410):
                part.unlink(missing_ok=True)
                return False
            if exc.code == 416:
                part.unlink(missing_ok=True)
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return False


def _probe_mp4_valid(mp4_path: Path) -> bool:
    """Quickly verify MP4 is decodable by ffmpeg."""
    if not mp4_path.exists() or mp4_path.stat().st_size < 16384:
        return False
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-frames:v",
                "2",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def fetch_vpt_index(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    index_url: str = VPT_INDEX_URL,
    filename: Optional[str] = None,
) -> dict:
    """Download or read a cached OpenAI VPT index JSON."""
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    fname = filename or Path(index_url).name or "all_10xx_Jun_29.json"
    idx_path = cache_dir / fname
    if not idx_path.exists() or idx_path.stat().st_size < 1024:
        ok = _download_file(index_url, idx_path, timeout_sec=60.0, min_bytes=1024)
        if not ok:
            raise RuntimeError(f"Failed to download VPT index from {index_url}")
    return json.loads(idx_path.read_text(encoding="utf-8"))


def _download_single_clip(
    basedir: str,
    relpath: str,
    clips_dir: Path,
    min_valid_frames: int = 300,
    source: str = "10xx",
) -> Optional[VPTClip]:
    if not relpath.endswith(".mp4"):
        return None
    clip_id = Path(relpath).stem
    mp4_path = clips_dir / f"{clip_id}.mp4"
    jsonl_path = clips_dir / f"{clip_id}.jsonl"
    mp4_url = basedir + relpath
    jsonl_url = basedir + relpath[:-4] + ".jsonl"

    # Download jsonl first (smaller) so we can skip bad/empty clips before fetching MP4
    if not _download_file(jsonl_url, jsonl_path, timeout_sec=45.0, min_bytes=4096):
        return None
    actions = load_vpt_actions(jsonl_path)
    valid_cnt = sum(1 for a in actions if a.valid)
    if valid_cnt < min_valid_frames:
        jsonl_path.unlink(missing_ok=True)
        return None

    if not _download_file(mp4_url, mp4_path, timeout_sec=120.0, min_bytes=65536):
        jsonl_path.unlink(missing_ok=True)
        return None
    if not _probe_mp4_valid(mp4_path):
        mp4_path.unlink(missing_ok=True)
        jsonl_path.unlink(missing_ok=True)
        return None
    return VPTClip(
        clip_id=clip_id,
        mp4_path=mp4_path,
        jsonl_path=jsonl_path,
        relpath=relpath,
        source=source,
    )


def ensure_vpt_clips(
    num_clips: int = 25,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    index_url: str = VPT_INDEX_URL,
    stride: int = 17,
    workers: int = 4,
    min_valid_frames: int = 300,
) -> List[VPTClip]:
    """Ensure `num_clips` valid synchronized VPT clips exist in `cache_dir` (resumable, skips broken links)."""
    cache_dir = Path(cache_dir).expanduser()
    clips_dir = cache_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    idx = fetch_vpt_index(cache_dir, index_url=index_url)
    basedir = idx["basedir"]
    relpaths: List[str] = idx["relpaths"]
    if not relpaths:
        raise RuntimeError("VPT index contains no relpaths")

    # Deterministic spread across the 5661 clips to maximize scene diversity (forest, water, caves, plains)
    order = [(i * stride) % len(relpaths) for i in range(len(relpaths))]
    seen = set()
    candidates: List[str] = []
    for pos in order:
        rp = relpaths[pos]
        if rp not in seen:
            seen.add(rp)
            candidates.append(rp)

    selected: List[VPTClip] = []
    cursor = 0
    batch_size = max(workers * 2, 4)
    while len(selected) < num_clips and cursor < len(candidates):
        needed = num_clips - len(selected)
        batch = candidates[cursor : cursor + max(needed, batch_size)]
        cursor += len(batch)
        results_by_rp: dict[str, Optional[VPTClip]] = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            fut_map = {
                ex.submit(_download_single_clip, basedir, rp, clips_dir, min_valid_frames): rp
                for rp in batch
            }
            for fut in as_completed(fut_map):
                rp = fut_map[fut]
                try:
                    results_by_rp[rp] = fut.result()
                except Exception as exc:
                    LOGGER.warning("Skipping clip %s due to error: %s", rp, exc)
                    results_by_rp[rp] = None
        for rp in batch:
            clip = results_by_rp.get(rp)
            if clip is not None:
                selected.append(clip)
                if len(selected) >= num_clips:
                    break
    return selected


def _spread_order(items: Sequence[str], stride: int, offset: int = 0) -> List[str]:
    n = len(items)
    if n == 0:
        return []
    seen = set()
    out: List[str] = []
    for i in range(n):
        rp = items[(offset + i * stride) % n]
        if rp not in seen and rp.endswith(".mp4"):
            seen.add(rp)
            out.append(rp)
    return out


def plan_multisource_manifest(
    indices_by_source: dict[str, dict],
    *,
    eval_per_source: int = 2,
    eval_pool_per_source: int = 10,
    train_pool_size: int = 260,
    cached_clip_ids: Optional[set[str]] = None,
    exclude_eval_clip_ids: Optional[set[str]] = None,
    pattern: Sequence[str] = DEFAULT_SOURCE_PATTERN,
    stride: int = 19,
) -> Tuple[dict[str, List[VPTClipSpec]], List[VPTClipSpec]]:
    """Plan strictly disjoint blind-eval candidate pools and an interleaved 50/30/20 train pool.

    Guarantees zero clip_id overlap between any eval candidate and any train candidate.
    Existing cached clips are prioritized for training (never leaking into unseen blind eval).
    """
    cached = set(cached_clip_ids or ())
    excl_eval = set(exclude_eval_clip_ids or ()) | cached
    sources = tuple(s for s in ("10xx", "8xx", "6xx") if s in indices_by_source)
    if not sources:
        raise ValueError("indices_by_source must contain at least one of 10xx, 8xx, 6xx")

    eval_candidates: dict[str, List[VPTClipSpec]] = {}
    eval_reserved_ids: set[str] = set()
    per_source_train: dict[str, List[VPTClipSpec]] = {}

    for s_idx, src in enumerate(sources):
        idx = indices_by_source[src]
        basedir = idx["basedir"]
        relpaths = idx["relpaths"]
        # Reserve unseen blind-eval pool from a distinct offset slice (never overlapping cached/prior clips)
        eval_offset = (len(relpaths) // 2 + 137 * (s_idx + 1)) % max(1, len(relpaths))
        eval_ordered = _spread_order(relpaths, stride=23, offset=eval_offset)
        e_list: List[VPTClipSpec] = []
        for rp in eval_ordered:
            cid = Path(rp).stem
            if cid in excl_eval or cid in eval_reserved_ids:
                continue
            e_list.append(VPTClipSpec(source=src, basedir=basedir, relpath=rp, clip_id=cid))
            eval_reserved_ids.add(cid)
            if len(e_list) >= max(eval_per_source * 3, eval_pool_per_source):
                break
        eval_candidates[src] = e_list

        # Build train candidate queue: reuse already-cached valid clips first, then deterministic spread
        train_ordered = _spread_order(relpaths, stride=stride, offset=7 * s_idx)
        cached_specs: List[VPTClipSpec] = []
        fresh_specs: List[VPTClipSpec] = []
        seen_train_ids: set[str] = set()
        for rp in train_ordered:
            cid = Path(rp).stem
            if cid in eval_reserved_ids or cid in seen_train_ids:
                continue
            seen_train_ids.add(cid)
            spec = VPTClipSpec(source=src, basedir=basedir, relpath=rp, clip_id=cid)
            if cid in cached:
                cached_specs.append(spec)
            else:
                fresh_specs.append(spec)
        per_source_train[src] = cached_specs + fresh_specs

    # Interleave training specs following weighted pattern (default 50% 10xx / 30% 8xx / 20% 6xx)
    valid_pattern = [s for s in pattern if s in per_source_train]
    if not valid_pattern:
        valid_pattern = list(sources)
    cursors = {s: 0 for s in sources}
    interleaved_train: List[VPTClipSpec] = []
    seen_global: set[str] = set(eval_reserved_ids)
    pat_i = 0
    stalled = 0
    while len(interleaved_train) < train_pool_size and stalled < len(valid_pattern):
        src = valid_pattern[pat_i % len(valid_pattern)]
        pat_i += 1
        pool = per_source_train[src]
        picked = None
        while cursors[src] < len(pool):
            cand = pool[cursors[src]]
            cursors[src] += 1
            if cand.clip_id not in seen_global:
                seen_global.add(cand.clip_id)
                picked = cand
                break
        if picked is not None:
            interleaved_train.append(picked)
            stalled = 0
        else:
            stalled += 1

    return eval_candidates, interleaved_train


def ensure_multisource_eval_clips(
    eval_candidates: dict[str, List[VPTClipSpec]],
    *,
    eval_per_source: int = 2,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    workers: int = 6,
    min_valid_frames: int = 300,
) -> List[VPTClip]:
    """Download and lock fixed cross-source blind evaluation clips (e.g. 10xx*2 + 8xx*2 + 6xx*2)."""
    clips_dir = Path(cache_dir).expanduser() / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    locked: List[VPTClip] = []
    for src in ("10xx", "8xx", "6xx"):
        cands = eval_candidates.get(src, [])
        got: List[VPTClip] = []
        cursor = 0
        while len(got) < eval_per_source and cursor < len(cands):
            need = eval_per_source - len(got)
            batch = cands[cursor : cursor + (12 if src == "6xx" else max(need * 2, 4))]
            cursor += len(batch)
            res_map: dict[str, Optional[VPTClip]] = {}
            with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as ex:
                futs = {
                    ex.submit(
                        _download_single_clip, sp.basedir, sp.relpath, clips_dir, min_valid_frames, sp.source
                    ): sp.clip_id
                    for sp in batch
                }
                for fut in as_completed(futs):
                    cid = futs[fut]
                    try:
                        res_map[cid] = fut.result()
                    except Exception:
                        res_map[cid] = None
            for sp in batch:
                clip = res_map.get(sp.clip_id)
                if clip is not None:
                    got.append(clip)
                    if len(got) >= eval_per_source:
                        break
        if len(got) < eval_per_source:
            raise RuntimeError(f"Only fetched {len(got)}/{eval_per_source} blind eval clips for source {src}")
        locked.extend(got)
    return locked


class VPTPrefetchStreamer:
    """Background multi-threaded VPT downloader that feeds interleaved 50/30/20 clips on-the-fly with bounded disk."""

    def __init__(
        self,
        specs: Sequence[VPTClipSpec],
        *,
        target_clips: int,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        workers: int = 8,
        prefetch_clips: int = 6,
        min_valid_frames: int = 300,
        protected_clip_ids: Optional[set[str]] = None,
        evict_after_consume: bool = True,
        pattern: Sequence[str] = DEFAULT_SOURCE_PATTERN,
    ) -> None:
        self.specs = list(specs)
        self.target_clips = int(target_clips)
        self.clips_dir = Path(cache_dir).expanduser() / "clips"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, int(workers))
        self.min_valid_frames = int(min_valid_frames)
        self.protected_clip_ids = set(protected_clip_ids or ())
        self.evict_after_consume = bool(evict_after_consume)
        self.pattern = tuple(pattern) or DEFAULT_SOURCE_PATTERN
        self._q: queue.Queue[Optional[VPTClip]] = queue.Queue(maxsize=max(2, int(prefetch_clips)))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.skipped_count = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="vpt-prefetch", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _run(self) -> None:
        # Bucket specs by source so high-404 sources (e.g. 6xx) refill cleanly to maintain 50/30/20 ratio
        pools: dict[str, List[VPTClipSpec]] = {}
        for sp in self.specs:
            pools.setdefault(sp.source, []).append(sp)
        cursors = {s: 0 for s in pools}
        ready_by_src: dict[str, List[VPTClip]] = {s: [] for s in pools}
        produced = 0
        pat_idx = 0
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                while not self._stop.is_set() and produced < self.target_clips:
                    # Refill whichever sources in the next 6 pattern slots have empty ready buffers
                    batch: List[VPTClipSpec] = []
                    wanted_srcs: List[str] = []
                    for look in range(min(8, self.target_clips - produced)):
                        s = self.pattern[(pat_idx + look) % len(self.pattern)]
                        if s in pools and s not in wanted_srcs and len(ready_by_src[s]) < 2:
                            wanted_srcs.append(s)
                    if not wanted_srcs:
                        wanted_srcs = [s for s in pools if len(ready_by_src[s]) == 0 and cursors[s] < len(pools[s])]
                    for s in wanted_srcs:
                        # Pull extra candidates for 6xx since ~75% of 6xx links are 404s
                        grab = 8 if s == "6xx" else 3
                        while grab > 0 and cursors[s] < len(pools[s]) and len(batch) < max(self.workers * 2, 10):
                            batch.append(pools[s][cursors[s]])
                            cursors[s] += 1
                            grab -= 1
                    if batch:
                        futs = {
                            ex.submit(
                                _download_single_clip,
                                sp.basedir,
                                sp.relpath,
                                self.clips_dir,
                                self.min_valid_frames,
                                sp.source,
                            ): sp
                            for sp in batch
                        }
                        res: dict[str, Optional[VPTClip]] = {}
                        for fut in as_completed(futs):
                            sp = futs[fut]
                            try:
                                res[sp.clip_id] = fut.result()
                            except Exception:
                                res[sp.clip_id] = None
                        for sp in batch:
                            clip = res.get(sp.clip_id)
                            if clip is None:
                                self.skipped_count += 1
                            else:
                                ready_by_src[sp.source].append(clip)

                    # Emit ready clips strictly following the interleaved pattern
                    emitted_any = False
                    while not self._stop.is_set() and produced < self.target_clips:
                        target_src = self.pattern[pat_idx % len(self.pattern)]
                        if target_src in ready_by_src and ready_by_src[target_src]:
                            clip = ready_by_src[target_src].pop(0)
                            pat_idx += 1
                        elif target_src not in pools or cursors[target_src] >= len(pools[target_src]):
                            # Source completely exhausted; advance pattern to next available source
                            pat_idx += 1
                            if all(cursors[s] >= len(pools[s]) and not ready_by_src[s] for s in pools):
                                break
                            continue
                        else:
                            break
                        while not self._stop.is_set():
                            try:
                                self._q.put(clip, timeout=0.25)
                                produced += 1
                                emitted_any = True
                                break
                            except queue.Full:
                                continue
                    if not emitted_any and not batch:
                        break
        finally:
            while True:
                try:
                    self._q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def next_clip(self) -> Optional[VPTClip]:
        return self._q.get()

    def release_clip(self, clip: VPTClip) -> None:
        """Free disk space after consuming a non-protected newly-downloaded training clip."""
        if not self.evict_after_consume:
            return
        if clip.clip_id in self.protected_clip_ids:
            return
        clip.mp4_path.unlink(missing_ok=True)
        clip.jsonl_path.unlink(missing_ok=True)


def iter_mp4_frames_rgb24(
    mp4_path: Path,
    width: int = VPT_WIDTH,
    height: int = VPT_HEIGHT,
    max_frames: int = 0,
    prefetch: int = 64,
) -> Iterator[torch.Tensor]:
    """Stream RGB24 frames [3, H, W] uint8 from MP4 via ffmpeg pipe + background prefetch thread."""
    frame_bytes = width * height * 3
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 8)
    assert proc.stdout is not None

    q: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=max(4, prefetch))
    stop_ev = threading.Event()

    def _reader() -> None:
        count = 0
        try:
            while not stop_ev.is_set():
                if max_frames > 0 and count >= max_frames:
                    break
                buf = proc.stdout.read(frame_bytes)  # type: ignore[union-attr]
                if len(buf) < frame_bytes:
                    break
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy()
                while not stop_ev.is_set():
                    try:
                        q.put(arr, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                count += 1
        finally:
            while True:
                try:
                    q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if stop_ev.is_set():
                        break

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        while True:
            arr = q.get()
            if arr is None:
                break
            yield torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    finally:
        stop_ev.set()
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        t.join(timeout=2)


def iter_vpt_clip(
    clip: VPTClip,
    max_frames: int = 0,
    prefetch: int = 64,
) -> Iterator[Tuple[torch.Tensor, VPTFrameAction]]:
    """Yield synchronized (frame_chw_uint8, VPTFrameAction) pairs for one VPT clip."""
    actions = load_vpt_actions(clip.jsonl_path)
    limit = len(actions) if max_frames <= 0 else min(len(actions), max_frames)
    for idx, frame in enumerate(iter_mp4_frames_rgb24(clip.mp4_path, max_frames=limit, prefetch=prefetch)):
        if idx >= limit:
            break
        yield frame, actions[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect OpenAI VPT 10.0 clips")
    parser.add_argument("--num-clips", type=int, default=25)
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stride", type=int, default=17)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    clips = ensure_vpt_clips(
        num_clips=args.num_clips,
        cache_dir=Path(args.cache_dir),
        workers=args.workers,
        stride=args.stride,
    )
    print(f"Ready {len(clips)} valid VPT clips in {Path(args.cache_dir).expanduser()}")
    for i, c in enumerate(clips):
        acts = load_vpt_actions(c.jsonl_path)
        valid = sum(1 for a in acts if a.valid)
        att = sum(1 for a in acts if a.valid and a.action_8[6] > 0.5)
        hold_att = sum(1 for a in acts if a.valid and a.hold_attack > 0.5)
        print(
            f"  [{i:02d}] {c.clip_id} frames={len(acts)} valid={valid} "
            f"attack={att} hold_attack={hold_att} mp4_mb={c.mp4_path.stat().st_size/1e6:.1f}"
        )


if __name__ == "__main__":
    main()
