"""32-word grounded infant proto-language lexicon (strictly synchronized with Java ProtoLang)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple
import torch

# Fixed 32-word grounded lexicon (index 0..31 matches LBS1 audio_fft[32] & LBM2 speak_word_id)
PROTOLANG_TABLE: Tuple[Tuple[int, str, str], ...] = (
    (0, "你", "you"),
    (1, "我", "me"),
    (2, "来", "come"),
    (3, "走", "go"),
    (4, "吃", "eat"),
    (5, "苹果", "apple"),
    (6, "水", "water"),
    (7, "上", "up"),
    (8, "树", "tree"),
    (9, "木", "wood"),
    (10, "土", "dirt"),
    (11, "挖", "dig"),
    (12, "放", "place"),
    (13, "亮", "light"),
    (14, "黑", "dark"),
    (15, "火把", "torch"),
    (16, "痛", "hurt"),
    (17, "饿", "hungry"),
    (18, "好", "good"),
    (19, "不", "no"),
    (20, "看", "look"),
    (21, "停", "stop"),
    (22, "跳", "jump"),
    (23, "家", "home"),
    (24, "怕", "scared"),
    (25, "冷", "cold"),
    (26, "热", "hot"),
    (27, "大", "big"),
    (28, "小", "small"),
    (29, "要", "want"),
    (30, "给", "give"),
    (31, "嗨", "hi"),
)

VOCAB_SIZE: int = len(PROTOLANG_TABLE)
ID_TO_ZH: Tuple[str, ...] = tuple(zh for _, zh, _ in PROTOLANG_TABLE)
ID_TO_EN: Tuple[str, ...] = tuple(en for _, _, en in PROTOLANG_TABLE)
EN_TO_ID: Dict[str, int] = {en.lower(): idx for idx, _, en in PROTOLANG_TABLE}
ZH_TO_ID: Dict[str, int] = {zh: idx for idx, zh, _ in PROTOLANG_TABLE}

_EN_WORD_RE = re.compile(r"[a-z]+")


def word_id_to_text(word_id: int, *, lang: str = "zh") -> Optional[str]:
    """Map word id [0..31] to its spoken word; returns None for silence (<0 or out of range)."""
    if word_id < 0 or word_id >= VOCAB_SIZE:
        return None
    return ID_TO_EN[word_id] if lang == "en" else ID_TO_ZH[word_id]


def match_protolang_ids(text: str) -> List[int]:
    """Match bilingual Chinese/English proto-language word IDs from chat text (case-insensitive)."""
    if not text:
        return []
    matched: List[int] = []
    seen = set()
    # 1) Chinese substring match (ordered by table ID)
    for idx, zh, _ in PROTOLANG_TABLE:
        if zh in text and idx not in seen:
            matched.append(idx)
            seen.add(idx)
    # 2) English whole-token match (case-insensitive, avoids e.g. "no" in "know")
    for tok in _EN_WORD_RE.findall(text.lower()):
        idx = EN_TO_ID.get(tok)
        if idx is not None and idx not in seen:
            matched.append(idx)
            seen.add(idx)
    matched.sort()
    return matched


def encode_chat_to_audio32(
    text: str,
    *,
    base: Optional[torch.Tensor] = None,
    decay: float = 1.0,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode matched proto-language words into a 32-dim auditory echo vector in [0, 1]."""
    if base is not None:
        vec = base.clone().to(device=device or base.device, dtype=dtype).reshape(VOCAB_SIZE)
        if decay != 1.0:
            vec.mul_(decay)
    else:
        vec = torch.zeros(VOCAB_SIZE, device=device, dtype=dtype)
    for idx in match_protolang_ids(text):
        vec[idx] = 1.0
    return vec


def decode_active_audio_words(audio_32: Optional[Sequence[float] | torch.Tensor], threshold: float = 0.35) -> List[str]:
    """Return human-readable active heard words from a 32-dim auditory echo vector."""
    if audio_32 is None:
        return []
    if isinstance(audio_32, torch.Tensor):
        vals = audio_32.detach().to("cpu", dtype=torch.float32).reshape(-1).tolist()
    else:
        vals = [float(v) for v in audio_32]
    out: List[str] = []
    for i in range(min(len(vals), VOCAB_SIZE)):
        if vals[i] > threshold:
            out.append(ID_TO_ZH[i])
    return out
