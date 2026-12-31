"""Biological V1 Retina with dynamic hot-upgradable resolution (720p default).

Core architectural invariant:
Regardless of incoming Minecraft render resolution (360p, 720p, 1080p),
`RetinaV1` projects onto a FIXED retinotopic optic-nerve fiber vector of size
`d_vis = 768` via `AdaptiveAvgPool2d`. Upgrading resolution later acts like
putting sharper glasses on the same optic nerve — zero weight shape mismatch
and zero memory loss.

Channel layout inside the fixed 768-dim optic nerve (v1_prewired mode):
  [  0 : 256] Fovea 4 Gabor orientations (0, 45, 90, 135 deg) pooled to 8x8
  [256 : 448] Fovea 3 color-opponency channels (L, R-G, B-Y) pooled to 8x8
  [448 : 544] Periphery 2 Gabor orientations (0, 90 deg) pooled to 6x8
  [544 : 688] Periphery 3 color-opponency channels (L, R-G, B-Y) pooled to 6x8
  [688 : 768] Motion ON/OFF delta channels (ReLU(+d), ReLU(-d)) pooled to 5x8
  Total = 256 + 192 + 96 + 144 + 80 = 768 exact fibers.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import torch.nn.functional as F

from brain.config import BrainConfig
from contracts.io_contract import SensoryPacket


def _make_gabor_kernels(
    orientations_deg: Tuple[float, ...],
    ksize: int = 7,
    sigma: float = 1.6,
    lambd: float = 4.0,
    gamma: float = 0.6,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct zero-mean L2-normalized 2D Gabor filter bank [O, 1, k, k]."""
    half = ksize // 2
    y, x = torch.meshgrid(
        torch.arange(-half, half + 1, dtype=torch.float32),
        torch.arange(-half, half + 1, dtype=torch.float32),
        indexing="ij",
    )
    kernels = []
    for deg in orientations_deg:
        theta = math.radians(deg)
        x_theta = x * math.cos(theta) + y * math.sin(theta)
        y_theta = -x * math.sin(theta) + y * math.cos(theta)
        envelope = torch.exp(-(x_theta**2 + (gamma**2) * (y_theta**2)) / (2.0 * sigma**2))
        carrier = torch.cos(2.0 * math.pi * x_theta / lambd)
        k = envelope * carrier
        k = k - k.mean()
        k = k / (k.norm() + 1e-6)
        kernels.append(k)
    return torch.stack(kernels, dim=0).unsqueeze(1).to(device=device, dtype=dtype)


def _rgb_to_opponency(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB [B, 3, H, W] in [0, 1] to biological opponent channels [L, R-G, B-Y]."""
    r = rgb[:, 0:1]
    g = rgb[:, 1:2]
    b = rgb[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    by = b - 0.5 * (r + g)
    return torch.cat([lum * 2.0 - 1.0, rg, by], dim=1)


def _opponency_to_rgb(opp: torch.Tensor) -> torch.Tensor:
    """Analytical inverse from [L, R-G, B-Y] [3, H, W] back to RGB [3, H, W] in [0, 1]."""
    lum = (opp[0] + 1.0) * 0.5
    rg = opp[1]
    by = opp[2]
    # Solve approximate inverse of biological opponent channels
    y_avg = lum - 0.114 * by
    b = y_avg + by
    r = y_avg + 0.5 * rg
    g = y_avg - 0.5 * rg
    return torch.stack([r, g, b], dim=0).clamp(0.0, 1.0)


class RetinaV1:
    """Pure-math, frozen biological V1 retina with zero external pretrained weights."""

    def __init__(self, cfg: BrainConfig) -> None:
        self.cfg = cfg
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype
        if cfg.d_vis != 768:
            raise ValueError(f"RetinaV1 fixed retinotopic layout requires d_vis=768, got {cfg.d_vis}")

        self.gabor_fovea = _make_gabor_kernels(
            (0.0, 45.0, 90.0, 135.0),
            ksize=7,
            sigma=1.6,
            lambd=4.0,
            device=self.device,
            dtype=self.dtype,
        )
        self.gabor_periph = _make_gabor_kernels(
            (0.0, 90.0),
            ksize=5,
            sigma=1.2,
            lambd=3.2,
            device=self.device,
            dtype=self.dtype,
        )
        self._prev_periph_lum: Optional[torch.Tensor] = None
        self.last_vis_richness: torch.Tensor = torch.zeros((), device=self.device, dtype=self.dtype)
        self._inv_255: torch.Tensor = torch.tensor(1.0 / 255.0, device=self.device, dtype=self.dtype)
        self._inv_127: torch.Tensor = torch.tensor(1.0 / 127.0, device=self.device, dtype=self.dtype)
        self._one: torch.Tensor = torch.tensor(1.0, device=self.device, dtype=self.dtype)

    def reset_temporal_state(self) -> None:
        self._prev_periph_lum = None

    def _normalize_image(self, img: torch.Tensor) -> torch.Tensor:
        is_u8 = img.dtype == torch.uint8
        t = img.to(device=self.device, dtype=self.dtype)
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if is_u8:
            t = t * self._inv_255
        else:
            scale = torch.where(t.max() > 1.5, self._inv_255, self._one)
            t = t * scale
        return t.clamp(0.0, 1.0)

    def _extract_streams(
        self, packet: SensoryPacket
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accept either a full dynamic-resolution frame or pre-split fovea/periph/delta."""
        if packet.vision_fovea is not None and packet.vision_periph is not None:
            fovea = self._normalize_image(packet.vision_fovea)
            periph = self._normalize_image(packet.vision_periph)
            if packet.vision_delta is not None:
                is_i8 = packet.vision_delta.dtype == torch.int8
                delta = packet.vision_delta.to(device=self.device, dtype=self.dtype)
                if delta.ndim == 3:
                    delta = delta.unsqueeze(0)
                if is_i8:
                    delta = delta * self._inv_127
                else:
                    scale_d = torch.where(delta.abs().max() > 1.5, self._inv_127, self._one)
                    delta = delta * scale_d
            else:
                lum_p = 0.299 * periph[:, 0:1] + 0.587 * periph[:, 1:2] + 0.114 * periph[:, 2:3]
                if self._prev_periph_lum is not None and self._prev_periph_lum.shape == lum_p.shape:
                    delta = (lum_p - self._prev_periph_lum).clamp(-1.0, 1.0)
                else:
                    delta = torch.zeros_like(lum_p)
                self._prev_periph_lum = lum_p.detach().clone()
            return fovea, periph, delta

        if packet.frame_rgb is None:
            raise ValueError("SensoryPacket requires either `frame_rgb` or (`vision_fovea`, `vision_periph`).")

        full = self._normalize_image(packet.frame_rgb)
        _, _, h, w = full.shape

        # Scale fovea crop proportionally to frame height (~26.7% of height -> 192 on 720p, 96 on 360p, 288 on 1080p)
        crop = max(16, min(h, w, int(round(h * (self.cfg.default_fovea_size / 720.0)))))
        y0 = (h - crop) // 2
        x0 = (w - crop) // 2
        fovea = full[:, :, y0 : y0 + crop, x0 : x0 + crop]

        pw, ph = self.cfg.default_periph_size
        periph = F.interpolate(full, size=(ph, pw), mode="bilinear", align_corners=False)

        lum_p = 0.299 * periph[:, 0:1] + 0.587 * periph[:, 1:2] + 0.114 * periph[:, 2:3]
        if self._prev_periph_lum is not None and self._prev_periph_lum.shape == lum_p.shape:
            delta = (lum_p - self._prev_periph_lum).clamp(-1.0, 1.0)
        else:
            delta = torch.zeros_like(lum_p)
        self._prev_periph_lum = lum_p.detach().clone()
        return fovea, periph, delta

    @torch.no_grad()
    def encode(self, packet: SensoryPacket) -> torch.Tensor:
        """Encode any-resolution visual stream into fixed 768-dim optic nerve vector."""
        fovea, periph, delta = self._extract_streams(packet)
        # Pure biological retinal spatial contrast across visual field (blank sky/wall ~0.0, rich terrain ~0.12-0.25)
        self.last_vis_richness.copy_(
            0.5 * fovea.std(dim=(2, 3), unbiased=False).mean()
            + 0.5 * periph.std(dim=(2, 3), unbiased=False).mean()
        )

        if self.cfg.retina_mode == "raw":
            # Raw baseline: direct adaptive spatial pooling of RGB + delta -> 768 dims
            fov_pool = F.adaptive_avg_pool2d(fovea * 2.0 - 1.0, (12, 12)).reshape(-1)  # 432
            per_pool = F.adaptive_avg_pool2d(periph * 2.0 - 1.0, (8, 10)).reshape(-1)  # 240
            del_pool = F.adaptive_avg_pool2d(delta, (8, 12)).reshape(-1)               # 96
            return torch.cat([fov_pool, per_pool, del_pool], dim=0)

        # Biological V1 prewired mode: Gabor edges + opponent color + ON/OFF motion
        fov_opp = _rgb_to_opponency(fovea)  # [1, 3, Hf, Wf]
        fov_lum = fov_opp[:, 0:1]
        fov_edges = F.conv2d(fov_lum, self.gabor_fovea, padding=3).abs()
        fov_edges_pool = F.adaptive_avg_pool2d(fov_edges, (8, 8)).reshape(-1)          # 256
        fov_color_pool = F.adaptive_avg_pool2d(fov_opp, (8, 8)).reshape(-1)            # 192

        per_opp = _rgb_to_opponency(periph)
        per_lum = per_opp[:, 0:1]
        per_edges = F.conv2d(per_lum, self.gabor_periph, padding=2).abs()
        per_edges_pool = F.adaptive_avg_pool2d(per_edges, (6, 8)).reshape(-1)          # 96
        per_color_pool = F.adaptive_avg_pool2d(per_opp, (6, 8)).reshape(-1)            # 144

        motion_on = F.relu(delta)
        motion_off = F.relu(-delta)
        motion = torch.cat([motion_on, motion_off], dim=1)
        motion_pool = F.adaptive_avg_pool2d(motion, (5, 8)).reshape(-1)                # 80

        return torch.cat(
            [fov_edges_pool, fov_color_pool, per_edges_pool, per_color_pool, motion_pool],
            dim=0,
        )

    @torch.no_grad()
    def decode_dream_rgb(self, vis_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Analytically reconstruct fovea & periphery RGB dream previews from 768-dim vector."""
        v = vis_vec.detach().to("cpu", dtype=torch.float32)
        if self.cfg.retina_mode == "raw":
            fov_rgb = ((v[:432].view(3, 12, 12) + 1.0) * 0.5).clamp(0.0, 1.0)
            per_rgb = ((v[432:672].view(3, 8, 10) + 1.0) * 0.5).clamp(0.0, 1.0)
            return fov_rgb, per_rgb

        fov_opp = v[256:448].view(3, 8, 8)
        per_opp = v[544:688].view(3, 6, 8)
        return _opponency_to_rgb(fov_opp), _opponency_to_rgb(per_opp)
