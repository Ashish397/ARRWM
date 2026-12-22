"""Shift + zoom alignment of CARN training pairs (Dec-08).

The 3-real-chunk-entry chunk x1 and the 1-real-chunk-entry chunk x2 of the same ride share noise but differ by small
camera offsets and zoom (driving forward), plus genuine content differences once the rollouts separate. A per-pixel loss on
such pairs is minimised by blurring. ``estimate_align`` finds, per pair, the zoom + shift that best maps x1 onto x2 (grid
search over scales x integer latent shifts, no grad); ``warp`` applies a found transform to any [N,F,C,H,W] tensor with
grad (bilinear); ``inverse`` gives the transform mapping x2's frame to x1's. The aligned relative residual
||warp(x1) - x2|| / ||x2|| over the valid area is the content-difference measure: pairs above a threshold are not trained.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

DEFAULT_SCALES = (0.94, 0.97, 1.0, 1.03, 1.06)


def _theta(scale: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor) -> torch.Tensor:
    """[N] scale, translation (normalised coords) -> affine [N,2,3] for affine_grid (output->input sampling)."""
    z = torch.zeros_like(scale)
    return torch.stack([torch.stack([scale, z, tx], -1), torch.stack([z, scale, ty], -1)], -2)


def _warp_impl(x: torch.Tensor, scale: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor):
    """Warp x [N,F,C,H,W] (sampling x at scale*u + t, u = output coords in [-1,1]). Returns (warped, valid [N,1,1,H,W])."""
    N, Fr, C, H, W = x.shape
    th = _theta(scale.to(torch.float32), tx.to(torch.float32), ty.to(torch.float32))
    grid = F.affine_grid(th, (N, Fr * C, H, W), align_corners=False).to(x.dtype)
    y = F.grid_sample(x.reshape(N, Fr * C, H, W), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # valid mask in float32: in bf16 the interpolated 1.0 rounds below 0.999 and the mask came out empty (A3.2 bug, Dec-08)
    ones = torch.ones((N, 1, H, W), device=x.device, dtype=torch.float32)
    v = F.grid_sample(ones, grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False) > 0.999
    return y.reshape(N, Fr, C, H, W), v.reshape(N, 1, 1, H, W)


def inverse(scale, tx, ty):
    """Inverse of the sampling map u -> s*u + t."""
    return 1.0 / scale, -tx / scale, -ty / scale


@torch.no_grad()
def _estimate_align_impl(x1: torch.Tensor, x2: torch.Tensor, scales=DEFAULT_SCALES, max_shift: int = 3,
                   min_valid: float = 0.6) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per row of x1, x2 [N,F,C,H,W]: best (scale, tx, ty) so that warp(x1) ~= x2, and the aligned relative residual
    ||warp(x1) - x2|| / ||x2|| over the valid area. Candidates covering < min_valid of the frame are skipped."""
    N, Fr, C, H, W = x1.shape
    dev = x1.device
    xa = x1.float(); xb = x2.float()
    S = torch.tensor(scales, device=dev, dtype=torch.float32)
    sh = torch.arange(-max_shift, max_shift + 1, device=dev, dtype=torch.float32)
    ss, sy, sx = torch.meshgrid(S, sh, sh, indexing="ij")
    ss = ss.reshape(-1); txs = sx.reshape(-1) * 2.0 / W; tys = sy.reshape(-1) * 2.0 / H
    K = int(ss.numel())
    best_s = torch.ones(N, device=dev); best_tx = torch.zeros(N, device=dev); best_ty = torch.zeros(N, device=dev)
    best_r = torch.full((N,), float("inf"), device=dev)
    for i in range(N):
        a = xa[i:i + 1].expand(K, -1, -1, -1, -1)
        w, v = warp(a, ss, txs, tys)
        vf = v.float()
        frac = vf.mean(dim=(1, 2, 3, 4))
        d = ((w - xb[i:i + 1]) ** 2 * vf).sum(dim=(1, 2, 3, 4))
        n = ((xb[i:i + 1] ** 2) * vf).sum(dim=(1, 2, 3, 4)).clamp_min(1e-8)
        r = torch.sqrt(d / n)
        r = torch.where(frac >= min_valid, r, torch.full_like(r, float("inf")))
        k = int(torch.argmin(r))
        best_s[i], best_tx[i], best_ty[i], best_r[i] = ss[k], txs[k], tys[k], r[k]
    return best_s, best_tx, best_ty, best_r


def aligned_mse(pred: torch.Tensor, target: torch.Tensor, scale, tx, ty, row_weight: torch.Tensor) -> torch.Tensor:
    """MSE between warp(pred) and target over the valid area, rows weighted by row_weight [N] (0 = not trained).
    The PREDICTION is warped into the target's frame; the target is never resampled."""
    w, v = warp(pred, scale, tx, ty)
    vf = v.to(w.dtype)
    per = ((w.float() - target.float()) ** 2 * vf).sum(dim=(1, 2, 3, 4)) / (vf.sum(dim=(1, 2, 3, 4)) * w[0].numel() / vf[0].numel()).clamp_min(1.0)
    rw = row_weight.to(per.dtype)
    return (per * rw).sum() / rw.sum().clamp_min(1.0)


# ---- A3.1 coarse grain (Dec-08) -------------------------------------------------------------------------------------
COARSE_GRID = (4, 7)   # ~15x15 latent px blocks on a 60x104 latent (~120 px)


def coarse_pool(x: torch.Tensor, grid=COARSE_GRID) -> torch.Tensor:
    """[N,F,C,H,W] -> block means [N,F,C,gh,gw]."""
    N, Fr, C, H, W = x.shape
    return F.adaptive_avg_pool2d(x.reshape(N * Fr, C, H, W), grid).reshape(N, Fr, C, *grid)


def lowpass(d: torch.Tensor, grid=COARSE_GRID) -> torch.Tensor:
    """Smooth coarse-grain version of a delta [N,F,C,H,W]: block means, bilinearly upsampled back (no texture content)."""
    N, Fr, C, H, W = d.shape
    p = F.adaptive_avg_pool2d(d.reshape(N * Fr, C, H, W), grid)
    return F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False).reshape(N, Fr, C, H, W)


def warp(*args, **kwargs):
    """2026-12-10: always fp32 (autocast off) -- a bf16 affine grid quantises the warp by ~0.1-0.2 latent px."""
    import torch as _t
    with _t.autocast(device_type="cuda", enabled=False):
        args = tuple(a.float() if _t.is_tensor(a) and a.is_floating_point() else a for a in args)
        return _warp_impl(*args, **kwargs)


def estimate_align(*args, **kwargs):
    """2026-12-10: always fp32 (autocast off) so the alignment search and its residual are not bf16-quantised."""
    import torch as _t
    with _t.autocast(device_type="cuda", enabled=False):
        args = tuple(a.float() if _t.is_tensor(a) and a.is_floating_point() else a for a in args)
        return _estimate_align_impl(*args, **kwargs)
