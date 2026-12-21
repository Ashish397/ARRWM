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


# ---- Option A (Dec-12, user): per-tile local shifts on top of the global zoom + shift ---------------------------------
# The global transform is one zoom + one integer latent shift for the whole chunk. What it leaves is (i) sub-pixel offsets,
# (ii) motion inside the chunk (one transform for all frames), (iii) parallax / turning that zoom + shift cannot express.
# A per-pixel loss on that leftover misalignment is minimised by blurring. Here, after the global warp, every frame is
# split into LOCAL_GRID tiles and each tile gets its own extra shift (search +-LOCAL_MAX_SHIFT latent px in LOCAL_STEP
# steps, no grad); the tile shifts are bilinearly interpolated into a smooth per-frame displacement field, and the loss
# warps the prediction with (global transform + field). Pairs are never rejected by this; content differences stay in the
# loss. The full map sampled for output coords u is  g(u) = s * (u + d_f(u)) + t  (d in normalised coords).
LOCAL_GRID = COARSE_GRID       # 4 x 7 tiles, ~15 x 15 latent px each
LOCAL_MAX_SHIFT = 2.0          # latent px (= 16 image px)
LOCAL_STEP = 0.5               # latent px (= 4 image px)
LOCAL_MIN_VALID = 0.5          # a tile needs >= half of its area valid under every candidate, else its shift stays 0
# Tile shifts are chosen by normalised cross-correlation (NCC), not squared error: a fractional (interpolated) shift
# smooths the tile, and a smoother tile has lower squared error against ANY content, so an MSE search rewards shifting
# even where nothing matches (synthetic: ~20 % "gain" on unrelated content). NCC is invariant to that energy loss.
LOCAL_MIN_NCC_GAIN = 0.05      # keep a tile's shift only if it raises the tile's NCC by >= this over the zero shift
LOCAL_MIN_NCC = 0.5            # ... and the shifted tile actually matches (NCC >= this); else the shift stays 0.
                               # Real-latent calibration (scratchpad optA/calib_real.py): unrelated scenes move 0-1 % of tiles,
                               # frame-to-frame camera motion 36-44 %, two rollouts of the same positions 59 %.
# NCC is computed PER CHANNEL (each channel demeaned within the tile, covariances/variances summed over channels):
# real latents' per-channel tile means differ far more than their spatial variation and do not change with a shift, so a
# channel-pooled NCC is dominated by them and barely sees misalignment (review Dec-12). Tiles whose summed variance is
# below LOCAL_VAR_FLOOR x their energy (flat tiles; one-pass variance would cancel) are never moved.
LOCAL_VAR_FLOOR = 1e-3
LOCAL_INV_ITERS = 5            # fixed-point iterations for the inverse field (2 left up to 0.55 px on a checkerboard)


def _base_grid(H: int, W: int, device) -> torch.Tensor:
    """Identity sampling grid [H, W, 2] (x, y) in normalised coords, align_corners=False."""
    th = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=device, dtype=torch.float32)
    return F.affine_grid(th, (1, 1, H, W), align_corners=False)[0]


def _sample_frames(x: torch.Tensor, grid: torch.Tensor):
    """x [N,F,C,H,W], grid [N,F,H,W,2] -> (sampled [N,F,C,H,W], valid [N,F,1,H,W] bool)."""
    N, Fr, C, H, W = x.shape
    g = grid.reshape(N * Fr, H, W, 2)
    y = F.grid_sample(x.reshape(N * Fr, C, H, W), g.to(x.dtype), mode="bilinear", padding_mode="zeros",
                      align_corners=False)
    ones = torch.ones((N * Fr, 1, H, W), device=x.device, dtype=torch.float32)
    v = F.grid_sample(ones, g.float(), mode="bilinear", padding_mode="zeros", align_corners=False) > 0.999
    return y.reshape(N, Fr, C, H, W), v.reshape(N, Fr, 1, H, W)


def _field_to_grid(scale, tx, ty, delta, H: int, W: int, inverse: bool = False) -> torch.Tensor:
    """delta [N,F,2,H,W] (normalised x, y displacement) -> sampling grid [N,F,H,W,2].
    forward:  g(u) = s * (u + d(u)) + t                  (maps x1's frame onto x2's: warp(x1) ~= x2)
    inverse:  h(v) = p - d(q_n),  q_0 = p,  q_{k+1} = p - d(q_k),  p = (v - t) / s   (fixed-point inverse,
              LOCAL_INV_ITERS iterations; d is small and smooth)."""
    N, Fr = int(delta.shape[0]), int(delta.shape[1])
    u = _base_grid(H, W, delta.device).view(1, 1, H, W, 2)
    s = scale.float().view(N, 1, 1, 1, 1)
    t = torch.stack([tx.float(), ty.float()], -1).view(N, 1, 1, 1, 2)
    d = delta.float().permute(0, 1, 3, 4, 2)                                   # [N,F,H,W,2]
    if not inverse:
        return s * (u + d) + t
    p = ((u - t) / s).expand(N, Fr, H, W, 2)
    dfield = delta.float().reshape(N * Fr, 2, H, W)

    def _d_at(q):
        return F.grid_sample(dfield, q.reshape(N * Fr, H, W, 2), mode="bilinear", padding_mode="border",
                             align_corners=False).reshape(N, Fr, 2, H, W).permute(0, 1, 3, 4, 2)

    q = p
    for _ in range(LOCAL_INV_ITERS):
        q = p - _d_at(q)
    return q


@torch.no_grad()
def _estimate_local_impl(x1: torch.Tensor, x2: torch.Tensor, scale, tx, ty, grid=LOCAL_GRID,
                         max_shift: float = LOCAL_MAX_SHIFT, step: float = LOCAL_STEP,
                         min_valid: float = LOCAL_MIN_VALID, min_ncc_gain: float = LOCAL_MIN_NCC_GAIN,
                         min_ncc: float = LOCAL_MIN_NCC):
    """Per pair and frame: best extra shift per tile after the global (scale, tx, ty). Returns
    (delta [N,F,2,H,W] normalised, stats dict of [N] tensors: shift_px (mean |tile shift| incl. unmoved tiles, latent px),
    moved_frac (share of tiles whose shift was kept), r_global, r_local (relative residual with the global /
    global+local warp), misaligned_share = (r_global^2 - r_local^2) / r_global^2 (0 when r_global = 0))."""
    N, Fr, C, H, W = x1.shape
    dev = x1.device
    xa = x1.float(); xb = x2.float()
    gh, gw = grid
    n = int(round(max_shift / step))
    offs = torch.arange(-n, n + 1, device=dev, dtype=torch.float32) * step
    cy, cx = torch.meshgrid(offs, offs, indexing="ij")
    cand = torch.stack([cx.reshape(-1), cy.reshape(-1)], -1)                   # [K, 2] latent px (x, y)
    order = torch.argsort(cand.abs().sum(-1), stable=True)                     # zero shift first -> wins exact ties
    cand = cand[order]
    K = int(cand.shape[0])
    cand_n = cand * torch.tensor([2.0 / W, 2.0 / H], device=dev)               # normalised
    tile_shift = torch.zeros(N, Fr, 2, gh, gw, device=dev)
    moved = torch.zeros(N, device=dev)
    for i in range(N):
        # candidate fields are constant over the frame: d = cand_n[k]
        dk = cand_n.view(K, 1, 2, 1, 1).expand(K, Fr, 2, H, W)
        g = _field_to_grid(scale[i:i + 1].expand(K), tx[i:i + 1].expand(K), ty[i:i + 1].expand(K), dk, H, W)
        y, v = _sample_frames(xa[i:i + 1].expand(K, -1, -1, -1, -1), g)        # [K,F,C,H,W], [K,F,1,H,W]
        vf = v.float()
        b = xb[i:i + 1].expand(K, -1, -1, -1, -1)

        def _pool(t):                                                          # [K,F,C,H,W] -> per-tile, per-channel mean
            return F.adaptive_avg_pool2d(t.reshape(K * Fr * C, 1, H, W), grid).reshape(K, Fr, C, gh, gw)

        v_t = F.adaptive_avg_pool2d(vf.reshape(K * Fr, 1, H, W), grid).reshape(K, Fr, gh, gw)
        cn_ = v_t.unsqueeze(2).clamp_min(1e-6)                                 # valid fraction of the tile
        ma, mb = _pool(y * vf) / cn_, _pool(b * vf) / cn_                      # per-channel tile means over valid px
        ea, eb = _pool(y * y * vf) / cn_, _pool(b * b * vf) / cn_
        cov = (_pool(y * b * vf) / cn_ - ma * mb).sum(dim=2)                   # [K,F,gh,gw], summed over channels
        va = (ea - ma ** 2).sum(dim=2)
        vb = (eb - mb ** 2).sum(dim=2)
        flat = (va < LOCAL_VAR_FLOOR * ea.sum(dim=2)) | (vb < LOCAL_VAR_FLOOR * eb.sum(dim=2))
        ncc = cov / torch.sqrt(va.clamp_min(1e-12) * vb.clamp_min(1e-12))
        ok = (v_t >= min_valid).all(dim=0) & ~flat.any(dim=0)                  # [F,gh,gw]
        n_best, k = torch.max(ncc, dim=0)                                      # [F,gh,gw]
        keep = ok & (k > 0) & (n_best - ncc[0] >= min_ncc_gain) & (n_best >= min_ncc)   # candidate 0 = zero shift
        best = cand_n[k]                                                       # [F,gh,gw,2]
        best = torch.where(keep.unsqueeze(-1), best, torch.zeros_like(best))
        moved[i] = keep.float().mean()
        tile_shift[i] = best.permute(0, 3, 1, 2)
    delta = F.interpolate(tile_shift.reshape(N * Fr, 2, gh, gw), size=(H, W), mode="bilinear",
                          align_corners=False).reshape(N, Fr, 2, H, W)
    # residuals with the global warp and with global + local field (same definition as estimate_align's residual)
    z = torch.zeros_like(delta)
    y0, v0 = _sample_frames(xa, _field_to_grid(scale, tx, ty, z, H, W))
    y1, v1 = _sample_frames(xa, _field_to_grid(scale, tx, ty, delta, H, W))

    def _rel(y, v):
        vf = v.float()
        d = ((y - xb) ** 2 * vf).sum(dim=(1, 2, 3, 4))
        nn = ((xb ** 2) * vf).sum(dim=(1, 2, 3, 4)).clamp_min(1e-8)
        return torch.sqrt(d / nn)

    r_g, r_l = _rel(y0, v0), _rel(y1, v1)
    # guard (review Dec-12): tiles are picked by NCC but the loss is MSE -- never let the field make a pair's input
    # difference WORSE than the global-only alignment; such pairs fall back to the global path (zero field).
    worse = r_l > r_g
    if bool(worse.any()):
        delta = torch.where(worse.view(N, 1, 1, 1, 1), torch.zeros_like(delta), delta)
        tile_shift = torch.where(worse.view(N, 1, 1, 1, 1), torch.zeros_like(tile_shift), tile_shift)
        moved = torch.where(worse, torch.zeros_like(moved), moved)
        r_l = torch.where(worse, r_g, r_l)
    px = torch.stack([tile_shift[:, :, 0] * W / 2.0, tile_shift[:, :, 1] * H / 2.0], 2)   # latent px
    stats = {"shift_px": px.norm(dim=2).mean(dim=(1, 2, 3)), "moved_frac": moved, "r_global": r_g, "r_local": r_l,
             "misaligned_share": (r_g ** 2 - r_l ** 2) / (r_g ** 2).clamp_min(1e-8)}
    return delta, stats


def estimate_local(*args, **kwargs):
    """fp32, autocast off (same reason as estimate_align)."""
    import torch as _t
    with _t.autocast(device_type="cuda", enabled=False):
        args = tuple(a.float() if _t.is_tensor(a) and a.is_floating_point() else a for a in args)
        return _estimate_local_impl(*args, **kwargs)


def warp_local(x: torch.Tensor, scale, tx, ty, delta: torch.Tensor, inverse: bool = False):
    """Warp x [N,F,C,H,W] with the global transform + per-frame field (with grad, fp32, autocast off).
    Returns (warped [N,F,C,H,W], valid [N,F,1,H,W])."""
    import torch as _t
    with _t.autocast(device_type="cuda", enabled=False):
        N, Fr, C, H, W = x.shape
        return _sample_frames(x.float(), _field_to_grid(scale, tx, ty, delta, H, W, inverse=inverse))


def aligned_mse_local(pred: torch.Tensor, target: torch.Tensor, scale, tx, ty, delta: torch.Tensor,
                      row_weight: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """aligned_mse with the per-tile field: warp(pred) vs target over the valid area, rows weighted by row_weight [N].
    The PREDICTION is warped into the target's frame; the target is never resampled. Same normalisation as aligned_mse
    (mean over valid elements per row)."""
    w, v = warp_local(pred, scale, tx, ty, delta, inverse=inverse)
    vf = v.to(w.dtype)
    per = ((w.float() - target.float()) ** 2 * vf).sum(dim=(1, 2, 3, 4)) / (
        vf.sum(dim=(1, 2, 3, 4)) * w.shape[2]).clamp_min(1.0)
    rw = row_weight.to(per.dtype)
    return (per * rw).sum() / rw.sum().clamp_min(1.0)
