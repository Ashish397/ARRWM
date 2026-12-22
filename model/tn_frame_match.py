"""Frame-level TN (user spec, 2026-12-18 afternoon). Replaces the per-block search of model/tn_block_match.py.

User: "The block matching with neighbours and all that ... needs to go. Just match frame level in dt, then use carn
style dx dy alignment and bin the rest and this is what gives us our mse terms. Then we won't need the m1 unmatched
terms thing. Just match it to a frame." and "Dt cannot ever go backwards actively. It can go forwards or stay there
(first reference cannot go back to seeds ...)".

1. TIME. Generated frames are walked in rollout order (the generated context chunks first, then the trained window).
   Each frame picks ONE real frame. The pick may stay on the previous frame's pick or move forward by at most
   ``max_step`` usable real frames; it never moves back and never enters the real seed. "Usable" skips encoder
   block-seam latents and anything the caller masks with ``real_ok``, so a seam is stepped over, not got stuck on.
2. POSITION. For every candidate real frame, one whole-frame shift (dy, dx) in whole latent cells, |dy| <= max_dy,
   |dx| <= max_dx: the shift with the smallest relative squared residual over the overlap (the CARN alignment measure,
   model/carn_align.py, without zoom: resampling softens the real frame). The candidate with the smallest residual
   wins; residuals are multiplied by (1 + lam * |step - 1|) so equal candidates keep real speed.
3. LOSS. On the overlap only (the border the shift pushes out is dropped): the squared error between the shifted
   generated frame and the picked real frame, split per 8x8-cell block and channel into level + contrast + pattern
   (model.tn_block_match.split_terms_blocks; their sum is the block MSE), on two half-offset block grids, mean over
   blocks, channels and grids, then mean over ALL frames of the chunk (a frame with no usable real frame adds 0).
   No per-block search, no neighbour rule, no unmatched-cell terms.
4. GATE (user, same day: "Bring back the gate and calibrate it so that things don't get destabilised"). A block
   carries loss only when its correlation with the aligned real block (all channels pooled, the definition of
   tn_block_match.block_search) is >= ``tau`` and neither block is flat. Gated-out blocks add 0; the block sum is
   divided by ALL blocks of the grid, so a frame that matches nowhere pulls nowhere. tau < -1 switches it off.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from model.tn_block_match import _blocks, split_terms_blocks


@torch.no_grad()
def shift_residuals(a: torch.Tensor, b: torch.Tensor, max_dy: int, max_dx: int) -> torch.Tensor:
    """a [C,H,W] (generated frame), b [K,C,H,W] (real candidates), fp32.

    Returns r [K, 2*max_dy+1, 2*max_dx+1]: r[k,i,j] = sum_overlap (a(y,x) - b_k(y+dy, x+dx))^2 / sum_overlap b_k^2,
    dy = i - max_dy, dx = j - max_dx, overlap = cells (y,x) of a whose partner (y+dy, x+dx) lies inside the frame.
    """
    C, H, W = a.shape
    pad = (int(max_dx), int(max_dx), int(max_dy), int(max_dy))
    bp = F.pad(b, pad)                                                            # [K,C,H+2dy,W+2dx]
    cross = F.conv2d(bp, a[None])                                                 # [K,1,2dy+1,2dx+1]  sum a*b
    ones = F.pad(torch.ones((1, 1, H, W), device=a.device, dtype=a.dtype), pad)
    sa = F.conv2d(ones, (a * a).sum(0, keepdim=True)[None])                       # [1,1,..]          sum a^2 on overlap
    sb = F.conv2d((bp * bp).sum(1, keepdim=True),
                  torch.ones((1, 1, H, W), device=a.device, dtype=a.dtype))       # [K,1,..]          sum b^2 on overlap
    return ((sa + sb - 2.0 * cross).clamp_min(0.0) / sb.clamp_min(1e-8))[:, 0]


@torch.no_grad()
def track_monotone(
    gen: torch.Tensor, real: torch.Tensor, t_prev: int, *, max_step: int = 2, max_dy: int = 3, max_dx: int = 6,
    lam: float = 0.02, real_ok: Optional[torch.Tensor] = None, t_min: int = 0, lost_resid: float = float("inf"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """gen [F,C,H,W] generated frames in rollout order; real [T,C,H,W]; ``t_prev`` = the real index the frame before
    gen[0] sits on (for the first generated frame of a rollout: its own nominal index - 1).

    ``lost_resid`` (user: "If it doesn't find anything then so be it, we match to the nearest"): when even the best
    candidate's residual is >= lost_resid the frame found nothing; it then takes the next usable real frame (real
    speed) with that frame's best shift, instead of freezing on a stale frame. locked[f] False marks such frames.

    Returns (t [F] long, dy [F] long, dx [F] long, resid [F] float, ok [F] bool, locked [F] bool). Frame f picks among the first
    ``max_step + 1`` usable real indices >= max(previous pick, t_min); ok[f] False = no usable real frame is left
    (the pointer then stays where it was and the frame carries no loss).
    """
    if gen.dim() != 4 or real.dim() != 4 or tuple(gen.shape[1:]) != tuple(real.shape[1:]):
        raise RuntimeError(f"track_monotone: gen {tuple(gen.shape)} / real {tuple(real.shape)} must be [*,C,H,W] alike")
    if int(max_step) < 1 or int(max_dy) < 0 or int(max_dx) < 0:
        raise RuntimeError("track_monotone: max_step >= 1 and max_dy, max_dx >= 0 required")
    if torch.is_autocast_enabled():
        raise RuntimeError("track_monotone: call outside autocast (the residuals need fp32)")
    Fn, T, dev = int(gen.shape[0]), int(real.shape[0]), gen.device
    usable = torch.ones(T, dtype=torch.bool, device=dev) if real_ok is None else real_ok.to(dev).bool().clone()
    usable[:max(int(t_min), 0)] = False
    vi = torch.nonzero(usable, as_tuple=False)[:, 0]                              # usable real indices, ascending
    t = torch.zeros(Fn, dtype=torch.long, device=dev)
    dy = torch.zeros(Fn, dtype=torch.long, device=dev)
    dx = torch.zeros(Fn, dtype=torch.long, device=dev)
    res = torch.full((Fn,), float("nan"), device=dev)
    ok = torch.zeros(Fn, dtype=torch.bool, device=dev)
    locked = torch.zeros(Fn, dtype=torch.bool, device=dev)
    cur = int(t_prev)
    ny, nx = 2 * int(max_dy) + 1, 2 * int(max_dx) + 1
    for f in range(Fn):
        p = int(torch.searchsorted(vi, torch.tensor(cur, device=dev)))            # first usable index >= current pick
        # a stay is only possible when the previous pick itself is still usable; otherwise every candidate is a
        # forward move and only max_step of them are allowed (review 2026-12-18: the first frame could jump 3)
        stay = p < int(vi.numel()) and int(vi[p]) == cur
        cand = vi[p:p + int(max_step) + (1 if stay else 0)]
        if int(cand.numel()) == 0:
            t[f] = cur
            continue
        r = shift_residuals(gen[f].float(), real[cand].float(), max_dy, max_dx)   # [K,ny,nx]
        steps = torch.arange(int(cand.numel()), device=dev, dtype=r.dtype) + (0.0 if stay else 1.0)
        rk, flat = r.reshape(int(cand.numel()), -1).min(dim=1)                     # best shift per candidate
        k = int(torch.argmin(rk * (1.0 + float(lam) * (steps - 1.0).abs())))
        locked[f] = bool(float(rk.min()) < float(lost_resid))
        if not bool(locked[f]):                                                    # found nothing: real speed
            k = min(1 if stay else 0, int(cand.numel()) - 1)
        t[f] = cand[k]
        dy[f] = int(flat[k]) // nx - int(max_dy)
        dx[f] = int(flat[k]) % nx - int(max_dx)
        res[f] = rk[k]
        ok[f] = True
        cur = int(cand[k])
    return t, dy, dx, res, ok, locked


def frame_match_loss(
    pred: torch.Tensor, real: torch.Tensor, t: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor, ok: torch.Tensor, *,
    block: int = 8, w_level: float = 1.4, w_contrast: float = 4.1, w_pattern: float = 1.0,
    tau: float = -2.0, var_floor: float = 1e-3, return_corr: bool = False, w_m1: float = 0.0, carn_local: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """pred [F,C,H,W] (grad); real [T,C,H,W]; t, dy, dx, ok [F] from ``track_monotone`` for these frames.

    Generated cell (y, x) of frame f is compared with real cell (y + dy[f], x + dx[f]) of real frame t[f], on the
    overlap. Returns (loss, logs); loss = mean over ALL F frames (not-ok frames add 0) of the mean over the two block
    grids of sum over gate-passing blocks of channel-mean(w_level*level + w_contrast*contrast + w_pattern*pattern)
    / number of all blocks of that grid. ``return_corr=True`` also returns the per-block correlations (1-D, both
    grids, non-flat blocks only) for calibrating ``tau``.

    ``carn_local`` (user 2026-12-18: "do the dt and then fix it in the last mile like we do for CARN's matcher"): after
    the frame pick t[f] and its whole-frame shift, CARN's own matcher (model/carn_align.estimate_local, its defaults:
    4x7 tiles, +-2 latent px in 0.5 steps, per-channel NCC, kept only for NCC >= 0.5 and gain >= 0.05, tile shifts
    blended into a smooth field, never worse than the whole-frame alignment) finds the per-tile dx/dy between the
    generated frame and the real frame, and the PREDICTION is warped (with grad) by whole-frame shift + field into the
    real frame's coordinates, exactly as CARN's aligned loss does; the real frame is never resampled. Blocks are then
    taken on the full frame and count only when every cell is valid under the warp.

    ``w_m1`` (user 2026-12-18: "if the gate vetoes, then find the closest frame and put m1 on it so that we have some
    supervision at least"; "the unmatched vs matched is more trouble than it's worth"): every frame with a real frame
    also gets the old M1 against that same real frame t[f] -- per-channel energy e = mean over ALL H*W cells of x^2
    (no shift, no crop, no cell bookkeeping), m1_f = mean_c (e_x - e_y)^2 -- weighted by the share of that frame's
    blocks the gate vetoed: + w_m1 * veto_f * m1_f. A fully matched frame gets none, a fully vetoed frame all of it.
    """
    if pred.dim() != 4 or real.dim() != 4 or tuple(pred.shape[1:]) != tuple(real.shape[1:]):
        raise RuntimeError(f"frame_match_loss: pred {tuple(pred.shape)} / real {tuple(real.shape)} must be [*,C,H,W] alike")
    Fn, C, H, W = pred.shape
    if not (int(t.numel()) == int(dy.numel()) == int(dx.numel()) == int(ok.numel()) == int(Fn)):
        raise RuntimeError("frame_match_loss: t, dy, dx, ok must have one entry per frame")
    if torch.is_autocast_enabled():
        raise RuntimeError("frame_match_loss: call outside autocast (fp32)")
    b = int(block)
    pred = pred.float()
    total = pred.new_zeros(())
    acc = {k: 0.0 for k in ("L", "C", "P", "sx", "sy", "dg", "dr", "n", "ov", "pass", "blocks", "flat", "corr", "m1", "veto", "m1w", "er", "lmoved", "lpx", "rg", "rl")}
    corr_all = []
    for f in range(int(Fn)):
        if not bool(ok[f]):
            continue
        ddy, ddx = int(dy[f]), int(dx[f])
        vmask = None
        if carn_local:
            from model.carn_align import estimate_local, warp_local
            one = torch.ones(1, device=pred.device, dtype=torch.float32)
            # CARN's warp samples its input at u + t: warped(Y, X) = pred(Y - dy, X - dx) lines generated cell (y, x) up
            # with real cell (y + dy, x + dx)  ->  t = (-dx, -dy) in normalised coords.
            txn, tyn = one * (-ddx) * 2.0 / W, one * (-ddy) * 2.0 / H
            r_one = real[int(t[f])].detach().float()[None, None]                    # [1,1,C,H,W]
            delta, lst = estimate_local(pred[f].detach()[None, None], r_one, one, txn, tyn)
            wp, vv = warp_local(pred[f][None, None], one, txn, tyn, delta)          # grad flows to pred
            g, r, vmask = wp[0], r_one[0], vv[0].float()                            # [1,C,H,W], [1,C,H,W], [1,1,H,W]
            acc["lmoved"] += float(lst["moved_frac"][0]); acc["lpx"] += float(lst["shift_px"][0])
            acc["rg"] += float(lst["r_global"][0]); acc["rl"] += float(lst["r_local"][0])
        else:
            y0, y1 = max(0, -ddy), H - max(0, ddy)
            x0, x1 = max(0, -ddx), W - max(0, ddx)
            g = pred[f:f + 1, :, y0:y1, x0:x1]                                          # [1,C,h,w] grad
            r = real[int(t[f])].detach().float()[None, :, y0 + ddy:y1 + ddy, x0 + ddx:x1 + ddx]
        if not bool(torch.isfinite(r).all()):
            raise RuntimeError(f"frame_match_loss: non-finite real frame {int(t[f])} (it should have been masked)")
        h, w = int(g.shape[-2]), int(g.shape[-1])
        per_f = pred.new_zeros(())
        n_grid = 0
        f_pass, f_blocks = 0.0, 0.0
        for off in ((0, 0), (b // 2, b // 2)):
            nh, nw = (h - off[0]) // b, (w - off[1]) // b
            if nh < 1 or nw < 1:
                continue
            oy, ox = off                                   # true half-offset grids (review: centring broke the half offset)
            xb, yb = _blocks(g, (oy, ox), nh, nw, b), _blocks(r, (oy, ox), nh, nw, b)   # [1,nh,nw,C,b,b]
            L, Cn, P = split_terms_blocks(xb, yb)                                         # [1,nh,nw,C]
            with torch.no_grad():                                                         # gate: pooled-channel correlation
                xc = xb.detach() - xb.detach().mean((-1, -2), keepdim=True)
                yc = yb - yb.mean((-1, -2), keepdim=True)
                va, vb = (xc * xc).mean((-1, -2)).sum(-1), (yc * yc).mean((-1, -2)).sum(-1)       # [1,nh,nw]
                ncc = ((xc * yc).mean((-1, -2)).sum(-1) / (va * vb + 1e-12).sqrt()).clamp(-1.0, 1.0)
                live = (va >= var_floor) & (vb >= var_floor) & torch.isfinite(ncc)
                bval = torch.ones_like(live)
                if vmask is not None:                                                     # every cell valid under the warp
                    bval = _blocks(vmask, (oy, ox), nh, nw, b).amin((-1, -2, -3)) > 0.5
                    live = live & bval
                n_blk = float(bval.sum())
            if n_blk < 1.0:
                continue
            with torch.no_grad():
                m = live & (ncc >= float(tau))
                mf = m.to(pred.dtype)
                if return_corr:
                    corr_all.append(ncc[live].flatten())
            per_block = (w_level * L + w_contrast * Cn + w_pattern * P).mean(-1)          # [1,nh,nw]
            per_f = per_f + (per_block * mf).sum() / n_blk
            n_grid += 1
            with torch.no_grad():
                nm = float(mf.sum())
                f_pass += nm; f_blocks += n_blk
                acc["pass"] += nm; acc["blocks"] += n_blk; acc["flat"] += float((~live & bval).sum())
                if nm > 0:
                    acc["L"] += float((L.mean(-1) * mf).sum()); acc["C"] += float((Cn.mean(-1) * mf).sum())
                    acc["P"] += float((P.mean(-1) * mf).sum()); acc["corr"] += float((ncc * mf).sum())
        if n_grid == 0:
            continue
        total = total + per_f / float(n_grid)
        veto = 1.0 - f_pass / max(f_blocks, 1.0)                                    # share of this frame's blocks the gate vetoed
        r_full = real[int(t[f])].detach().float()
        e_x = (pred[f] * pred[f]).mean((-1, -2))                                    # [C] energy, whole frame, grad
        e_y = (r_full * r_full).mean((-1, -2))
        m1_f = ((e_x - e_y) ** 2).mean()
        if float(w_m1) > 0.0 and veto > 0.0:
            total = total + float(w_m1) * veto * m1_f
        acc["m1"] += float(m1_f.detach()); acc["veto"] += veto; acc["m1w"] += veto * float(m1_f.detach())
        acc["er"] += float((e_x.detach().sum() / e_y.sum().clamp_min(1e-12)))
        with torch.no_grad():
            gd = g.detach() if vmask is None else pred[f:f + 1].detach()     # monitors on the UNWARPED frame
            acc["sx"] += float(gd.std((-1, -2), unbiased=False).mean()); acc["sy"] += float(r.std((-1, -2), unbiased=False).mean())
            step = lambda z: float(((z[..., 1:, :] - z[..., :-1, :]) ** 2).mean() + ((z[..., :, 1:] - z[..., :, :-1]) ** 2).mean())
            acc["dg"] += step(gd); acc["dr"] += step(r)
            acc["n"] += 1.0; acc["ov"] += (float(h * w) / float(H * W)) if vmask is None else float(vmask.mean())
    loss = total / float(Fn)
    n = max(acc["n"], 1.0)
    nb = max(acc["pass"], 1.0)
    logs = {
        "stat/fm_gate_pass": acc["pass"] / max(acc["blocks"], 1.0),          # share of blocks (frames with a real frame) that carry loss
        "stat/fm_flat": acc["flat"] / max(acc["blocks"], 1.0),
        "stat/fm_corr": acc["corr"] / nb,                                     # mean correlation of the passing blocks
        "stat/fm_frames": acc["n"] / float(Fn),                      # share of frames that carry the loss
        "stat/fm_overlap": acc["ov"] / n,                            # share of the frame inside the overlap
        "stat/fm_level": acc["L"] / nb, "stat/fm_contrast": acc["C"] / nb, "stat/fm_pattern": acc["P"] / nb,   # per passing block
        "stat/fm_contrast_ratio": acc["sx"] / max(acc["sy"], 1e-12),               # generated / real spread
        "stat/fm_detail_ratio": (acc["dg"] / max(acc["dr"], 1e-12)) ** 0.5,        # generated / real cell-to-cell step
        "stat/fm_m1": acc["m1"] / n,                                 # unweighted M1 per frame (frames with a real frame)
        "stat/fm_veto": acc["veto"] / n,                             # mean share of a frame's blocks the gate vetoed
        "stat/fm_m1_loss": float(w_m1) * acc["m1w"] / float(Fn),     # the M1 part of the returned loss
        "stat/fm_energy_ratio": acc["er"] / n,                       # generated / real whole-frame energy
        "stat/fm_local_moved": acc["lmoved"] / n,                    # CARN last mile: share of tiles given an extra shift
        "stat/fm_local_px": acc["lpx"] / n,                          # ... mean extra shift, latent cells (incl. unmoved tiles)
        "stat/fm_r_global": acc["rg"] / n, "stat/fm_r_local": acc["rl"] / n,   # residual before / after the last mile
    }
    if return_corr:
        return loss, logs, (torch.cat(corr_all) if corr_all else pred.new_zeros(0))
    return loss, logs
