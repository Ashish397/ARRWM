"""TN "block match" (2026-12-17): block-level spatio-temporal search + split MSE, neighbour-agreement gate.

For every 8x8-cell block of a generated latent frame (two block grids, offset by half a block):

1. SEARCH (no gradient). Among the real blocks of the same ride displaced by whole cells (|dy| <= ry, |dx| <= rx) and whole
   latent steps (|dt| <= rt), pick the one maximising
       corr - lam * sqrt(dt^2 + (dy/b)^2 + (dx/b)^2),
   corr = sum_c cov_c / sqrt(sum_c var_gen,c * sum_c var_real,c) (per-channel block mean removed, channels pooled).
   Candidates must lie fully inside the frame, be allowed by ``real_ok`` (no seed context, no encoder block seams) and
   not be flat (channel-summed variance >= ``var_floor``; near-flat sky blocks have no defined correlation).
   The distance term only breaks ties between candidates; it carries no gradient.
2. GATE (no gradient). A block is MATCHED when corr >= tau AND at least ``min_neighbours`` of its 4 neighbouring blocks
   (same frame, same grid) are also >= tau with a pick within ``neighbour_tol`` in each of dt, dy, dx.
   Calibration (5090, 4 rides, +-6 cells, +-6 steps): tau 0.41 with 2 neighbours lets 1% of unrelated blocks of the
   same ride through and keeps 98-100% of true matches under blur / contrast loss / CARN-F damage.
3. GRID CONFLICT (no gradient). Greedy, highest corr first: a matched block is kept unless an already-kept overlapping
   block of the other grid has a different pick (any difference in dt, dy or dx). So no cell is pulled towards two
   different real blocks: one target per region, never an average of two. (Cells where both grids agree carry the
   loss twice; rows 0-3 / 56-59 and columns 0-3 / 100-103 are covered by one grid only.)
4. LOSS on matched blocks only, per channel, against the ONE picked real block (stop-grad):
       level    = (m_x - m_y)^2
       contrast = (s_x - s_y)^2
       pattern  = 2 * sg(s_x) * s_y * (1 - rho)
   level + contrast + pattern == the block's MSE exactly (value); the pattern term's gradient goes through rho only, so
   lowering contrast cannot lower it. Summed over matched blocks and divided by ALL blocks (so the push fades as
   matches thin out instead of concentrating on the few that remain). Unmatched blocks get no loss.

Everything is whole cells / whole steps and one target per block: nothing is interpolated or averaged.

Extensions (2026-12-18, user spec):

5. DT TRACKING (``track_consensus``, no gradient). The rollout drifts in time against the ride (measured: up to 12 s
   behind, 8 s ahead), far beyond a fixed +-rt. So the time offset is TRACKED per 3-frame chunk from the rollout start:
   each chunk tries every whole-step offset within ``rt_track`` of the previous chunk's offset and takes the one at
   which the most blocks pass the gate (grid (0,0), ties to the offset nearest the previous one, i.e. the ride
   advancing in step with the rollout). User 2026-12-18: the consensus is simply the largest count, no minimum
   (``min_blocks`` = 1); with no passing block at any offset the previous offset is HELD. ``real_ok`` blinds encoder block seams and the seed, so they can never be matched. The
   block search of the loss then runs around the tracked offset with a small +-rt (the block-level deviation).
6. UNMATCHED TERM (``unmatched_stats_loss``). Cells not covered by any matched block get a statistics loss against
   the ONE real frame at the tracked time (same cells, no averaging over frames): per channel, squared difference of
   the mean, of the spread (std) and of the total variation (mean |horizontal step| + mean |vertical step|), each
   computed over the unmatched cells only, weighted, and scaled by the unmatched share of the frame (so, like the
   matched term, the push scales with the area it covers).
"""
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

GRIDS = ((0, 0), (4, 4))


@torch.no_grad()
def block_search(
    sel: torch.Tensor, real: torch.Tensor, tmap: torch.Tensor, *, ry: int, rx: int, rt: int,
    offset: Tuple[int, int] = (0, 0), lam: float = 0.02, block: int = 8,
    real_ok: Optional[torch.Tensor] = None, frames_per_call: int = 3, var_floor: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """sel [F,C,H,W], real [T,C,H,W], tmap [F] (index in ``real`` of each sel frame), real_ok [T] bool.
    ``var_floor``: blocks whose channel-summed variance is below it (real: about the 1e-4 quantile is 0.13-0.30) are
    flat; a flat real block is never a candidate and a flat generated block has no candidates.

    Returns corr [F,nh,nw] of the pick (-1 where the block has no valid candidate), pick [F,nh,nw,3] long (dt,dy,dx),
    has_cand [F,nh,nw] bool.
    """
    Fn, C, H, W = sel.shape
    T = int(real.shape[0])
    b = int(block)
    dev = sel.device
    nh, nw = (H - offset[0]) // b, (W - offset[1]) // b
    dys = torch.arange(-ry, ry + 1, device=dev)
    dxs = torch.arange(-rx, rx + 1, device=dev)
    Sy, Sx = int(dys.numel()), int(dxs.numel())
    rows = offset[0] + torch.arange(nh, device=dev)[:, None] * b + dys[None]          # [nh,Sy] top row of the block
    cols = offset[1] + torch.arange(nw, device=dev)[:, None] * b + dxs[None]          # [nw,Sx]
    valid_sp = ((rows >= 0) & (rows <= H - b))[:, :, None, None] & ((cols >= 0) & (cols <= W - b))[None, None]
    dist_sp = (dys.float()[:, None] / b) ** 2 + (dxs.float()[None] / b) ** 2          # [Sy,Sx]
    dts = list(range(-rt, rt + 1))
    corr_out, pick_out, has_out = [], [], []
    for f0 in range(0, Fn, int(frames_per_call)):
        g = sel[f0:f0 + frames_per_call].float()
        tm = tmap[f0:f0 + frames_per_call]
        n = int(g.shape[0])
        A = g[..., offset[0]:offset[0] + nh * b, offset[1]:offset[1] + nw * b]
        A = A.reshape(n, C, nh, b, nw, b).permute(0, 1, 2, 4, 3, 5)                    # [n,C,nh,nw,b,b]
        A = A - A.mean((-1, -2), keepdim=True)
        va = (A * A).mean((-1, -2)).sum(1)                                            # [n,nh,nw]
        a_ok = torch.isfinite(va) & (va >= var_floor)                                 # a flat generated block cannot be placed
        sc_all, n_all = [], []
        for dt in dts:
            ridx = tm + dt
            ok = (ridx >= 0) & (ridx < T)
            if real_ok is not None:
                ok = ok & real_ok[ridx.clamp(0, T - 1)]
            rp = F.pad(real[ridx.clamp(0, T - 1)].float(), (rx, rx, ry, ry))
            Bk = rp.unfold(2, b, 1).unfold(3, b, 1)[:, :, (rows + ry)[:, :, None, None], (cols + rx)[None, None]]
            Eb = Bk.mean((-1, -2))                                                     # [n,C,nh,Sy,nw,Sx]
            # fp32 E[y^2]-E[y]^2 goes <= 0 on near-flat real blocks (blown-out sky): clamp, and such a block is
            # not a candidate (its correlation is undefined; unguarded it gave NaN or corr > 1).
            vb = ((Bk * Bk).mean((-1, -2)) - Eb * Eb).clamp_min(0).sum(1)              # [n,nh,Sy,nw,Sx]
            num = torch.einsum("tcijyx,tciujvyx->tiujv", A, Bk) / (b * b)
            ncc = (num / (va[:, :, None, :, None] * vb + 1e-12).sqrt()).clamp(-1.0, 1.0)
            v = (valid_sp[None] & ok[:, None, None, None, None] & (vb >= var_floor) & torch.isfinite(ncc)
                 & a_ok[:, :, None, :, None])
            ncc = torch.nan_to_num(ncc, nan=-1.0)
            sc = torch.where(v, ncc - lam * (dt * dt + dist_sp[None, None, :, None, :]) ** 0.5,
                             torch.full_like(ncc, -1e9))
            sc_all.append(sc.permute(0, 1, 3, 2, 4))                                   # [n,nh,nw,Sy,Sx]
            n_all.append(ncc.permute(0, 1, 3, 2, 4))
        sc = torch.stack(sc_all, 3).reshape(n, nh, nw, -1)                             # candidate order (dt, dy, dx)
        nc = torch.stack(n_all, 3).reshape(n, nh, nw, -1)
        bi = sc.argmax(-1)
        has = sc.gather(-1, bi[..., None])[..., 0] > -1e8
        bn = torch.where(has, nc.gather(-1, bi[..., None])[..., 0], torch.full_like(va, -1.0))
        dtt = torch.tensor(dts, device=dev)[bi // (Sy * Sx)]
        pk = torch.stack([dtt, dys[(bi // Sx) % Sy], dxs[bi % Sx]], -1)
        pk = torch.where(has[..., None], pk, torch.zeros_like(pk))
        corr_out.append(bn)
        pick_out.append(pk)
        has_out.append(has)
    return torch.cat(corr_out), torch.cat(pick_out), torch.cat(has_out)


@torch.no_grad()
def neighbour_count(pick: torch.Tensor, m: torch.Tensor, tol: int = 1) -> torch.Tensor:
    """Number of the 4 neighbouring blocks (same frame) that are in ``m`` with a pick within ``tol`` in dt, dy and dx."""
    out = torch.zeros(m.shape, device=m.device, dtype=torch.long)
    nh, nw = m.shape[1], m.shape[2]
    close_v = (pick[:, 1:] - pick[:, :-1]).abs().amax(-1) <= tol                       # between rows i and i+1
    both_v = m[:, 1:] & m[:, :-1] & close_v
    out[:, 1:] += both_v.long()
    out[:, :-1] += both_v.long()
    close_h = (pick[:, :, 1:] - pick[:, :, :-1]).abs().amax(-1) <= tol                 # between cols j and j+1
    both_h = m[:, :, 1:] & m[:, :, :-1] & close_h
    out[:, :, 1:] += both_h.long()
    out[:, :, :-1] += both_h.long()
    return out


@torch.no_grad()
def resolve_grid_conflicts(corr, pick, m, tol: int = 0):
    """corr/pick/m: 2-element lists for grids (0,0) and (b/2,b/2). Greedy, highest corr first (per frame, both grids
    together): a matched block is KEPT unless an already-kept overlapping block of the other grid has a pick that
    differs by more than ``tol`` in dt, dy or dx. With tol=0 no cell is ever pulled towards two different real blocks,
    and a block that lost to a better one cannot itself knock out a third. Returns the 2 new masks."""
    Fn = m[0].shape[0]
    dev = m[0].device
    c_ = [corr[0].detach().cpu(), corr[1].detach().cpu()]
    p_ = [pick[0].detach().cpu(), pick[1].detach().cpu()]
    m_ = [m[0].detach().cpu(), m[1].detach().cpu()]
    keep = [torch.zeros_like(m_[0]), torch.zeros_like(m_[1])]
    shifts = ((-1, 0), (0, 1))                       # grid 0 block (i,j) overlaps grid 1 (i-1..i, j-1..j); grid 1 -> (k..k+1, l..l+1)
    for f in range(Fn):
        items = []
        for g in (0, 1):
            idx = m_[g][f].nonzero()
            for i, j in idx.tolist():
                items.append((float(c_[g][f, i, j]), g, i, j))
        items.sort(key=lambda t: (-t[0], t[1], t[2], t[3]))
        for _, g, i, j in items:
            o = 1 - g
            nho, nwo = m_[o].shape[1], m_[o].shape[2]
            ok = True
            for a in shifts[g]:
                for c in shifts[g]:
                    k, l = i + a, j + c
                    if 0 <= k < nho and 0 <= l < nwo and bool(keep[o][f, k, l]):
                        if int((p_[g][f, i, j] - p_[o][f, k, l]).abs().max()) > tol:
                            ok = False
                            break
                if not ok:
                    break
            if ok:
                keep[g][f, i, j] = True
    return [keep[0].to(dev), keep[1].to(dev)]


def _blocks(x: torch.Tensor, offset, nh: int, nw: int, b: int) -> torch.Tensor:
    """[F,C,H,W] -> [F,nh,nw,C,b,b] on the grid at ``offset``."""
    Fn, C = x.shape[0], x.shape[1]
    x = x[..., offset[0]:offset[0] + nh * b, offset[1]:offset[1] + nw * b]
    return x.reshape(Fn, C, nh, b, nw, b).permute(0, 2, 4, 1, 3, 5)


@torch.no_grad()
def gather_targets(real, tmap, pick, offset, b: int = 8) -> torch.Tensor:
    """The picked real block of every block: [F,nh,nw,C,b,b]. Callers must mask blocks without a valid candidate."""
    Fn, nh, nw = pick.shape[:3]
    T, C, H, W = real.shape
    dev = real.device
    t = (tmap[:, None, None] + pick[..., 0]).clamp(0, T - 1)
    r = (offset[0] + torch.arange(nh, device=dev)[None, :, None] * b + pick[..., 1]).clamp(0, H - b)
    c = (offset[1] + torch.arange(nw, device=dev)[None, None, :] * b + pick[..., 2]).clamp(0, W - b)
    U = real.float().unfold(2, b, 1).unfold(3, b, 1)                                   # [T,C,H-b+1,W-b+1,b,b] (view)
    return U[t, :, r, c]                                                               # [F,nh,nw,C,b,b]


def split_terms_blocks(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8):
    """x (grad), y (target): [...,C,b,b]. Returns level, contrast, pattern, each [...,C]; their sum is the block MSE."""
    mx, my = x.mean((-1, -2)), y.mean((-1, -2))
    xc, yc = x - mx[..., None, None], y - my[..., None, None]
    vx, vy = (xc * xc).mean((-1, -2)), (yc * yc).mean((-1, -2))
    sx, sy = (vx + eps).sqrt(), (vy + eps).sqrt()
    rho = (xc * yc).mean((-1, -2)) / (sx * sy)
    return (mx - my) ** 2, (sx - sy) ** 2, 2.0 * sx.detach() * sy * (1.0 - rho)


def block_match_split_loss(
    pred: torch.Tensor, sel: torch.Tensor, real: torch.Tensor, tmap: torch.Tensor, *,
    ry: int = 6, rx: int = 6, rt: int = 6, block: int = 8, lam: float = 0.02,
    tau: float = 0.41, min_neighbours: int = 2, neighbour_tol: int = 1,
    w_level: float = 1.4, w_contrast: float = 4.1, w_pattern: float = 1.0,
    real_ok: Optional[torch.Tensor] = None, grids: Sequence[Tuple[int, int]] = GRIDS,
    frames_per_call: int = 3, conflict_tol: int = 0, var_floor: float = 1e-3,
    return_cell_mask: bool = False,
):
    """pred [F,C,H,W] (grad), sel [F,C,H,W] (detached selector, frame-aligned with pred), real [T,C,H,W], tmap [F].

    Returns (loss scalar with grad, logs). loss = mean over the grids of
    sum_matched(w_level*level + w_contrast*contrast + w_pattern*pattern, channel-mean) / (number of ALL blocks).
    ``return_cell_mask=True`` also returns cell_matched [F,H,W] bool: cells covered by a matched block of either grid.
    """
    if pred.dim() != 4 or tuple(sel.shape) != tuple(pred.shape):
        raise RuntimeError(f"block_match: pred {tuple(pred.shape)} / selector {tuple(sel.shape)} must be equal [F,C,H,W]")
    if int(tmap.numel()) != int(pred.shape[0]):
        raise RuntimeError(f"block_match: tmap {tuple(tmap.shape)} != frames {int(pred.shape[0])}")
    b = int(block)
    if len(grids) != 2 or tuple(grids[0]) != (0, 0) or tuple(grids[1]) != (b // 2, b // 2):
        raise RuntimeError("block_match: grids must be ((0,0),(block/2,block/2))")
    pred = pred.float()                                # fp32 throughout; callers run this outside autocast
    sel = sel.detach().float()
    real = real.detach()
    if torch.is_autocast_enabled():
        raise RuntimeError("block_match: call outside autocast (the correlation needs fp32)")
    corr, pick, m_raw, m_nb = [], [], [], []
    n_has = 0.0
    for o in grids:
        cr, pk, has = block_search(sel, real, tmap, ry=ry, rx=rx, rt=rt, offset=o, lam=lam, block=b,
                                   real_ok=real_ok, frames_per_call=frames_per_call, var_floor=var_floor)
        n_has += float(has.sum())
        m0 = has & (cr >= tau)
        m1 = m0 & (neighbour_count(pk, m0, neighbour_tol) >= int(min_neighbours)) if min_neighbours > 0 else m0
        corr.append(cr); pick.append(pk); m_raw.append(m0); m_nb.append(m1)
    m_fin = resolve_grid_conflicts(corr, pick, m_nb, conflict_tol)
    total = pred.new_zeros(())
    acc = {k: 0.0 for k in ("L", "C", "P", "n", "all", "raw", "nb", "edge", "adt", "ady", "adx", "zero",
                             "sx", "sy", "dg", "dr", "corr", "sdt", "sdy", "sdx")}
    cell_matched = torch.zeros((int(pred.shape[0]), int(pred.shape[2]), int(pred.shape[3])), dtype=torch.bool,
                               device=pred.device)
    for o, pk, m, m0, m1, cr in zip(grids, pick, m_fin, m_raw, m_nb, corr):
        Fn, nh, nw = m.shape
        cell_matched[:, o[0]:o[0] + nh * b, o[1]:o[1] + nw * b] |= m.repeat_interleave(b, 1).repeat_interleave(b, 2)
        tgt = gather_targets(real, tmap, pk, o, b)
        xb = _blocks(pred, o, nh, nw, b)
        L, Cn, P = split_terms_blocks(xb, tgt)
        mf = m.to(pred.dtype)
        per_block = (w_level * L + w_contrast * Cn + w_pattern * P).mean(-1)            # channel mean -> [F,nh,nw]
        total = total + (per_block * mf).sum() / float(Fn * nh * nw)
        with torch.no_grad():
            nm = float(mf.sum())
            acc["n"] += nm; acc["all"] += float(m.numel()); acc["raw"] += float(m0.sum()); acc["nb"] += float(m1.sum())
            if nm > 0:
                acc["L"] += float((L.mean(-1) * mf).sum()); acc["C"] += float((Cn.mean(-1) * mf).sum())
                acc["P"] += float((P.mean(-1) * mf).sum()); acc["corr"] += float((cr * mf).sum())
                pm = pk[m]
                acc["edge"] += float(((pm[:, 0].abs() == rt) | (pm[:, 1].abs() == ry) | (pm[:, 2].abs() == rx)).sum())
                acc["adt"] += float(pm[:, 0].abs().sum()); acc["ady"] += float(pm[:, 1].abs().sum())
                acc["adx"] += float(pm[:, 2].abs().sum()); acc["zero"] += float((pm == 0).all(-1).sum())
                acc["sdt"] += float(pm[:, 0].sum()); acc["sdy"] += float(pm[:, 1].sum()); acc["sdx"] += float(pm[:, 2].sum())
                xm, ym = xb.detach()[m], tgt[m]                                          # [n,C,b,b]
                acc["sx"] += float(xm.var((-1, -2), unbiased=False).sqrt().mean(-1).sum())
                acc["sy"] += float(ym.var((-1, -2), unbiased=False).sqrt().mean(-1).sum())
                step = lambda z: ((z[..., 1:, :] - z[..., :-1, :]) ** 2).mean((-1, -2, -3)) + \
                                 ((z[..., :, 1:] - z[..., :, :-1]) ** 2).mean((-1, -2, -3))
                acc["dg"] += float(step(xm).sum()); acc["dr"] += float(step(ym).sum())
    loss = total / float(len(grids))
    n = max(acc["n"], 1.0)
    logs = {
        "stat/bm_matched": acc["n"] / max(acc["all"], 1.0),            # share of blocks that carry loss
        "stat/bm_pass_corr": acc["raw"] / max(acc["all"], 1.0),        # corr >= tau alone
        "stat/bm_pass_neigh": acc["nb"] / max(acc["all"], 1.0),        # + neighbour rule (before grid conflicts)
        "stat/bm_edge": acc["edge"] / n,                                # matched picks on the window edge
        "stat/bm_zero_offset": acc["zero"] / n,
        "stat/bm_abs_dt": acc["adt"] / n, "stat/bm_abs_dy": acc["ady"] / n, "stat/bm_abs_dx": acc["adx"] / n,
        # signed means: dt < 0 = the generated content matches EARLIER real frames (the rollout lags the ride)
        "stat/bm_dt": acc["sdt"] / n, "stat/bm_dy": acc["sdy"] / n, "stat/bm_dx": acc["sdx"] / n,
        "stat/bm_has_cand": n_has / max(acc["all"], 1.0),              # blocks with at least one valid candidate
        "stat/bm_corr": acc["corr"] / n,
        "stat/bm_level": acc["L"] / n, "stat/bm_contrast": acc["C"] / n, "stat/bm_pattern": acc["P"] / n,
        "stat/bm_contrast_ratio": acc["sx"] / max(acc["sy"], 1e-12),   # generated / real spread on matched blocks
        "stat/bm_detail_ratio": (acc["dg"] / max(acc["dr"], 1e-12)) ** 0.5,   # generated / real cell-to-cell step (RMS)
        "stat/bm_any": 1.0 if acc["n"] > 0 else 0.0,
    }
    if return_cell_mask:
        return loss, logs, cell_matched
    return loss, logs


@torch.no_grad()
def track_consensus(
    gen: torch.Tensor, real: torch.Tensor, t0: int, *, d0: int = 0, rt_track: int = 10, min_blocks: int = 1,
    chunk: int = 3, ry: int = 6, rx: int = 6, lam: float = 0.02, block: int = 8, tau: float = 0.41,
    min_neighbours: int = 2, neighbour_tol: int = 1, real_ok: Optional[torch.Tensor] = None,
    var_floor: float = 1e-3, monotone: bool = False,
) -> Tuple[list, list, list]:
    """Track the rollout's time offset against the ride, chunk by chunk (docstring item 5).

    gen [F,C,H,W] (detached; F a multiple of ``chunk``), frame f nominally at index ``t0 + f`` of real [T,C,H,W].
    Returns (offsets, locked, counts), one entry per chunk: the consensus offset in latent steps (negative = the
    rollout shows EARLIER real frames, i.e. lags), whether this chunk locked, and the number of gate-passing blocks
    (grid (0,0), all frames of the chunk) at the chosen offset.
    """
    if int(gen.shape[0]) % int(chunk) != 0:
        raise RuntimeError(f"track_consensus: {int(gen.shape[0])} frames is not a multiple of chunk={chunk}")
    T = int(real.shape[0])
    dev = gen.device
    D = int(d0)
    offs, locks, cnts = [], [], []
    # monotone (user 2026-12-18, "never backwards"): the real start of a chunk may stay on the previous chunk's real
    # start or move forward by at most two chunks' worth of real frames -> offsets D-chunk .. D+chunk only.
    _lo, _hi = (int(chunk), int(chunk)) if monotone else (int(rt_track), int(rt_track))
    for a in range(0, int(gen.shape[0]), int(chunk)):
        g = gen[a:a + chunk]
        n = int(g.shape[0])
        base = int(t0) + a + torch.arange(n, device=dev)
        best_c, best_n = D, -1
        for c in sorted(range(D - _lo, D + _hi + 1), key=lambda c_: (abs(c_ - D), c_)):
            lo = int(t0) + a + c
            if lo < 0 or lo + n > T:
                continue
            if real_ok is not None and not bool(real_ok[lo:lo + n].any()):
                continue
            cr, pk, has = block_search(g, real, base + c, ry=ry, rx=rx, rt=0, offset=(0, 0), lam=lam, block=block,
                                       real_ok=real_ok, frames_per_call=n, var_floor=var_floor)
            m0 = has & (cr >= tau)
            m = m0 & (neighbour_count(pk, m0, neighbour_tol) >= int(min_neighbours)) if min_neighbours > 0 else m0
            cnt = int(m.sum())
            if cnt > best_n:                                   # strict: ties stay with the offset nearest the previous one
                best_n, best_c = cnt, c
        locked = best_n >= int(min_blocks)
        if locked:
            D = best_c
        offs.append(D)
        locks.append(bool(locked))
        cnts.append(max(best_n, 0))
    return offs, locks, cnts


def unmatched_stats_loss(
    pred: torch.Tensor, real_tgt: torch.Tensor, cell_matched: torch.Tensor, frame_ok: torch.Tensor, *,
    w_mean: float, w_std: float, w_tv: float, min_cells: int = 64, eps: float = 1e-6, w_m1: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Statistics loss on the cells no matched block covers (docstring item 6).

    pred [F,C,H,W] (grad), real_tgt [F,C,H,W] (the one real frame at the tracked time of each frame, stop-grad),
    cell_matched [F,H,W] bool, frame_ok [F] bool (False = no valid real frame: out of range, seed or block seam).
    Per frame: share * mean_c( w_mean (m_x-m_y)^2 + w_std (s_x-s_y)^2 + w_tv (tv_x-tv_y)^2 ), statistics over the
    unmatched cells only (TV over neighbouring pairs with both cells unmatched), share = unmatched cells / all cells.
    Frames with fewer than ``min_cells`` unmatched cells or ``frame_ok`` False contribute 0. Mean over ALL frames.
    ``w_m1`` (user 2026-12-18): the old M1 statistic on the unmatched cells, per-channel energy = mean over the
    unmatched cells of x^2 (the old whole-frame M1 was the SUM over all H*W cells; the mean makes the weight
    independent of how many cells are unmatched): + w_m1 (e_x-e_y)^2 inside the same mean over channels.
    """
    if pred.dim() != 4 or tuple(real_tgt.shape) != tuple(pred.shape):
        raise RuntimeError(f"unmatched_stats_loss: pred {tuple(pred.shape)} / real {tuple(real_tgt.shape)} must be equal [F,C,H,W]")
    Fn, C, H, W = pred.shape
    if tuple(cell_matched.shape) != (Fn, H, W) or tuple(frame_ok.shape) != (Fn,):
        raise RuntimeError(f"unmatched_stats_loss: mask {tuple(cell_matched.shape)} / frame_ok {tuple(frame_ok.shape)}")
    pred = pred.float()
    y = real_tgt.detach().float()
    u = (~cell_matched).to(pred.dtype)[:, None]                                         # [F,1,H,W]
    n = u.sum((-1, -2))                                                                  # [F,1]
    ok = frame_ok.to(torch.bool) & (n[:, 0] >= float(min_cells))
    nn_ = n.clamp_min(1.0)
    uh = u[..., :, 1:] * u[..., :, :-1]
    uv = u[..., 1:, :] * u[..., :-1, :]
    nh_, nv_ = uh.sum((-1, -2)).clamp_min(1.0), uv.sum((-1, -2)).clamp_min(1.0)

    def _stats(z):
        m = (z * u).sum((-1, -2)) / nn_                                                  # [F,C]
        zc = (z - m[..., None, None]) * u
        sd = ((zc * zc).sum((-1, -2)) / nn_ + eps).sqrt()
        th = ((z[..., :, 1:] - z[..., :, :-1]).abs() * uh).sum((-1, -2)) / nh_
        tv = ((z[..., 1:, :] - z[..., :-1, :]).abs() * uv).sum((-1, -2)) / nv_
        return m, sd, th + tv, (z * z * u).sum((-1, -2)) / nn_

    mx, sx, tx, ex = _stats(pred)
    # frames without a valid real target contribute 0 through `share`; give them a finite stand-in target so a
    # non-finite value in a masked real frame (seam / clamped index) cannot turn 0 * NaN into a NaN loss.
    y = torch.where(ok.view(-1, 1, 1, 1), y, pred.detach())
    my, sy, ty, ey = _stats(y)
    okf = ok.to(pred.dtype)
    share = (n[:, 0] / float(H * W)) * okf                                               # [F]
    lm, ls, lt = ((mx - my) ** 2).mean(-1), ((sx - sy) ** 2).mean(-1), ((tx - ty) ** 2).mean(-1)   # [F]
    le = ((ex - ey) ** 2).mean(-1)                                                       # [F] old M1 (per-channel energy)
    loss = (share * (w_mean * lm + w_std * ls + w_tv * lt + w_m1 * le)).sum() / float(Fn)
    with torch.no_grad():
        k = float(okf.sum().clamp_min(1.0))
        logs = {
            "stat/bm_unm_share": float(share.sum()) / float(Fn),          # unmatched area that carries the term
            "stat/bm_unm_frames": float(okf.sum()) / float(Fn),           # frames with a valid real target
            "stat/bm_unm_mean": float((lm * okf).sum()) / k,              # raw squared differences (unweighted)
            "stat/bm_unm_std": float((ls * okf).sum()) / k,
            "stat/bm_unm_tv": float((lt * okf).sum()) / k,
            "stat/bm_unm_m1": float((le * okf).sum()) / k,
            "stat/bm_unm_std_ratio": float(((sx / sy.clamp_min(1e-6)).mean(-1) * okf).sum()) / k,   # generated / real spread
            "stat/bm_unm_loss": float(loss.detach()),
        }
    return loss, logs
