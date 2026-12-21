"""CPU tests for model/tn_block_match.py (2026-12-17). Run: python -m pytest tests/test_tn_block_match.py -q"""
import math
import torch
import torch.nn.functional as F
import pytest

from model.tn_block_match import (
    block_search, neighbour_count, resolve_grid_conflicts, gather_targets, split_terms_blocks, block_match_split_loss,
)

C, H, W = 4, 60, 104


def smooth(*shape, seed=0, k=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    return F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="reflect"), k, 1) * 3.0


def ref_search(gen, real, tmap, ry, rx, rt, o, lam=0.02, b=8, real_ok=None):
    """Independent one-candidate-at-a-time reference (the Dec-17 offline code)."""
    Hh, Ww = gen.shape[-2:]
    nh, nw = (Hh - o[0]) // b, (Ww - o[1]) // b
    pool = lambda x: F.avg_pool2d(x[..., o[0]:o[0] + nh * b, o[1]:o[1] + nw * b], b)
    Ea = pool(gen); va = (pool(gen * gen) - Ea ** 2).sum(1)
    best = torch.full(va.shape, -1e9); bn = torch.full(va.shape, -1.0); pick = torch.zeros(*va.shape, 3, dtype=torch.long)
    T = real.shape[0]
    for dt in range(-rt, rt + 1):
        ridx = tmap + dt; ok = (ridx >= 0) & (ridx < T)
        if real_ok is not None: ok = ok & real_ok[ridx.clamp(0, T - 1)]
        rc = real[ridx.clamp(0, T - 1)]
        for dy in range(-ry, ry + 1):
            for dx in range(-rx, rx + 1):
                s = torch.zeros_like(rc); m = torch.zeros(1, 1, Hh, Ww)
                y0, y1, x0, x1 = max(0, -dy), min(Hh, Hh - dy), max(0, -dx), min(Ww, Ww - dx)
                s[..., y0:y1, x0:x1] = rc[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]; m[..., y0:y1, x0:x1] = 1
                Eb = pool(s); vb = (pool(s * s) - Eb ** 2).sum(1)
                ncc = (pool(gen * s) - Ea * Eb).sum(1) / (va * vb + 1e-12).sqrt()
                valid = (pool(m)[0, 0] > 0.999)[None] & ok[:, None, None]
                sc = torch.where(valid, ncc - lam * (dt * dt + (dy / b) ** 2 + (dx / b) ** 2) ** 0.5, torch.full_like(ncc, -1e9))
                upd = sc > best; best = torch.where(upd, sc, best); bn = torch.where(upd, ncc, bn)
                pick[upd] = torch.tensor([dt, dy, dx])
    return bn, pick


def shifted(real, dt, dy, dx, t0, n):
    """Frames whose content at (y, x) is real[t0 + f + dt][y + dy, x + dx] (zero outside)."""
    src = real[t0 + dt:t0 + dt + n]
    out = torch.zeros_like(src)
    y0, y1, x0, x1 = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
    out[..., y0:y1, x0:x1] = src[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


@pytest.mark.parametrize("o", [(0, 0), (4, 4)])
def test_search_equals_reference(o):
    real = smooth(10, C, H, W, seed=1)
    gen = smooth(2, C, H, W, seed=2) * 0.5 + shifted(real, 1, 1, -2, 4, 2)
    tmap = torch.tensor([4, 5])
    ok = torch.ones(10, dtype=torch.bool); ok[6] = False
    n1, p1 = ref_search(gen, real, tmap, 2, 3, 2, o, real_ok=ok)
    n2, p2, has = block_search(gen, real, tmap, ry=2, rx=3, rt=2, offset=o, real_ok=ok, frames_per_call=1)
    assert has.all()
    assert (p1 == p2).all()
    assert torch.allclose(n1, n2, atol=1e-4)


def test_planted_shift_recovered_and_loss_zero_on_copy():
    real = smooth(16, C, H, W, seed=3)
    tmap = torch.arange(6, 9)
    gen = shifted(real, 2, 3, -4, 6, 3)                      # content = real 2 steps later, displaced (3, -4)
    cr, pk, has = block_search(gen, real, tmap, ry=6, rx=6, rt=6)
    inner = pk[:, 1:-1, 1:-1]
    assert (inner == torch.tensor([2, 3, -4])).all()
    assert (cr[:, 1:-1, 1:-1] > 0.999).all()
    x = gen.clone().requires_grad_(True)
    loss, logs = block_match_split_loss(x, gen, real, tmap)
    assert logs["stat/bm_matched"] > 0.6
    assert float(loss) < 1e-6
    (g,) = torch.autograd.grad(loss, x)
    assert float(g.abs().max()) < 1e-4


def test_unrelated_content_gets_no_loss_and_no_gradient():
    real = smooth(16, C, H, W, seed=4, k=3)
    gen = smooth(3, C, H, W, seed=99, k=3).requires_grad_(True)
    loss, logs = block_match_split_loss(gen, gen.detach(), real, torch.arange(6, 9), tau=0.6)
    assert logs["stat/bm_matched"] < 0.02
    if logs["stat/bm_matched"] == 0.0:
        assert float(loss) == 0.0
        (g,) = torch.autograd.grad(loss, gen, allow_unused=True)
        assert g is None or float(g.abs().sum()) == 0.0


def test_split_sums_to_mse_and_pattern_ignores_contrast():
    x = torch.randn(5, 3, 8, 8, dtype=torch.float64, requires_grad=True)
    y = torch.randn(5, 3, 8, 8, dtype=torch.float64)
    L, Cn, P = split_terms_blocks(x, y, eps=0.0)
    mse = ((x - y) ** 2).mean((-1, -2))
    assert torch.allclose(L + Cn + P, mse, atol=1e-10)
    # scaling the block's contrast leaves rho unchanged -> the pattern term has no gradient along (x - mean)
    (g,) = torch.autograd.grad(P.sum(), x)
    xc = x - x.mean((-1, -2), keepdim=True)
    assert float((g * xc).sum((-1, -2)).abs().max()) < 1e-10
    # the contrast term alone does respond to fading
    k = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    xm = y.mean((-1, -2), keepdim=True)
    faded = xm + k * (y - xm)
    L2, C2, P2 = split_terms_blocks(faded, y, eps=0.0)
    assert float(L2.abs().max()) < 1e-12 and float(P2.abs().max()) < 1e-9 and float(C2.min()) > 0
    (gk,) = torch.autograd.grad(C2.sum(), k)
    assert float(gk) < 0                                      # raising contrast back towards real lowers the loss


def test_faded_and_blurred_blocks_still_match_and_are_pulled_back():
    real = smooth(16, C, H, W, seed=5)
    tmap = torch.arange(6, 9)
    y = real[6:9]
    m = F.avg_pool2d(y, 8).repeat_interleave(8, -1).repeat_interleave(8, -2)
    m = F.pad(m, (0, 0, 0, H - m.shape[-2]), mode="replicate")
    faded = (m + 0.4 * (y - m)).clone().requires_grad_(True)
    loss, logs = block_match_split_loss(faded, faded.detach(), real, tmap)
    assert logs["stat/bm_matched"] > 0.9 and logs["stat/bm_zero_offset"] > 0.99
    assert 0.35 < logs["stat/bm_contrast_ratio"] < 0.6          # grid (0,0) blocks are faded to 0.4; grid (4,4) blocks straddle four of them
    (g,) = torch.autograd.grad(loss, faded)
    step = faded - 1.0 * g / g.abs().max() * 0.05              # a small step down the gradient
    assert float(((step - y) ** 2).mean()) < float(((faded - y) ** 2).mean())


def test_seed_and_seam_frames_are_never_picked():
    real = smooth(20, C, H, W, seed=6)
    tmap = torch.arange(8, 11)
    gen = shifted(real, -3, 0, 0, 8, 3)                       # true content sits 3 steps EARLIER (frames 5..7)
    ok = torch.ones(20, dtype=torch.bool); ok[:8] = False     # ... which are masked (seed / seam)
    cr, pk, has = block_search(gen, real, tmap, ry=2, rx=2, rt=6, real_ok=ok)
    assert ((tmap[:, None, None] + pk[..., 0]) >= 8).all()
    cr2, pk2, _ = block_search(gen, real, tmap, ry=2, rx=2, rt=6)
    assert (pk2[:, 1:-1, 1:-1, 0] == -3).all()                # without the mask the true place is found


def test_neighbour_rule_and_denominator():
    pick = torch.zeros(1, 3, 4, 3, dtype=torch.long)
    m = torch.ones(1, 3, 4, dtype=torch.bool)
    pick[0, 1, 1] = torch.tensor([3, 0, 0])                   # one block disagrees with everyone
    nb = neighbour_count(pick, m, tol=1)
    assert int(nb[0, 1, 1]) == 0
    assert int(nb[0, 0, 0]) == 2 and int(nb[0, 0, 1]) == 2 and int(nb[0, 1, 0]) == 2   # (0,1) and (1,0) lose (1,1)
    assert int(nb[0, 2, 3]) == 2 and int(nb[0, 1, 2]) == 3
    pick[0, 1, 1] = torch.tensor([1, -1, 1])                  # within tolerance -> agrees
    assert int(neighbour_count(pick, m, tol=1)[0, 1, 1]) == 4
    m[0, 0, 1] = False                                        # unmatched neighbours do not count
    assert int(neighbour_count(pick, m, tol=1)[0, 1, 1]) == 3 and int(neighbour_count(pick, m, tol=1)[0, 0, 0]) == 1
    # denominator = ALL blocks: half the frame matched -> loss is half of the matched-mean
    real = smooth(16, C, H, W, seed=7)
    tmap = torch.arange(6, 9)
    y = real[6:9]
    gen = y.clone(); gen[..., :, 52:] = smooth(3, C, H, 52, seed=123, k=3)    # right half unrelated
    gen = gen + 0.0
    gen[..., :, :52] = gen[..., :, :52] * 0.5                                  # left half faded (still matched)
    loss, logs = block_match_split_loss(gen, gen, real, tmap, tau=0.6)
    assert 0.3 < logs["stat/bm_matched"] < 0.6
    per_matched = 1.4 * logs["stat/bm_level"] + 4.1 * logs["stat/bm_contrast"] + 1.0 * logs["stat/bm_pattern"]
    # loss = mean over the two grids of (sum over matched / all blocks of that grid); the logs pool both grids
    # (91 and 84 blocks per frame), hence the loose tolerance
    assert math.isclose(float(loss), per_matched * logs["stat/bm_matched"], rel_tol=5e-3)


def test_grid_conflict_keeps_higher_correlation():
    corr = [torch.full((1, 7, 13), 0.6), torch.full((1, 7, 12), 0.9)]
    pick = [torch.zeros(1, 7, 13, 3, dtype=torch.long), torch.zeros(1, 7, 12, 3, dtype=torch.long)]
    m = [torch.ones(1, 7, 13, dtype=torch.bool), torch.ones(1, 7, 12, dtype=torch.bool)]
    pick[1][0, 2, 3] = torch.tensor([0, 0, 5])                # grid-B block (2,3) disagrees, and has higher corr
    a, b_ = resolve_grid_conflicts(corr, pick, m)
    assert b_.all()                                           # B keeps everything (it is the higher one)
    dropped = (~a[0]).nonzero().tolist()
    assert sorted(dropped) == [[2, 3], [2, 4], [3, 3], [3, 4]]   # exactly the 4 grid-A blocks overlapping B(2,3)
    corr[1][0, 2, 3] = 0.5                                    # now B is the lower one -> B's block goes, A stays
    a, b_ = resolve_grid_conflicts(corr, pick, m)
    assert a.all() and (~b_[0]).nonzero().tolist() == [[2, 3]]


def test_gather_targets_matches_manual_slice():
    real = smooth(9, C, H, W, seed=8)
    tmap = torch.tensor([4])
    pick = torch.zeros(1, 7, 12, 3, dtype=torch.long); pick[0, 3, 5] = torch.tensor([-2, 3, -1])
    t = gather_targets(real, tmap, pick, (4, 4))
    assert torch.equal(t[0, 3, 5], real[2, :, 4 + 24 + 3:4 + 24 + 3 + 8, 4 + 40 - 1:4 + 40 - 1 + 8])
    assert torch.equal(t[0, 0, 0], real[4, :, 4:12, 4:12])


def test_input_errors():
    real = smooth(8, C, H, W, seed=9)
    with pytest.raises(RuntimeError):
        block_match_split_loss(real[:2], real[:3], real, torch.arange(2))
    with pytest.raises(RuntimeError):
        block_match_split_loss(real[:2], real[:2], real, torch.arange(3))


def test_model_method_masks_seed_and_seams_and_averages_batch():
    """DMDActionForcing._block_match_tn_loss on a stand-in object: window index -> zarr index -> seam mask, seed mask."""
    import ast, types, textwrap, pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "model" / "dmd_action_forcing.py"
    tree = ast.parse(src.read_text())
    fn = next(n for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body
              if isinstance(n, ast.FunctionDef) and n.name == "_block_match_tn_loss")
    ns = {"torch": torch, "Dict": dict}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    real = smooth(40, C, H, W, seed=11)
    seed_len, chunk_lo, Fn = 9, 12, 3
    abs0 = 151 * 3 - 16                                      # window index 16,17,18 are seam latents (zarr 453,454,455)
    me = types.SimpleNamespace(
        dmd_42f_clean_match_enabled=False,
        streaming_state={"ride_latents_match": real[None], "stat_anchor_match_seed_len": seed_len,
                         "stat_anchor_match_abs0": abs0},
        tn_bm_ry=2, tn_bm_rx=2, tn_bm_rt=6, tn_bm_block=8, tn_bm_lam=0.02, tn_bm_tau=0.41,
        tn_bm_min_neighbours=2, tn_bm_neighbour_tol=1, tn_bm_w_level=1.4, tn_bm_w_contrast=4.1, tn_bm_w_pattern=1.0)
    # content of the chunk = the real frames 4 steps LATER (window 16..18 = the seam latents) -> must not be matched there
    pred = real[chunk_lo + 4:chunk_lo + 4 + Fn][None].clone().requires_grad_(True)
    loss, logs = ns["_block_match_tn_loss"](me, pred, pred.detach(), chunk_lo)
    assert logs["stat/bm_chunk_len"] == Fn and logs["stat/bm_pool_len"] == 40
    assert logs["stat/bm_zero_offset"] < 0.01 and logs["stat/bm_matched"] < 0.05     # true place is masked
    me.streaming_state["stat_anchor_match_abs0"] = 1000                               # no seam nearby -> found at dt=+4
    loss, logs = ns["_block_match_tn_loss"](me, pred, pred.detach(), chunk_lo)
    assert logs["stat/bm_matched"] > 0.6 and abs(logs["stat/bm_abs_dt"] - 4.0) < 1e-6
    # content = the SEED frames (window 6..8 < seed_len) -> never matched there
    pred2 = real[6:9][None].clone().requires_grad_(True)
    loss, logs = ns["_block_match_tn_loss"](me, pred2, pred2.detach(), chunk_lo)
    assert logs["stat/bm_matched"] < 0.05
    # batch of 2 (bf16 inputs): the loss is the mean of the two single losses
    me2 = types.SimpleNamespace(**{**vars(me), "streaming_state": {**me.streaming_state, "ride_latents_match": torch.stack([real, real]).to(torch.bfloat16)}})
    faded = (real[chunk_lo:chunk_lo + Fn] * 0.5)[None]
    both = torch.cat([faded, pred2.detach()]).to(torch.bfloat16).requires_grad_(True)
    l2, _ = ns["_block_match_tn_loss"](me2, both, both.detach(), chunk_lo)
    la, _ = ns["_block_match_tn_loss"](types.SimpleNamespace(**{**vars(me), "streaming_state": {**me.streaming_state, "ride_latents_match": real[None].to(torch.bfloat16)}}), both[:1], both[:1].detach(), chunk_lo)
    lb, _ = ns["_block_match_tn_loss"](types.SimpleNamespace(**{**vars(me), "streaming_state": {**me.streaming_state, "ride_latents_match": real[None].to(torch.bfloat16)}}), both[1:], both[1:].detach(), chunk_lo)
    assert float(la) > 0 and math.isclose(float(l2), 0.5 * (float(la) + float(lb)), rel_tol=1e-5)
    (g,) = torch.autograd.grad(l2, both)
    assert torch.isfinite(g.float()).all() and float(g.float().abs().sum()) > 0
    with pytest.raises(RuntimeError):
        ns["_block_match_tn_loss"](me, pred, pred.detach(), 5)                        # chunk inside the seed
    with pytest.raises(RuntimeError):
        ns["_block_match_tn_loss"](me, pred, pred.detach(), 39)                       # chunk past the pool


def test_grid_conflict_is_greedy_and_strict():
    corr = [torch.full((1, 7, 13), 0.5), torch.full((1, 7, 12), 0.5)]
    pick = [torch.zeros(1, 7, 13, 3, dtype=torch.long), torch.zeros(1, 7, 12, 3, dtype=torch.long)]
    m = [torch.zeros(1, 7, 13, dtype=torch.bool), torch.zeros(1, 7, 12, dtype=torch.bool)]
    # A(2,2) [0.9, pick p1]  overlaps  B(2,2) [0.8, pick p2]  overlaps  A(3,3) [0.7, pick p3]; all picks differ by ONE cell
    m[0][0, 2, 2] = True; corr[0][0, 2, 2] = 0.9; pick[0][0, 2, 2] = torch.tensor([0, 0, 1])
    m[1][0, 2, 2] = True; corr[1][0, 2, 2] = 0.8; pick[1][0, 2, 2] = torch.tensor([0, 0, 2])
    m[0][0, 3, 3] = True; corr[0][0, 3, 3] = 0.7; pick[0][0, 3, 3] = torch.tensor([0, 0, 3])
    a, b_ = resolve_grid_conflicts(corr, pick, m)
    assert bool(a[0, 2, 2]) and not bool(b_[0, 2, 2])         # a one-cell difference is a conflict; the higher corr wins
    assert bool(a[0, 3, 3])                                   # B lost, so it cannot knock out A(3,3)
    assert int(a.sum()) == 2 and int(b_.sum()) == 0
    pick[1][0, 2, 2] = torch.tensor([0, 0, 1])                # B agrees with A(2,2) -> both kept; A(3,3) now loses to B
    a, b_ = resolve_grid_conflicts(corr, pick, m)
    assert bool(a[0, 2, 2]) and bool(b_[0, 2, 2]) and not bool(a[0, 3, 3])


def test_flat_real_blocks_are_not_candidates():
    real = smooth(12, C, H, W, seed=21)
    flat = torch.tensor([2.03, 0.86, 2.34, 2.67])[:, None, None]
    real[:, :, 0:24, 40:104] = flat + 1e-4 * torch.randn(12, C, 24, 64, generator=torch.Generator().manual_seed(3))   # blown-out sky
    tmap = torch.arange(5, 8)
    gen = real[5:8].clone()
    for o in ((0, 0), (4, 4)):
        cr, pk, has = block_search(gen, real, tmap, ry=3, rx=3, rt=2, offset=o)
        assert torch.isfinite(cr).all() and float(cr.max()) <= 1.0 + 1e-6
        nh, nw = cr.shape[1:]
        t = gather_targets(real, tmap, pk, o)
        tv = t.var((-1, -2), unbiased=False).sum(-1)
        assert (tv[has] >= 1e-3).all()                        # no pick lands on a flat real block
    x = gen.clone().requires_grad_(True)
    loss, logs = block_match_split_loss(x, gen, real, tmap, ry=3, rx=3, rt=2)
    assert math.isfinite(float(loss)) and 0.5 < logs["stat/bm_has_cand"] < 1.0 and logs["stat/bm_matched"] > 0.4
    (g,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(g).all()


def test_frames_not_multiple_of_call_size_and_all_masked():
    real = smooth(14, C, H, W, seed=22)
    tmap = torch.arange(4, 9)                                  # 5 frames, 3 per call
    gen = real[4:9].clone()
    c1, p1, h1 = block_search(gen, real, tmap, ry=1, rx=1, rt=1, frames_per_call=3)
    c2, p2, h2 = block_search(gen, real, tmap, ry=1, rx=1, rt=1, frames_per_call=1)
    assert torch.equal(p1, p2) and torch.allclose(c1, c2, atol=1e-6)
    # time candidates beyond the end of the real clip are masked, not clamped into a pick
    tm_end = torch.arange(11, 14)
    c3, p3, h3 = block_search(real[11:14], real, tm_end, ry=1, rx=1, rt=3)
    assert ((tm_end[:, None, None] + p3[..., 0]) <= 13).all() and h3.all()
    ok = torch.zeros(14, dtype=torch.bool)
    x = gen.clone().requires_grad_(True)
    loss, logs = block_match_split_loss(x, gen, real, tmap, real_ok=ok)
    assert float(loss) == 0.0 and logs["stat/bm_matched"] == 0.0 and logs["stat/bm_has_cand"] == 0.0


def test_signed_offsets_show_lag():
    real = smooth(20, C, H, W, seed=23)
    tmap = torch.arange(8, 11)
    late = shifted(real, -4, 0, 0, 8, 3)                       # the rollout shows the ride 4 steps LATE
    loss, logs = block_match_split_loss(late, late, real, tmap)
    assert logs["stat/bm_matched"] > 0.6 and abs(logs["stat/bm_dt"] + 4.0) < 1e-6 and abs(logs["stat/bm_abs_dt"] - 4.0) < 1e-6
