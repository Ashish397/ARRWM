#!/usr/bin/env python3
"""Offline CARN pre-training on matched 2- vs 3-real-seed-chunk rollout pairs (Dec-08, analysis / warm start).

Pairs come from gen_latents.py (same model, same frame-locked noise): k3 = rollout entered with 3 real seed chunks,
k2 = the same ride entered with 2 (one extra self-generated chunk in the history -> one extra autoregressive step of
drift). For every generated chunk position p >= 3 present in both: input r2 = k2 raw[p], target r1 = k3 raw[p]
(the ladder endpoint before any commit correction, i.e. what CARN sees at commit). G (StatsCARN, optionally spatial)
is trained to map r2 -> r1 with carn_stats_loss (per-channel mean / log-std / channel covariance, + coarse region
mean / log-std when spatial) -- the same loss and direction as the online CARN (cycle_rev_input_mode=paired_target).

Split: --holdout contexts are never used for training or model selection (the graft evaluation and the videos use
them); among the remaining contexts, seeds --val-seeds are the validation set for early stopping, the rest train.

  python train_carn_offline.py --pairs DIR --out G.pt [--grid 4x6] [--holdout c1 c2 ...] [--graft-from LEAN --graft-out OUT]
"""
import argparse, json, math, random, sys, time, os
from pathlib import Path
import torch

sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
if os.environ.get("CARN_FN_PATH"):   # private copy of model/forward_noiser.py (keeps the shared tree untouched)
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("carn_fn_private", os.environ["CARN_FN_PATH"])
    _fnm = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_fnm)
    StatsCARN, carn_stats_loss = _fnm.StatsCARN, _fnm.carn_stats_loss
else:
    from model.forward_noiser import StatsCARN, carn_stats_loss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--grid", default="4x6"); ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--holdout", nargs="*", default=[]); ap.add_argument("--val-seeds", nargs="*", type=int, default=[3])
ap.add_argument("--val-contexts", nargs="*", default=None,
                help="model selection on these whole contexts (all seeds) instead of on --val-seeds of the train contexts")
ap.add_argument("--weight-decay", type=float, default=0.0)
ap.add_argument("--iters", type=int, default=4000); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--cov-weight", type=float, default=1.0)
ap.add_argument("--spatial-weight", type=float, default=1.0); ap.add_argument("--min-pos", type=int, default=3)
ap.add_argument("--graft-from", default=None); ap.add_argument("--graft-out", default=None)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
grid = None if a.grid.lower() in ("", "none", "0") else tuple(int(v) for v in a.grid.lower().split("x"))

# ---- load pairs ----
P = Path(a.pairs)
recs = {}
for f in sorted(P.glob("*_k3.pt")):
    g = Path(str(f)[:-6] + "_k2.pt")
    if not g.exists():
        continue
    r3 = torch.load(f, map_location="cpu", weights_only=False); r2 = torch.load(g, map_location="cpu", weights_only=False)
    cid = r3["context_id"]; seed = int(r3["seed_index"]); assert int(r2["seed_index"]) == seed and r2["context_id"] == cid and r3["seed_chunks"] == 3 and r2["seed_chunks"] == 2
    p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p2 = {int(p): i for i, p in enumerate(r2["positions"])}
    for p in sorted(set(p3) & set(p2)):
        if p < a.min_pos:
            continue
        recs.setdefault((cid, seed), []).append((p, r2["raw"][p2[p]].half(), r3["raw"][p3[p]].half()))
ctxs = sorted({c for c, _ in recs})
hold = set(a.holdout)
missing = (hold | set(a.val_contexts or [])) - set(ctxs)
if hold & set(a.val_contexts or []):
    sys.exit("holdout and val contexts overlap")
if missing:
    sys.exit(f"holdout contexts not found in pairs: {sorted(missing)}")
split = {"train": [], "val": [], "hold": []}
for (cid, seed), lst in recs.items():
    if cid in hold:
        k = "hold"
    elif a.val_contexts is not None:
        k = "val" if cid in set(a.val_contexts) else "train"
    else:
        k = "val" if seed in a.val_seeds else "train"
    split[k] += lst
if not split["val"] or not split["train"]:
    sys.exit(f"empty split: train={len(split['train'])} val={len(split['val'])}")
print(f"[carn-off] contexts={len(ctxs)} holdout={len(hold)} pairs train={len(split['train'])} val={len(split['val'])} "
      f"hold={len(split['hold'])} grid={grid}", flush=True)


def stack(lst, idx):
    x = torch.stack([lst[i][1] for i in idx]).to(dev, torch.float32)   # [B,3,16,60,104] r2 (input)
    y = torch.stack([lst[i][2] for i in idx]).to(dev, torch.float32)   # r1 (target)
    return x, y


G = StatsCARN(latent_channels=16, hidden_dim=a.hidden, spatial_grid=grid).to(dev)
opt = torch.optim.AdamW(G.parameters(), lr=a.lr, weight_decay=a.weight_decay)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.iters, eta_min=a.lr * 0.05)
lossf = lambda o, t: carn_stats_loss(o, t, cov_weight=a.cov_weight, spatial_grid=grid,  # noqa: E731
                                     spatial_weight=(a.spatial_weight if grid else 0.0))


@torch.no_grad()
def evaluate(lst, model=True):
    tot, n = 0.0, 0
    parts = {"mean": 0.0, "logstd": 0.0, "region_mean": 0.0, "region_logstd": 0.0, "rel_shift": 0.0}
    for s in range(0, len(lst), 32):
        x, y = stack(lst, range(s, min(len(lst), s + 32)))
        o = x + G(x, None, residual=False) if model else x
        tot += float(lossf(o, y)) * x.shape[0]; n += x.shape[0]
        parts["mean"] += float((o.mean((-2, -1)) - y.mean((-2, -1))).abs().mean()) * x.shape[0]
        parts["logstd"] += float((o.std((-2, -1)).log() - y.std((-2, -1)).log()).abs().mean()) * x.shape[0]
        mo = torch.nn.functional.adaptive_avg_pool2d(o.flatten(0, 1), (4, 6)); my = torch.nn.functional.adaptive_avg_pool2d(y.flatten(0, 1), (4, 6))
        so = (torch.nn.functional.adaptive_avg_pool2d(o.flatten(0, 1) ** 2, (4, 6)) - mo ** 2).clamp_min(1e-8).log() * 0.5
        sy = (torch.nn.functional.adaptive_avg_pool2d(y.flatten(0, 1) ** 2, (4, 6)) - my ** 2).clamp_min(1e-8).log() * 0.5
        parts["region_mean"] += float((mo - my).abs().mean()) * x.shape[0]
        parts["region_logstd"] += float((so - sy).abs().mean()) * x.shape[0]
        parts["rel_shift"] += float((o - x).norm() / x.norm()) * x.shape[0]
    return tot / max(n, 1), {k: v / max(n, 1) for k, v in parts.items()}


base_val, _ = evaluate(split["val"], model=False)
base_hold, base_hold_parts = evaluate(split["hold"], model=False)
print(f"[carn-off] identity: val={base_val:.5f} hold={base_hold:.5f} {json.dumps({k: round(v, 4) for k, v in base_hold_parts.items()})}", flush=True)
# the identity (zero-initialised G) is the starting best: G is only kept if it beats "no correction" on val
best, best_it = base_val, 0
best_sd = {k: t.detach().cpu().clone() for k, t in G.state_dict().items()}
t0 = time.time()
tr = split["train"]
for it in range(1, a.iters + 1):
    x, y = stack(tr, random.sample(range(len(tr)), min(a.batch, len(tr))))
    L = lossf(x + G(x, None, residual=False), y)
    opt.zero_grad(set_to_none=True); L.backward(); opt.step(); sched.step()
    if it % 250 == 0 or it == a.iters:
        v, _ = evaluate(split["val"])
        if v < best:
            best, best_it = v, it
            best_sd = {k: t.detach().cpu().clone() for k, t in G.state_dict().items()}
        print(f"[carn-off] it={it} train={float(L.detach()):.5f} val={v:.5f} (identity {base_val:.5f}) best@{best_it} {time.time() - t0:.0f}s", flush=True)
G.load_state_dict(best_sd)
h, hp = evaluate(split["hold"])
print(f"[carn-off] HOLDOUT (never trained on): loss {base_hold:.5f} -> {h:.5f} ({100 * (1 - h / max(base_hold, 1e-12)):.1f}% removed)", flush=True)
for k in hp:
    print(f"[carn-off]   {k}: identity {base_hold_parts[k]:.4f} -> G {hp[k]:.4f}", flush=True)
# dose sweep on the held-out contexts: commit-style blend x + alpha * delta (no cap), alpha in 0.5 / 1 / 2
with torch.no_grad():
    for alpha in (0.5, 1.0, 2.0):
        tot, n = 0.0, 0
        for s0 in range(0, len(split["hold"]), 32):
            x, y = stack(split["hold"], range(s0, min(len(split["hold"]), s0 + 32)))
            tot += float(lossf(x + alpha * G(x, None, residual=False), y)) * x.shape[0]; n += x.shape[0]
        print(f"[carn-off]   dose alpha={alpha}: holdout loss {tot / max(n, 1):.5f} (identity {base_hold:.5f})", flush=True)
G_cpu = G.cpu()
torch.save({"state_dict": G_cpu.state_dict(), "meta": {"grid": grid, "hidden": a.hidden, "best_it": best_it, "val": best,
            "holdout": sorted(hold), "hold_loss": [base_hold, h], "pairs": str(P), "args": vars(a)}}, a.out)
print(f"[carn-off] wrote G {a.out}", flush=True)
if a.graft_from and a.graft_out:
    if Path(a.graft_out).exists():
        sys.exit(f"refusing to overwrite {a.graft_out}")
    A = torch.load(a.graft_from, map_location="cpu", weights_only=False)
    A["reverse_noiser"] = {k: v.clone() for k, v in G_cpu.state_dict().items()}
    torch.save(A, a.graft_out)
    print(f"[carn-off] wrote graft {a.graft_out} (generator {a.graft_from} + this G)", flush=True)
