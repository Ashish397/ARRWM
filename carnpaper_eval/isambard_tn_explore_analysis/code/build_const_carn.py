#!/usr/bin/env python3
"""Build the CONSTANT CARN (Dec-08): the population-average per-step correction from matched 2- vs 3-real-seed-chunk
entry pairs (k2 -> k3, raw ladder endpoints, chunk positions >= 3), over the TRAIN contexts only (holdout and val
contexts excluded). Per channel: b = mean(mu_k3 - mu_k2), s = mean(logstd_k3 - logstd_k2) (averaged over the 3 frames
of the chunk, all positions, all train pairs). It is written as a global-only StatsCARN whose last layer has zero
weights and bias [s, b, dA=0], so G(x) applies  y = mu + b + exp(s) * (x - mu)  to every chunk: input-independent,
cannot overfit a ride. Also reports its held-out carn_stats_loss vs identity, and writes a graft lean checkpoint.

  python build_const_carn.py --pairs DIR --holdout ... --val-contexts ... --out G.pt [--graft-from LEAN --graft-out OUT]
"""
import argparse, os, sys
from pathlib import Path
import torch

if os.environ.get("CARN_FN_PATH"):
    import importlib.util as _ilu
    _s = _ilu.spec_from_file_location("carn_fn_private", os.environ["CARN_FN_PATH"]); _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m); StatsCARN, carn_stats_loss = _m.StatsCARN, _m.carn_stats_loss
else:
    sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
    from model.forward_noiser import StatsCARN, carn_stats_loss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True); ap.add_argument("--holdout", nargs="+", required=True)
ap.add_argument("--val-contexts", nargs="*", default=[]); ap.add_argument("--out", required=True)
ap.add_argument("--graft-from", default=None); ap.add_argument("--graft-out", default=None)
a = ap.parse_args()
hold = set(a.holdout); excl = hold | set(a.val_contexts)
dm, dls, n = torch.zeros(16, dtype=torch.float64), torch.zeros(16, dtype=torch.float64), 0
hold_pairs = []
for f in sorted(Path(a.pairs).glob("*_k3.pt")):
    g = Path(str(f)[:-6] + "_k2.pt")
    if not g.exists():
        continue
    r3 = torch.load(f, map_location="cpu", weights_only=False); r2 = torch.load(g, map_location="cpu", weights_only=False)
    assert r3["context_id"] == r2["context_id"] and r3["seed_index"] == r2["seed_index"]
    assert r3["seed_chunks"] == 3 and r2["seed_chunks"] == 2
    cid = r3["context_id"]
    p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p2 = {int(p): i for i, p in enumerate(r2["positions"])}
    for p in sorted(set(p3) & set(p2)):
        if p < 3:
            continue
        x2, x3 = r2["raw"][p2[p]].double(), r3["raw"][p3[p]].double()      # [3,16,H,W]
        if cid in hold:
            hold_pairs.append((x2.float(), x3.float()))
        elif cid not in excl:
            dm += (x3.mean((-2, -1)) - x2.mean((-2, -1))).mean(0)
            dls += 0.5 * (torch.log(x3.var((-2, -1), unbiased=False)) - torch.log(x2.var((-2, -1), unbiased=False))).mean(0)
            n += 1
dm /= n; dls /= n
print(f"[const] train pairs={n}  shift b (per channel) = {[round(v, 4) for v in dm.tolist()]}", flush=True)
print(f"[const] log-scale s (per channel) = {[round(v, 4) for v in dls.tolist()]}  (contrast x{torch.exp(dls).mean():.4f} avg)", flush=True)
G = StatsCARN(latent_channels=16)
with torch.no_grad():
    last = G.stats_mlp[-1]
    last.weight.zero_(); last.bias.zero_()
    last.bias[:16] = dls.float(); last.bias[16:32] = dm.float()
L0 = L1 = 0.0
with torch.no_grad():
    for x2, x3 in hold_pairs:
        L0 += float(carn_stats_loss(x2[None], x3[None])); L1 += float(carn_stats_loss(x2[None] + G(x2[None], None, residual=False), x3[None]))
print(f"[const] HOLDOUT n={len(hold_pairs)} carn_stats_loss identity {L0 / len(hold_pairs):.5f} -> const G {L1 / len(hold_pairs):.5f} "
      f"({100 * (1 - L1 / L0):+.1f}%)", flush=True)
torch.save({"state_dict": G.state_dict(), "meta": {"kind": "constant", "train_pairs": n, "b": dm.tolist(), "s": dls.tolist(),
            "holdout": sorted(hold), "pairs": a.pairs}}, a.out)
print(f"[const] wrote {a.out}", flush=True)
if a.graft_from and a.graft_out:
    if Path(a.graft_out).exists():
        sys.exit(f"refusing to overwrite {a.graft_out}")
    A = torch.load(a.graft_from, map_location="cpu", weights_only=False)
    A["reverse_noiser"] = {k: v.clone() for k, v in G.state_dict().items()}
    torch.save(A, a.graft_out); print(f"[const] wrote graft {a.graft_out}", flush=True)
