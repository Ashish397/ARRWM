#!/usr/bin/env python3
"""Training-health check for the CARN arms vs the G3 (GAN 1x) control at the same steps (Dec-08).
  python carn_health.py EXTRACTOR NAME=WANDB_DIR [NAME=WANDB_DIR ...] --ref G3=WANDB_DIR
Prints the last rows of the key metrics per run and ALERT lines for: NaN/inf; generator / critic loss or grad-norm spikes
(> 5x the run's own median); generator DMD loss or grad norm outside 3x the G3 range over the same steps; F not moving
(fn_fwd_move < 5% of fn_pair_gap after 40 logged CARN steps); F/G losses exploding (> 10x their first logged value)."""
import argparse, glob, importlib.util, math, os, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument("extractor"); ap.add_argument("runs", nargs="+"); ap.add_argument("--ref", default=None)
ap.add_argument("--last", type=int, default=4)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("ewh", a.extractor); ewh = importlib.util.module_from_spec(spec); spec.loader.exec_module(ewh)
GEN = ["gen/generator_dmd_loss", "gen/critic_loss", "gen/grad_norm", "gen/train/gan_dmd_grad_ratio", "gen/stat_anchor_total"]
CARN = ["gen/train/fn_pair_gap", "gen/train/fn_fwd_move", "gen/train/fn_pair_loss", "gen/train/fn_rev_loss", "gen/train/fn_cyc_loss",
        "gen/train/fn_tf_pairs", "gen/train/fn_tf_cutoff_zeroed", "gen/forward_noiser_grad_norm", "gen/reverse_noiser_grad_norm",
        "gen/reverse_noiser_internalize_loss", "gen/train/reverse_noiser_internalize_loss",
        "gen/train/carn_align_reject_frac", "gen/train/carn_align_residual_mean", "gen/train/carn_align_scale_mean",
        "gen/train/carn_align_shift_px_mean"]


def load(wd):
    fs = sorted(glob.glob(os.path.join(wd, "run-*.wandb")))
    if not fs:
        return []
    rows = []
    for r in ewh.rows(fs[-1]):
        if "_step" in r:
            rows.append(r)
    return rows


def series(rows, k):
    return [(r["_step"], r[k]) for r in rows if k in r and isinstance(r[k], (int, float))]


ref = load(a.ref.split("=", 1)[1]) if a.ref else []
alerts = []
for spec_ in a.runs:
    name, wd = spec_.split("=", 1)
    rows = load(wd)
    if not rows:
        print(f"== {name}: no rows yet ({wd})"); continue
    steps = [r["_step"] for r in rows]
    print(f"== {name}: {len(rows)} logged rows, wandb step {min(steps)}..{max(steps)}")
    keys = [k for k in GEN + CARN if any(k in r for r in rows)]
    for k in keys:
        s = series(rows, k)
        if not s:
            continue
        tail = ", ".join(f"{v:.4g}" for _, v in s[-a.last:])
        med = st.median(v for _, v in s)
        print(f"   {k.split('/')[-1]:32s} median {med:.4g}  last: {tail}")
        vals = [v for _, v in s]
        if any(not math.isfinite(v) for v in vals):
            alerts.append(f"{name}: NaN/inf in {k}")
        if k in ("gen/generator_dmd_loss", "gen/critic_loss", "gen/grad_norm", "gen/forward_noiser_grad_norm",
                 "gen/reverse_noiser_grad_norm") and med > 0 and len(vals) >= 6 and max(vals[-3:]) > 5 * med:
            alerts.append(f"{name}: spike in {k} (last {max(vals[-3:]):.4g} vs median {med:.4g})")
        if k in ("gen/train/fn_pair_loss", "gen/train/fn_rev_loss", "gen/train/fn_cyc_loss") and len(vals) >= 6 and vals[0] > 0 \
                and max(vals[-3:]) > 10 * vals[0]:
            alerts.append(f"{name}: {k} exploding ({max(vals[-3:]):.4g} vs first {vals[0]:.4g})")
        if ref and k in ("gen/generator_dmd_loss", "gen/grad_norm"):
            rs = [v for st_, v in series(ref, k) if min(steps) <= st_ <= max(steps)]
            if len(rs) >= 3:
                lo, hi = min(rs), max(rs)
                rv = vals[-3:]
                if max(rv) > 3 * hi or (lo > 0 and min(rv) < lo / 3):
                    alerts.append(f"{name}: {k} outside 3x the G3 range over the same steps (last {rv}, G3 {lo:.4g}..{hi:.4g})")
                print(f"   {'(G3 same steps)':32s} {k.split('/')[-1]} range {lo:.4g}..{hi:.4g}")
    mv = series(rows, "gen/train/fn_fwd_move"); gp = dict(series(rows, "gen/train/fn_pair_gap"))
    ratios = [(s_, v / gp[s_]) for s_, v in mv if gp.get(s_, 0) > 0]
    if ratios:
        print(f"   {'F move / pair gap':32s} last: " + ", ".join(f"{r:.3f}" for _, r in ratios[-a.last:]))
        if len(ratios) >= 40 and max(r for _, r in ratios[-5:]) < 0.05:
            alerts.append(f"{name}: F not moving (move/gap < 0.05 over the last 5 CARN rows)")
for al in alerts:
    print("ALERT", al)
if not alerts:
    print("OK no alerts")
