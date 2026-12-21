"""Drift/contrast table for the CARN commit ablation (8 rollouts)."""
import json
from pathlib import Path

import numpy as np

OUT = Path("/home/ashish/ARRWM/interactive/carn_ablation_out")
ARMS = ["base_carnON", "nocommit_carnOFF"]
SEEDS = ["a00", "b40", "m33", "u37"]
rows = {(r["seed"], r["arm"]): r for r in json.loads((OUT / "all_metrics.json").read_text())}

W = 60  # frames in the early / late windows (~3.75 s at 16 fps)


def stats(r):
    std = np.array([m["std"] for m in r["per_frame"]])
    grad = np.array([m["grad"] for m in r["per_frame"]])
    ls = np.array(r["lat_std"][-len(r["per_frame"]) // 12:]) if r["lat_std"] else np.array([np.nan])
    return dict(
        std_early=std[:W].mean(), std_late=std[-W:].mean(),
        std_ret=std[-W:].mean() / std[:W].mean() * 100,
        grad_early=grad[:W].mean(), grad_late=grad[-W:].mean(),
        grad_ret=grad[-W:].mean() / grad[:W].mean() * 100,
        std_min=std.min(), lat_std_late=float(np.mean(r["lat_std"][-12:])),
        lat_std_early=float(np.mean(r["lat_std"][:12])),
        std_traj=std, grad_traj=grad)


print("CARN COMMIT ABLATION — 4 E1 video seeds x 2 checkpoints, 10 horizons (60 chunks, 720 gen frames)")
print("A = recovery_base step1000, CARN inference ON (as shipped)")
print("B = no_commit j6186525 step1000, CARN inference OFF (matches its training)")
print()
print("Pixel CONTRAST (per-frame grey std) and DETAIL (mean |gradient|).")
print("'ret' = late window / early window, %.  <100% = washout.")
print()
hdr = f"{'seed':<6}{'arm':<18}{'std_early':>10}{'std_late':>10}{'std_ret%':>10}" \
      f"{'grad_early':>11}{'grad_late':>10}{'grad_ret%':>10}{'latstd_e':>9}{'latstd_l':>9}"
print(hdr)
print("-" * len(hdr))
agg = {a: [] for a in ARMS}
for s in SEEDS:
    for a in ARMS:
        r = rows.get((s, a))
        if r is None:
            print(f"{s:<6}{a:<18}  MISSING")
            continue
        st = stats(r)
        agg[a].append(st)
        print(f"{s:<6}{a:<18}{st['std_early']:>10.2f}{st['std_late']:>10.2f}"
              f"{st['std_ret']:>10.1f}{st['grad_early']:>11.3f}{st['grad_late']:>10.3f}"
              f"{st['grad_ret']:>10.1f}{st['lat_std_early']:>9.3f}{st['lat_std_late']:>9.3f}")
    print()

print("-" * len(hdr))
for a in ARMS:
    if not agg[a]:
        continue
    m = lambda k: np.mean([x[k] for x in agg[a]])
    print(f"{'MEAN':<6}{a:<18}{m('std_early'):>10.2f}{m('std_late'):>10.2f}"
          f"{m('std_ret'):>10.1f}{m('grad_early'):>11.3f}{m('grad_late'):>10.3f}"
          f"{m('grad_ret'):>10.1f}{m('lat_std_early'):>9.3f}{m('lat_std_late'):>9.3f}")

print("\n\nPER-SEED DELTA (A - B), positive = CARN-commit arm retains more")
print(f"{'seed':<6}{'d std_ret%':>12}{'d grad_ret%':>13}{'d std_late':>12}{'d latstd_late':>15}")
ds, dg = [], []
for s in SEEDS:
    ra, rb = rows.get((s, ARMS[0])), rows.get((s, ARMS[1]))
    if not ra or not rb:
        continue
    sa, sb = stats(ra), stats(rb)
    ds.append(sa['std_ret'] - sb['std_ret'])
    dg.append(sa['grad_ret'] - sb['grad_ret'])
    print(f"{s:<6}{ds[-1]:>12.1f}{dg[-1]:>13.1f}"
          f"{sa['std_late'] - sb['std_late']:>12.2f}"
          f"{sa['lat_std_late'] - sb['lat_std_late']:>15.3f}")
if ds:
    print(f"{'MEAN':<6}{np.mean(ds):>12.1f}{np.mean(dg):>13.1f}")
    print(f"\nsign test on std_ret: {sum(1 for x in ds if x > 0)}/{len(ds)} seeds favour A")
    print(f"sign test on grad_ret: {sum(1 for x in dg if x > 0)}/{len(dg)} seeds favour A")

print("\n\nCONTRAST TRAJECTORY (grey std, mean over seeds, per 60-frame block)")
print(f"{'block(s)':<12}" + "".join(f"{a:>20}" for a in ARMS))
nb = min(len(x['std_traj']) for a in ARMS for x in agg[a]) // W
for b in range(nb):
    line = f"{b * W / 16:>5.1f}-{(b + 1) * W / 16:<6.1f}"
    for a in ARMS:
        v = np.mean([x['std_traj'][b * W:(b + 1) * W].mean() for x in agg[a]])
        line += f"{v:>20.2f}"
    print(line)
