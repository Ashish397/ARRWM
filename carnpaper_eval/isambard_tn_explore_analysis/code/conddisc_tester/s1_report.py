#!/usr/bin/env python3
"""Stage 1 verdict against the thresholds fixed in TEST_PLAN.md BEFORE the run.  python s1_report.py OUT
Reads OUT/s1_results/{cond_warm,uncond_warm,cond_fresh}.json. Val = ride-disjoint training-pool rides (offsets 0-25.5 s,
the training rollout range); evalset (held-out eval rides, offsets to 60 s) is reported, not gated (except P3 fallback).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

out = Path(sys.argv[1]) / "s1_results"
R = {v: json.load(open(out / f"{v}.json")) for v in ("cond_warm", "uncond_warm", "cond_fresh") if (out / f"{v}.json").exists()}
U_S2, U_FULL = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("200", "1000")       # 200 D updates = 40 G steps = the Stage-2 horizon; 1000 = a full 1000-step run
verdict = {}


def ev(v, u, split="val"):
    return R[v]["evals"][u][split]


def blocks(v, u, split="val"):
    return ev(v, u, split)["blocks"]


def line(name, ok, txt):
    verdict[name] = bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {txt}")


print("== Stage 1 verdict (pre-registered thresholds) ==")
# P1 the conditional D uses the context and generalises to unseen rides
cw = ev("cond_warm", U_S2)["acc_cross"]
p1a = all(cw[b][0] >= 0.75 for b in cw)
line("P1a acc_cross(cond_warm, 200 upd) >= 0.75 in every val block", p1a, " ".join(f"{b}:{cw[b][0]:.3f}" for b in cw))
cf = ev("cond_warm", U_FULL)["acc_cross"]
fx = ev("cond_warm", U_FULL)["fix_cross"]
p1b = all(cf[b][0] >= 0.85 and cf[b][0] >= fx[b][0] - 0.05 for b in cf)
line("P1b acc_cross(cond_warm, 1000) >= 0.85 and >= fixed-feature acc - 0.05", p1b,
     " ".join(f"{b}:{cf[b][0]:.3f}(fixed {fx[b][0]:.3f})" for b in cf))
wi = ev("cond_warm", U_FULL)["acc_within"]
p1c = np.mean([wi[b][0] for b in wi]) >= 0.60
line("P1c acc_within(cond_warm, 1000) mean over blocks >= 0.60", p1c, " ".join(f"{b}:{wi[b][0]:.3f}" for b in wi))
if "cond_fresh" in R:
    ff = ev("cond_fresh", U_FULL)["acc_cross"]
    line("P1d acc_cross(cond_fresh, 1000) >= 0.85 in every block (run-1e from-scratch D)",
         all(ff[b][0] >= 0.85 for b in ff), " ".join(f"{b}:{ff[b][0]:.3f}" for b in ff))
# P2 the generator-facing preference: own-scene content beats other-scene content under the own context
for u in (U_S2, U_FULL):
    pc, pu = ev("cond_warm", u)["raw"]["pref"]["all"], ev("uncond_warm", u)["raw"]["pref"]["all"]
    assert len(pc) == len(pu)
    for g in ("green", "built", "residential"):
        xc = [v for gg, v in pc if gg == g]
        xu = [v for gg, v in pu if gg == g]
        if not xc:
            continue
        m, lo, hi = C.boot_ci(xc)
        d = C.boot_ci(np.array(xc) - np.array(xu))
        if g == "green":
            line(f"P2 green ctx, {u} upd: Pref_cond >= 0.65 (CI lo > 0.5) and Pref_cond - Pref_uncond >= +0.15 (CI lo > 0)",
                 m >= 0.65 and lo > 0.5 and d[0] >= 0.15 and d[1] > 0,
                 f"Pref_cond {C.fmt(m, lo, hi)} | Pref_uncond {np.mean(xu):.3f} | diff {C.fmt(*d)} (rides {len(xc)})")
        else:
            line(f"P2 {g} ctx, {u} upd: Pref_cond >= 0.55", m >= 0.55,
                 f"Pref_cond {C.fmt(m, lo, hi)} | Pref_uncond {np.mean(xu):.3f} | diff {C.fmt(*d)} (rides {len(xc)})")
# P3 drifted fakes (CLIP group != seed group) get a lower conditional score than faithful fakes of the same ride
for split in ("val", "evalset"):
    kc = ev("cond_warm", U_FULL, split)["raw"]["auc_keep"].get("all", [])
    ku = ev("uncond_warm", U_FULL, split)["raw"]["auc_keep"].get("all", [])
    if len(kc) >= 8 and len(kc) == len(ku):
        m = C.boot_ci(kc)
        d = C.boot_ci(np.array(kc) - np.array(ku))
        line(f"P3 ({split}) AUC_keep(cond) >= 0.60 and minus uncond >= +0.10 (CI lo > 0)",
             m[0] >= 0.60 and d[0] >= 0.10 and d[1] > 0, f"AUC_cond {C.fmt(*m)} | diff {C.fmt(*d)} (rides {len(kc)})")
        break
    print(f"  [n/a ] P3 ({split}): only {len(kc)} rides have both kept and flipped fakes (need 8)")
else:
    verdict["P3"] = None
    print("  P3 UNTESTABLE on both splits: not gating; flagged.")
# P4 no copy incentive
cu = ev("uncond_warm", U_FULL)["raw"]["cp"]
for v in ("cond_warm", "cond_fresh"):
    if v not in R:
        continue
    cc = ev(v, U_FULL)["raw"]["cp"]
    bl = blocks(v, U_FULL)
    diffs = {b: C.boot_ci(np.array(cc[b]) - np.array(cu[b])) for b in cc}
    last = max(cc, key=int)                       # latest offset block present (15-25.5 s on real data)
    ok = all(diffs[b][0] <= 0.10 for b in diffs) and np.mean(cc[last]) <= 0.60
    line(f"P4 {v}: CP_cond - CP_uncond <= 0.10 in every block and CP_cond(last block) <= 0.60", ok,
         " ".join(f"{bl[int(b)]}: CP {np.mean(cc[b]):.3f} diff {C.fmt(*diffs[b])}" for b in diffs))
# P5 realism judgement not damaged
rc = ev("cond_warm", U_FULL)["real_gt_fake"]
ru = ev("uncond_warm", U_FULL)["real_gt_fake"]
mc, mu = np.mean([rc[b][0] for b in rc]), np.mean([ru[b][0] for b in ru])
hc = R["cond_warm"].get("train_hist", [])[-20:]
hu = R["uncond_warm"].get("train_hist", [])[-20:]
r_c = np.mean([h["r1"] + h["r2"] for h in hc]) if hc else float("nan")
r_u = np.mean([h["r1"] + h["r2"] for h in hu]) if hu else float("nan")
line("P5 realism P[D(real)>D(fake)] cond >= uncond - 0.03 and R1+R2 (last 100 upd) cond <= 2x uncond",
     mc >= mu - 0.03 and r_c <= 2 * r_u, f"real>fake cond {mc:.3f} uncond {mu:.3f} | R1+R2 cond {r_c:.4f} uncond {r_u:.4f}")
# P6 (reported, not gating) gradient direction on green-ride val fakes
for v in ("cond_warm", "uncond_warm"):
    g = ev(v, U_FULL).get("grad")
    if g:
        print(f"  [info] P6 {v}: ascent cos(dDINO, green-built) grad {C.fmt(*g['grad'][:3])} rand {C.fmt(*g['rand'][:3])}"
              f" diff {C.fmt(*g['diff'][:3])} (rides {g['grad'][3]})")
# out-of-range offsets (evalset, 30-60 s): reported
for v in ("cond_warm", "cond_fresh"):
    if v in R:
        e = ev(v, U_FULL, "evalset")
        print(f"  [info] {v} evalset acc_cross by block {e['blocks']}: " + " ".join(f"{x[0]:.3f}" for x in e["acc_cross"].values())
              + " | CP " + " ".join(f"{x[0]:.3f}" for x in e["cp"].values()))
gating = [k for k in verdict if verdict[k] is not None]
ok = all(verdict[k] for k in gating)
print(f"\nSTAGE 1 {'PASS' if ok else 'FAIL'}  (gating: {', '.join(gating)})")
json.dump(verdict, open(out / "verdict.json", "w"), indent=1)
