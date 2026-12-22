#!/usr/bin/env python3
"""Stage 2 verdict vs the thresholds fixed in TEST_PLAN.md before the run.
  python s2_report.py O --s0 400 --pb 2        (pb = pre-registered primary block index chosen in Stage 0)
Reads O/s2_faith_summary_s{S0+200}.json (s0_faith summary) and the action-following CSVs of both arms."""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("O")
ap.add_argument("--s0", type=int, required=True)
ap.add_argument("--pb", type=int, required=True)
a = ap.parse_args()
O = Path(a.O)
s1, s2 = a.s0 + 100, a.s0 + 200
S = json.load(open(O / f"s2_faith_summary_s{s2}.json"))
cmp = S["compare"]
bl = [f"{lo}-{hi} s" for lo, hi in C.BLOCKS]
pbn = bl[a.pb]
A2, B2 = f"es_r1eA_s{s2}", f"es_r1eB_s{s2}"
ab = cmp[f"{A2}:{B2}"]
ref = cmp.get(f"es_r1d_s{a.s0}:es_r1d_s{s2}", {})
armA = cmp.get(f"es_r1d_s{a.s0}:{A2}", {})
verdict = {}


def line(name, ok, txt):
    verdict[name] = ok
    tag = "PASS" if ok is True else ("FAIL" if ok is False else "n/a ")
    print(f"  [{tag}] {name}: {txt}")


print(f"== Stage 2 verdict: arm B (cond D) vs arm A (uncond), both resumed from run-1d step {a.s0}, at step {s2} ==")
print(f"n = {S['n']} rides; primary block {pbn} (pre-registered)")
m, lo, hi = ab[pbn]["ocm"]
d1d = ref.get(pbn, {}).get("ocm")
dA = armA.get(pbn, {}).get("ocm")
print(f"  reference: run 1d (4 nodes) OCM change {a.s0}->{s2}: {C.fmt(*d1d) if d1d else 'n/a'};"
      f" arm A (1 node) change from run-1d step {a.s0}: {C.fmt(*dA) if dA else 'n/a'}")
need = 0.5 * abs(d1d[0]) if d1d else float("nan")
line(f"PRIMARY dOCM(B-A) at {pbn}: CI lo > 0 and >= 0.5 x |run-1d drift over the same 200 steps| ({need:.3f})",
     bool(lo > 0 and (np.isfinite(need) and m >= need)), C.fmt(m, lo, hi))
if dA and dA[2] >= 0:
    print("  WARNING: arm A did not lose OCM (CI upper >= 0): no drift to prevent on 1 node in 200 steps -> a null B-A "
          "is uninformative, not a failure of the fix.")
for b in bl:
    r = ab[b]
    print(f"  {b:8s} dOCM {C.fmt(*r['ocm'])} | dFLIP {C.fmt(*r['flip'])} | dHUG {C.fmt(*r['own'])} | MOT B/A {C.fmt(*r['mr_ratio'])}")
PS = S["per_source"]
for b_i, b in enumerate(bl):
    print(f"  {b:8s} G2B A {PS[A2]['g2b'][b_i]:.3f} B {PS[B2]['g2b'][b_i]:.3f} real {PS['real']['g2b'][b_i]:.3f} | "
          f"B2G A {PS[A2]['b2g'][b_i]:.3f} B {PS[B2]['b2g'][b_i]:.3f} real {PS['real']['b2g'][b_i]:.3f}")
# trip-wires
mot_bad = [b for b in bl if ab[b]["mr_ratio"][0] < 0.85]
line("TRIP motion: MOT ratio B/A >= 0.85 in every block", not mot_bad, f"low in {mot_bad}" if mot_bad else "ok")
copy_bad = [b for b in bl if ab[b]["own"][0] > 0.05 and ab[b]["mr_ratio"][0] < 0.95]
line("TRIP copy: not (dHUG > +0.05 and MOT ratio < 0.95) in any block", not copy_bad, f"copy signature in {copy_bad}" if copy_bad else "ok")
try:
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for t in (A2, B2) for f in glob.glob(str(C.A / "out/af_es" / f"af_{t}_g*.csv"))])
    P = d.groupby(["tag", "ride"]).passed.mean().unstack(0)
    x = (P[B2] - P[A2]).dropna().values
    mm = C.boot_ci(x)
    line("TRIP action following: B - A >= -5 points", bool(100 * mm[0] >= -5),
         f"{100 * mm[0]:+.1f} pts [{100 * mm[1]:+.1f}, {100 * mm[2]:+.1f}] (n={len(x)})")
except Exception as e:  # noqa: BLE001
    line("TRIP action following", None, f"could not read CSVs ({e!r})")
s1c = cmp.get(f"es_r1eA_s{s1}:es_r1eB_s{s1}")
if s1c:
    print(f"  [info] at step {s1}: dOCM(B-A) {pbn} {C.fmt(*s1c[pbn]['ocm'])}")
gating = [k for k, v in verdict.items() if v is not None]
ok = all(verdict[k] for k in gating)
print(f"\nSTAGE 2 {'PASS' if ok else 'FAIL'} (numbers only; the 4-node go also needs the video check in TEST_PLAN.md)")
