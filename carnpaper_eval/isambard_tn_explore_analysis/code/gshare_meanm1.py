# TN gradient share for the MEAN+M1 0.1 run vs no TN at the same steps (both runs see identical data per step).
# share = 1 - noTN^2 / run^2 on block medians of gen_grad_norm (approximate; assumes TN is ~orthogonal to the rest).
import re, sys, statistics as st
L = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/logs/"
def load(f):
    d = {}
    for l in open(L + f, errors="ignore"):
        m = re.search(r"\] step=(\d+)/\d+ .*gen_grad_norm=([0-9.]+)", l)
        if m: d[int(m.group(1))] = float(m.group(2))
    return d
r = load(sys.argv[1]); n = load("ADP_R1d_NOTN_dec15_j9436237.log"); mo = load("ADP_R1d_MEAN05_dec16_j9494749.log")
last = max(r) if r else 0
print(f"run steps logged: {len(r)}, last step {last}")
def row(lab, lo, hi):
    ks = [k for k in r if lo <= k <= hi and k in n]
    if not ks: return
    a = st.median(r[k] for k in ks); b = st.median(n[k] for k in ks)
    mm = [mo[k] for k in ks if k in mo]; c = st.median(mm) if mm else float("nan")
    print(f"{lab:>9}  n={len(ks):2d}  run {a:5.2f}  noTN {b:5.2f}  MEAN-only {c:5.2f}  TN share ~{max(0,1-b*b/(a*a))*100:3.0f}%  clipped(>=10) {sum(r[k]>=10 for k in ks)}")
for lo in range(1, 101, 25): row(f"{lo}-{lo+24}", lo, lo + 24)
for lo in range(1, 801, 100):
    if lo <= last: row(f"{lo}-{lo+99}", lo, lo + 99)
