import json, sys, numpy as np
from true_actions import ride_actions
A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"
c = json.load(open(A + "/out/evalset_dec12/candidates.json")); rows = c["rows"] if isinstance(c, dict) else c
used = {"fb-green-20240320214048", "fb-green-20240320070849", "fb-plaza-20240502103852", "fb-plaza-20240315005637",
        "fb-campus-20240320064102", "fb-residential-20240328053605", "fb-street-20240323065916", "fb-street-20240407024024"}
ev = {r["context_id"] for r in json.load(open(A + "/bundles/evalset_dec12_index.json"))["rows"]}
for r in rows:
    cid = r["context_id"]
    if not cid.startswith("fb-"):
        continue
    off = int(r["offset"])
    try:
        z = np.asarray(ride_actions(r["zarr"], off + 9 + 120))
    except Exception as e:
        print(cid, "ERR", e); continue
    f = z[off + 9:off + 9 + 120]
    tag = "USED8" if cid in used else ("evalset" if cid in ev else "extra")
    print(f"{cid:34s} {tag:8s} n={len(f):3d} thr={f[:,0].mean():+.2f} moving={(np.abs(f[:,0]) > 0.15).mean():.2f} steer={np.abs(f[:,1]).mean():.2f}")
