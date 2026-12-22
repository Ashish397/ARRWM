"""Run every per-frame measure on a manifest of videos, one GPU process, skipping finished ones.
manifest lines: <group> <model key> <name> <path>     outputs: m/<group>/<name>.cpu.csv, .flow.csv, _dino.npy
usage: python measure_all.py <manifest.tsv>"""
import sys, os, csv
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import frames, LEAD
from cpu_measures import measures
import gpu_measures as G
D = os.path.dirname(os.path.abspath(__file__))
for line in open(sys.argv[1]):
    if not line.strip() or line.startswith("#"): continue
    grp, key, name, path = line.split()
    o = f"{D}/m/{grp}/{name}"; os.makedirs(os.path.dirname(o), exist_ok=True)
    if not os.path.exists(o + ".cpu.csv"):
        rows = [dict(t=round(t, 3), **measures(f)) for t, f in frames(path, LEAD[key])]
        with open(o + ".cpu.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if not os.path.exists(o + "_flow.csv"):
        G.run(path, key, o, 60.0)
    print("MEASURED", grp, name, flush=True)
