"""Summarise turn_readout CSVs: per model and command, median over chunks of the steer and throttle readout in px/s (832x480).
The first chunk (0.75 s at 16 fps) after each command switch is dropped. Usage: turn_table.py <csv> [...]"""
import csv, sys, collections
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import sched
rows = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]
d = collections.defaultdict(list)
for r in rows:
    t = float(r["t_s"])
    if (t % sched.SEG_S) < 0.8: continue
    d[(r["model"], r["cmd"])].append((float(r["steer_px_per_s"]), float(r["thr_px_per_s"])))
models = sorted({m for m, _ in d})
print(f"{'model':<22}" + "".join(f"{c:>9}" for c in ["L", "R", "FL", "FR", "F", "N"]) + "   | turn L/R mean |  FL/FR mean | throttle F  FL/FR   n chunks")
for m in models:
    st = {c: np.median([a for a, _ in d[(m, c)]]) if d[(m, c)] else np.nan for c in sched.CMDS}
    th = {c: np.median([b for _, b in d[(m, c)]]) if d[(m, c)] else np.nan for c in sched.CMDS}
    pure = (abs(st["L"]) + abs(st["R"])) / 2; fwd = (abs(st["FL"]) + abs(st["FR"])) / 2
    print(f"{m:<22}" + "".join(f"{st[c]:>9.1f}" for c in ["L", "R", "FL", "FR", "F", "N"]) +
          f"   | {pure:>12.1f} | {fwd:>11.1f} | {th['F']:>9.1f} {(th['FL'] + th['FR']) / 2:>6.1f}   {sum(len(d[(m, c)]) for c in sched.CMDS)}")
