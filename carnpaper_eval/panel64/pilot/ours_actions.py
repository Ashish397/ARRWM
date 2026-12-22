"""Write the per-chunk (throttle, steer) action file for our model from the pilot schedule (0.75 s chunks, 8 per 6-s segment).
Command -> action as in interactive/external_models/ours_panel32.py: M = 0.5 (scaled by OURS_M), diagonals M/sqrt(2), N = fitted physical null."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sched
M = float(os.environ.get("OURS_M", "0.5")); D = M / 2 ** 0.5
MS = float(os.environ.get("OURS_MS", str(M))); DS = MS / 2 ** 0.5      # steer magnitude, separately adjustable
NULL = (-0.023394260555505753, -0.0013313499512150884)
ACT = {"F": (M, 0.0), "FR": (D, DS), "R": (0.0, MS), "L": (0.0, -MS), "FL": (D, -DS), "N": NULL}
out = {c: [list(ACT[sched.cmd_at(c, k * 0.75)]) for k in range(int(sched.NSEG * 8))] for c in sys.argv[2:]}
json.dump(out, open(sys.argv[1], "w")); print("wrote", sys.argv[1], {c: len(v) for c, v in out.items()})
