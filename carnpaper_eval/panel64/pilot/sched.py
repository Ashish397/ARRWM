"""Random-command schedule for the turn-matching pilot: ten 6-s segments from {F, FL, FR, L, R, N}, fixed per context,
identical for every model. Each context gets every command at least once plus four extra turn segments."""
import hashlib, os, random
CMDS = ["F", "FL", "FR", "L", "R", "N"]
SEG_S = 6.0
NSEG = int(os.environ.get("PILOT_NSEG", "10"))

def schedule(cid):
    r = random.Random(int(hashlib.sha256(f"pilot-sched:{cid}".encode()).hexdigest()[:12], 16))
    seq = CMDS + ["L", "R", "FL", "FR"]
    for _ in range(200):                      # shuffle until no command is repeated back to back
        r.shuffle(seq)
        if all(a != b for a, b in zip(seq, seq[1:])): break
    return seq[:NSEG]

def cmd_at(cid, t_s):
    if os.environ.get("PILOT_CONST_CMD"):     # calibration rollouts: one command held from the seed
        return os.environ["PILOT_CONST_CMD"]
    s = schedule(cid)
    return s[min(len(s) - 1, max(0, int(t_s // SEG_S)))]

FWD = {"F": 1, "FL": 1, "FR": 1}
YAW = {"L": -1, "FL": -1, "R": 1, "FR": 1}     # -1 = left, +1 = right

if __name__ == "__main__":
    import sys
    for c in sys.argv[1:]: print(c, ",".join(schedule(c)))
