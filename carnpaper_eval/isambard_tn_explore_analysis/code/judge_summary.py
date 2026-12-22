import sys, torch, numpy as np, torch.nn.functional as F
from pathlib import Path
out = Path(sys.argv[1]); tags = sys.argv[2:]
real = torch.load(out / "judge_real.pt")
ids = sorted(real)
for t in tags:
    r = torch.load(out / f"judge_{t}.pt"); ii = [i for i in ids if i in r]
    d1 = np.mean([r[i][0] for i in ii]); d4 = np.mean([r[i][1] for i in ii])
    def coll(j):
        v = F.normalize(torch.stack([r[i][j] for i in ii]), dim=1); S = v @ v.T; n = len(ii); return float((S.sum() - n) / (n * (n - 1)))
    def ident(j):
        sv = F.normalize(torch.stack([real[i][j] for i in ii]), dim=1); ok = 0; own = []
        for k, i in enumerate(ii):
            s = sv @ F.normalize(r[i][j], dim=0); ok += int(int(s.argmax()) == k); own.append(float(s[k]))
        return ok / len(ii), np.mean(own)
    i2, o2 = ident(2); i3, o3 = ident(3)
    print(f"{t:12s} run4-DINO-judge {d4:+.3f} | run1-VGG-judge {d1:+.3f} | ride-to-ride similarity DINO {coll(2):.3f} VGG {coll(3):.3f}"
          f" | finds own scene (DINO) {i2:.0%} cos {o2:.3f} (VGG) {i3:.0%} cos {o3:.3f}")
