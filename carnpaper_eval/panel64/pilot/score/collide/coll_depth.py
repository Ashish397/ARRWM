"""Collision check, depth part. Pi3X (metric local points) on each video at 1 fps (t=0 at the first generated frame, score/common.frames),
in consecutive 6-frame chunks. Per second: median forward depth (m) of the centre box of the view (columns 1/3-2/3, rows 20-60%,
i.e. straight ahead and above most of the ground), plus the whole-frame median. Skips finished videos.
usage: coll_depth.py <out_dir> <manifest.tsv> [...]      output: <out_dir>/<group>/<name>.depth.csv (t, d_centre, d_frame)"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/ashish/ARRWM/rebuttal/analysis/pose")
import torch, numpy as np
from common import frames, LEAD
from pose_run import to_ff_tensor
from pi3.models.pi3x import Pi3X
m = Pi3X.from_pretrained("yyfz233/Pi3X").eval(); m.disable_multimodal(); m = m.cuda()
CH = 6
@torch.no_grad()
def depth(fr):
    x = to_ff_tensor(fr).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r = m(x[None])
    z = r["local_points"][0, ..., 2].float(); n, H, W = z.shape
    c = z[:, int(.2 * H):int(.6 * H), W // 3:2 * W // 3].reshape(n, -1)
    med = lambda a: torch.stack([v[v > 0].median() if (v > 0).any() else v.new_tensor(float("nan")) for v in a])
    return med(c).cpu().numpy(), med(z.reshape(n, -1)).cpu().numpy()
od = sys.argv[1]
for man in sys.argv[2:]:
    for line in open(man):
        if not line.strip() or line.startswith("#"): continue
        grp, key, name, path = line.split(); o = f"{od}/{grp}/{name}.depth.csv"
        if os.path.exists(o): continue
        os.makedirs(os.path.dirname(o), exist_ok=True); t0 = time.time()
        fr = list(frames(path, LEAD[key], fps=1.0)); rows = []
        for i in range(0, len(fr), CH):
            ch = fr[i:i + CH]
            if len(ch) < 2: ch = fr[-2:]; 
            dc, df = depth([f for _, f in ch])
            for (t, _), a, b in zip(ch, dc, df): rows.append((round(t, 2), round(float(a), 3), round(float(b), 3)))
        rows = sorted(dict((r[0], r) for r in rows).values())
        with open(o + ".tmp", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["t", "d_centre", "d_frame"]); w.writerows(rows)
        os.replace(o + ".tmp", o)
        print(f"DEPTH {grp} {name} n={len(rows)} min_centre={min(r[1] for r in rows):.2f} {time.time()-t0:.0f}s", flush=True)
