"""Per labelled clip: the automatic metrics over the generated chunks the 3 s clip covers (video = 33 real seed frames at
16 fps, then 12 frames per 0.75 s chunk). drift = ||mu-mu_real||/||sd_real|| (mean_dist), contrast = std_ratio,
texture = tv_ratio, each averaged over the covered chunks."""
import json, sys, numpy as np, torch
A = '/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/out/long'
TAG = {'control_s1200': 'roll1200_g3c5', 'a41_s1200': 'roll1200_cg1a41c5', 'paper_s1000': 'paper_seam0'}
key = json.load(open(sys.argv[1])); out = []; cache = {}
for r in key:
    f = f"{A}/{TAG[r['model']]}/{r['ride']}_F_s0_long.pt"
    if f not in cache:
        d = torch.load(f, map_location='cpu', weights_only=False)
        cache[f] = (((d['mean'] - d['real_mean']).norm(dim=1) / d['real_std'].norm()).numpy(),
                    (d['std'] / d['real_std']).mean(dim=1).numpy(), (d['tv'] / d['real_tv']).numpy())
    dr, ct, tx = cache[f]
    f0, f1 = r['t_s'] * 16 - 33, (r['t_s'] + 3) * 16 - 33
    c0, c1 = max(0, f0 // 12), max(0, (f1 - 1) // 12)
    sl = slice(int(c0), int(c1) + 1)
    out.append(dict(clip=r['clip'], drift=float(dr[sl].mean()), contrast=float(ct[sl].mean()), texture=float(tx[sl].mean())))
print(json.dumps(out))
