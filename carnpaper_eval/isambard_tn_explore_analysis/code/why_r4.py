"""Why did run 4 fail? Latent-space diagnostics on the saved 60 s eval rollouts (no decoding).
 A) collapse: are late frames of DIFFERENT rides more alike than in other runs? (pairwise cosine of pooled latent descriptors)
 B) scene keeping: similarity of each ride's late frames to its OWN real seed vs to other rides' seeds (identification rate)
 C) leak split: run1-vs-run4 drift difference on rides run 1 trained on vs unseen rides."""
import glob, json, sys
import numpy as np, torch, torch.nn.functional as F
A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"
rows = {r["context_id"]: r for r in json.load(open(f"{A}/bundles/evalset_dec12_index.json"))["rows"]}
LEAK = {'fb-green-20240319135623','fb-green-20240320070849','fb-plaza-20240502103852','fb-street-20240322202353',
        'fb-urban_other-20240502010603','fb-urban_other-20240426080313','fb-indoor-20240312072506','fb-indoor-20240312073101'}
def desc(lat):          # lat [N,16,60,104] -> per-frame pooled descriptor (16 ch x 6x10 grid), standardised per channel
    x = F.adaptive_avg_pool2d(lat.float(), (6, 10)).flatten(1)
    return x
seeds = {}
for cid, r in rows.items():
    s = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float()
    seeds[cid] = desc(s.reshape(-1, *s.shape[-3:])).mean(0)
def cos(a, b): return float(F.cosine_similarity(a[None], b[None]))
tags = sys.argv[1:]
res = {}
for tag in tags:
    late = {}; mid = {}
    for f in sorted(glob.glob(f"{A}/out/long/{tag}/*_long.pt")):
        r = torch.load(f, map_location="cpu", weights_only=False)
        c = r["committed"]; c = c.reshape(-1, *c.shape[-3:])          # [240,16,60,104]
        secs = (np.array(r["positions"]) - 2) * r["chunk_seconds"]     # per chunk
        d = desc(c).reshape(len(secs), 3, -1).mean(1)                  # per chunk
        late[r["context_id"]] = d[torch.from_numpy((secs > 30) & (secs <= 60))].mean(0)
        mid[r["context_id"]] = d[torch.from_numpy((secs > 6) & (secs <= 18))].mean(0)
    ids = sorted(late)
    def pairwise(D):
        v = torch.stack([D[i] for i in ids]); v = F.normalize(v - v.mean(0, keepdim=True) * 0, dim=1)
        S = v @ v.T; n = len(ids); return float((S.sum() - n) / (n * (n - 1)))
    def ident(D):   # fraction of rides whose late descriptor is closest to their OWN seed among all seeds
        sv = torch.stack([seeds[i] for i in ids]); ok = 0; own = []
        for k, i in enumerate(ids):
            sims = F.cosine_similarity(D[i][None], sv); ok += int(int(sims.argmax()) == k); own.append(float(sims[k]))
        return ok / len(ids), float(np.mean(own))
    real_pw = pairwise({i: seeds[i] for i in ids})
    res[tag] = (pairwise(mid), pairwise(late), *ident(mid), *ident(late))
    print(f"{tag:12s} cross-ride similarity (higher = more alike): 6-18 s {res[tag][0]:.3f}  30-60 s {res[tag][1]:.3f}  [real seeds {real_pw:.3f}]"
          f" | own-scene ID 6-18 s {res[tag][2]:.0%} (cos {res[tag][3]:.3f})  30-60 s {res[tag][4]:.0%} (cos {res[tag][5]:.3f})", flush=True)
print("DONE")
