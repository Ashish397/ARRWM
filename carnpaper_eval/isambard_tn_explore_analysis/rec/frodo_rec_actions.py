"""Recorded-motion actions for the FrodoBots panel rides (Dec-10). Per-latent actions exactly as training conditions on
them (utils.zarr_dataset: aligned chunk-grain motion.npy -> pca_raw -> tanh(P / _PCA_RAW_SCALES)), dims 0/1 = throttle/steer.
The seed's position in the ride is found by matching the bundle's 3 seed actions against chunk-grain actions near the
panel start latent; generated chunk c (>= 3) then takes the ride's action 3*c latents after that position."""
import json, sys, numpy as np, torch
from pathlib import Path
R = Path('/scratch/u6ye/as1748.u6ye/ARRWM'); sys.path.insert(0, str(R))
import utils.zarr_dataset as zd
A = '/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis'
rows = {r['context_id']: r for r in json.load(open(f'{A}/bundles/panel32_seed_bundles_isb.json'))['rows']}
src = json.load(open(sys.argv[1]))           # {cid: source_id}
B = torch.load(str(R / 'code_release/preprocessing/checkpoints/pca_basis.pt'), weights_only=False)
pm, pc = np.asarray(B['pca_mean'], np.float64), np.asarray(B['pca_comp'], np.float64)
out, info = {}, {}
for cid, sid in src.items():
    zname, s0 = sid.split(':')[0], int(sid.split(':')[1])
    zp = Path('/projects/u6ye/fbots/frodobots_encoded') / zname
    attrs = json.load(open(zp / '.zattrs'))
    nl_total = zd._motion_capped_latents(attrs, Path('/projects/u6ye/fbots/frodobots_motion')) if hasattr(zd, '_motion_capped_latents') else None
    need = s0 + 300
    nl = min(need, nl_total) if nl_total else need
    mot = zd._load_aligned_motion_for_zarr(attrs, nl, Path('/projects/u6ye/fbots/frodobots_motion'))
    P = zd._encode_motion_pca_raw(mot, pm, pc, 2)
    z = np.tanh(P / zd._PCA_RAW_SCALES[:2])                    # [nl, 2] per latent (chunk-grain repeated)
    seed = torch.load(rows[cid]['bundle'], map_location='cpu', weights_only=False)['seed_actions'].numpy()
    best = None
    for o in range(max(0, s0 - 6), s0 + 12):
        if o + 9 > len(z): break
        e = float(np.abs(z[[o, o + 3, o + 6]] - seed).sum())
        if best is None or e < best[0]: best = (e, o)
    e, o = best
    acts = [[float(z[o + 3 * c][0]), float(z[o + 3 * c][1])] for c in range(3, 83) if o + 3 * c < len(z)]
    out[cid] = acts
    info[cid] = dict(start=s0, seed_pos=o, seed_match_L1=round(e, 4), n=len(acts), seed_bundle=seed.round(3).tolist(),
                     seed_ride=np.round(z[[o, o + 3, o + 6]], 3).tolist(), thr_mean=round(float(np.mean([a[0] for a in acts])), 3))
    print(cid, info[cid], flush=True)
json.dump({'actions': out, 'info': info}, open(sys.argv[2], 'w'))
