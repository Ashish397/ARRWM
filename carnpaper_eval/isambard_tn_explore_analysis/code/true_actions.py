"""True per-chunk actions of the eval rides, exactly as training conditions on them (utils.zarr_dataset: aligned motion ->
pca_raw -> tanh(P / _PCA_RAW_SCALES), dims 0/1 = throttle/steer), indexed like the latents (load_latent_chunk).
check: compares the 3 seed-chunk actions at the ride offset with the bundle's seed_actions and the zarr seed latents with
the bundle seed, for shifts -3..3, so the indexing is verified before any rollout uses it."""
import json, sys
from pathlib import Path
import numpy as np, torch
R = Path('/scratch/u6ye/as1748.u6ye/ARRWM'); sys.path.insert(0, str(R))
import utils.zarr_dataset as zd
ENC = Path('/projects/u6ye/fbots/frodobots_encoded'); MOT = Path('/projects/u6ye/fbots/frodobots_motion')
_B = None


def ride_actions(zname, n_lat):
    global _B
    if _B is None:
        _B = torch.load(str(R / 'code_release/preprocessing/checkpoints/pca_basis.pt'), weights_only=False)
    pm, pc = np.asarray(_B['pca_mean'], np.float64), np.asarray(_B['pca_comp'], np.float64)
    attrs = json.load(open(ENC / zname / '.zattrs'))
    mot = zd._load_aligned_motion_for_zarr(attrs, n_lat, MOT)
    P = zd._encode_motion_pca_raw(mot, pm, pc, 2)
    return np.tanh(P / zd._PCA_RAW_SCALES[:2])          # [n_lat, 2]


if __name__ == '__main__':
    idx = json.load(open(sys.argv[1]))
    for r in idx['rows']:
        if not r.get('zarr') or r.get('offset') is None:
            continue
        off = int(r['offset']); b = torch.load(r['bundle'], map_location='cpu', weights_only=False)
        sa = np.asarray(b['seed_actions'], np.float64).reshape(-1, 2)[:3]
        try:
            z = ride_actions(r['zarr'], off + 9 + 3 * 45)
        except Exception as e:
            print(r['context_id'], 'ACTIONS FAIL', e); continue
        errs = {s: round(float(np.abs(z[[off + s, off + s + 3, off + s + 6]] - sa).sum()), 4) for s in range(-3, 4) if off + s >= 0}
        lat = zd.ZarrRideDataset.load_latent_chunk(str(ENC / r['zarr']), off, off + 9).float()
        seed = b['seed'].float().reshape(lat.shape)
        lerr = float((lat - seed).abs().max())
        thr = z[off + 9: off + 9 + 3 * 40: 3, 0]
        print(f"{r['context_id']:34s} off {off:4d} n_z {len(z)} act-err by shift {errs} | seed-lat maxdiff {lerr:.4f} | "
              f"gen thr mean {thr.mean():+.3f} frac>0.1 {np.mean(thr > 0.1):.2f} frac<-0.1 {np.mean(thr < -0.1):.2f}", flush=True)
