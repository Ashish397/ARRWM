"""Tests for block-seam action alignment (utils/zarr_dataset._motion_chunk_indices)."""
import os, sys, tempfile, numpy as np, torch
sys.path.insert(0, "/home/ashish/ARRWM")
import utils.zarr_dataset as zd

ATT = {"encode_stride": 600, "video_block_size": 601, "expected_latents_per_full_block": 151,
       "action_start_sec": 5.0, "fps": 20.0}
OFF = zd._motion_chunk_offset(ATT)
ok = 0
def check(name, cond):
    global ok
    assert cond, name; ok += 1; print("PASS", name)

os.environ.pop("ARRWM_ACTION_SEAM_ALIGN", None)
N = 151 * 12 + 40
idx = zd._motion_chunk_indices(ATT, N)
k = np.arange(N)
old = OFF + k // 3
# t1 constant within each 3-latent chunk
check("t1 constant within chunks", all(len(set(idx[3*c:3*c+3])) == 1 for c in range(N // 3)))
# t2 block 0 unchanged
check("t2 block 0 identical to old", np.array_equal(idx[:150], old[:150]))
# t3 never above old (cap safe) and non-decreasing
check("t3 <= old and monotone", (idx <= old).all() and (np.diff(idx) >= 0).all())
# t4 residual vs true continuous time: chunk c true motion position = (3c+1 - b)/3 - 1/3 ... compare in latents
c = k // 3; b = (3 * c + 1) // 151
true_pos = OFF * 3 + (3 * c - b)          # continuous-time latent index of chunk start, in motion-latent units
got_pos = idx * 3
res = got_pos - true_pos
clean = np.array([(kk % 151) not in (0, 1, 2) and ((3*(kk//3)) // 151 == (3*(kk//3)+2) // 151) for kk in k])
check("t4 residual |<=1| latent (integer model; <=1.25 with the real 1-frame block overlap) on clean chunks, no growth", np.abs(res[clean]).max() <= 1)
print("   residual by block:", {int(bb): sorted(set(res[clean & (b == bb)].tolist())) for bb in range(12)})
# t5 old drift would be b latents
check("t5 old residual == b (the drift)", np.array_equal((old * 3 - true_pos)[clean], b[clean]))
# t6 env off restores old mapping exactly
os.environ["ARRWM_ACTION_SEAM_ALIGN"] = "0"
check("t6 env=0 restores old", np.array_equal(zd._motion_chunk_indices(ATT, N), old))
os.environ["ARRWM_ACTION_SEAM_ALIGN"] = "maybe"
try: zd._motion_chunk_indices(ATT, N); check("t7 bad env raises", False)
except ValueError: check("t7 bad env raises", True)
os.environ.pop("ARRWM_ACTION_SEAM_ALIGN")
# t8 bad / missing attrs raise
for bad in ({**ATT, "encode_stride": 480}, {k2: v for k2, v in ATT.items() if k2 != "video_block_size"}):
    try: zd._motion_chunk_indices(bad, N); check("t8 bad attrs raise", False)
    except ValueError: check("t8 bad attrs raise", True)
# t9 _load_aligned_motion_for_zarr + encode_z_actions_window chunk-grain == per-latent gather
tmp = tempfile.mkdtemp()
n_mchunks = OFF + N // 3 + 2
mot = np.random.RandomState(0).randn(n_mchunks, 100, 3).astype(np.float32)
mp = os.path.join(tmp, "motion.npy"); np.save(mp, mot)
zd._resolve_motion_path = lambda attrs, root: mp
cap = zd._motion_capped_latents(ATT, None)
nl = min(N, cap)
m = zd._load_aligned_motion_for_zarr(ATT, nl, None)
check("t9a per-latent rows = motion[idx]", np.array_equal(m, mot[zd._motion_chunk_indices(ATT, nl)]))
ds = object.__new__(zd.ZarrRideDataset)
ds._attrs_by_path = {"p": ATT}; ds.motion_root = None; ds._action_encoder = "pca_raw"
rs = np.random.RandomState(1)
ds._pca_mean = rs.randn(200); ds._pca_comp = rs.randn(16, 200); ds._latent_ch = 8
full = zd._encode_motion_pca_raw(m, ds._pca_mean, ds._pca_comp, 8)
sc = torch.from_numpy(zd._PCA_RAW_SCALES[:8]).float()
ref = torch.tanh(torch.from_numpy(full).float() / sc)
bad = 0
for (s, e) in [(0, nl), (3, 60), (151, 302), (300, 345), (151*5+7, 151*6+9), (nl - 40, nl)]:
    z = zd.ZarrRideDataset.encode_z_actions_window(ds, "p", nl, s, e)
    bad += int(not torch.allclose(z.float(), ref[s:e], atol=1e-5))
check("t9b encode_z_actions_window == per-latent encode (6 windows incl. deep blocks)", bad == 0)
# t10 old file's direct mapping differed at deep blocks (sanity that the change is live)
check("t10 deep-block actions changed", not np.array_equal(m[151*6:151*6+30], mot[OFF + np.arange(151*6, 151*6+30) // 3]))
print(f"{ok} checks passed")
