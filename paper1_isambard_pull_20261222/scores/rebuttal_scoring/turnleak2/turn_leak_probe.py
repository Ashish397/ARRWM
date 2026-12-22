"""Why does the PCA readout see forward motion in fast baseline turns?

Re-reads the same rollouts with one factor changed at a time and records
(g0 throttle, g1 yaw) after the frozen PCA basis + tanh squash:
  V0  native pixels, native fps, CoTracker 48-frame chunks (the evaluation readout)
  V1  resized to 832x480 (training resolution), native fps
  V2  832x480 and resampled to 20 fps (training units)
  V3  V0 tracks, but invisible points dropped (least-squares fit of the 8 PCs on visible points)
  V4  Farneback flow sampled on the same 10x10 grid instead of CoTracker (same PCA)
  V5  CoTracker re-seeded every 12 frames instead of 48 (points have less time to leave the frame)
  sK  speed-up by frame skipping (K=2,3,4) for our rollouts: V0, V4, V5
  slow2  frame duplication (half speed) for baselines: V0
Per-window output is pooled exactly like teacher_read_video (9 segments, first dropped).
Also saves V0 tracks + visibility for drawing overlays.
Env: TL_VIDEOS (dir with <model>/<model>_rNN_DIR.mp4), TL_MODELS, TL_OUT, TL_BASIS.
"""
import os, glob
import numpy as np, torch, cv2, pandas as pd
cv2.setNumThreads(int(os.environ.get("TL_CV_THREADS", "8"))); torch.set_num_threads(4)

GRID, OUT_CHUNK, N = 10, 12, 100
SCALES = np.array([93.7, 57.7, 22.5, 21.2, 18.1, 14.5, 12.6, 10.8])
VID = os.environ["TL_VIDEOS"]; OUT = os.environ["TL_OUT"]
MODELS = os.environ["TL_MODELS"].split(",")
ck = torch.load(os.environ["TL_BASIS"], map_location="cpu", weights_only=False)
MEAN = np.asarray(ck["pca_mean"], dtype=np.float64).ravel()           # [200]
COMP = np.asarray(ck["pca_comp"], dtype=np.float64)[:8]                # [8,200]
cot = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").cuda().eval()
for p in cot.parameters():
    p.requires_grad_(False)


def read(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 16; fr = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(fr), float(fps)


def cot_windows(frames, compute_t=48):
    """Same chunking as teacher_read_video: per 12-frame window, mean per-frame delta of each grid point."""
    mo, vo, tr_all, vi_all = [], [], [], []
    vid = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().cuda()
    for cs in range(0, vid.shape[1], compute_t):
        ch = vid[:, cs:cs + compute_t]; n_out = ch.shape[1] // OUT_CHUNK
        if n_out == 0:
            continue
        ch = ch[:, :n_out * OUT_CHUNK]
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=True):
            tracks, vis = cot(ch, grid_size=GRID)
        tr = tracks[0].float().cpu().numpy(); vi = vis[0].float().cpu().numpy().reshape(tr.shape[0], N)
        tw = tr.reshape(n_out, OUT_CHUNK, N, 2); vw = vi.reshape(n_out, OUT_CHUNK, N)
        mo.append((tw[:, 1:] - tw[:, :-1]).mean(1)); vo.append(vw.mean(1))
        tr_all.append(tr); vi_all.append(vi)
    return np.concatenate(mo), np.concatenate(vo), np.concatenate(tr_all), np.concatenate(vi_all)


def grid_pts(h, w):
    """CoTracker's 10x10 query grid for an HxW frame (read off a tracked static frame pair)."""
    v = torch.zeros(1, 2, 3, h, w).cuda()
    with torch.no_grad():
        t, _ = cot(v, grid_size=GRID)
    return t[0, 0].float().cpu().numpy()


def flow_windows(frames, pts):
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    fl = []
    for a, b in zip(g[:-1], g[1:]):
        f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 5, 1.1, 0)
        xs = np.clip(pts[:, 0].round().astype(int), 0, f.shape[1] - 1)
        ys = np.clip(pts[:, 1].round().astype(int), 0, f.shape[0] - 1)
        fl.append(f[ys, xs])
    fl.append(fl[-1]); fl = np.stack(fl)                                    # [T,100,2] delta t->t+1
    n_out = len(frames) // OUT_CHUNK; out = []
    for k in range(n_out):                                                  # windows never straddle chunks in V0
        out.append(fl[k * OUT_CHUNK:k * OUT_CHUNK + OUT_CHUNK - 1].mean(0))
    return np.stack(out)


def project(m, vis=None):
    x = m.reshape(len(m), 200) - MEAN
    if vis is None:
        P = x @ COMP.T
    else:
        P = np.zeros((len(m), 8))
        for i in range(len(m)):
            keep = np.repeat(vis[i] > 0.5, 2)                               # dx,dy rows per point
            if keep.sum() < 40:
                P[i] = np.nan; continue
            P[i] = np.linalg.lstsq(COMP.T[keep], x[i, keep], rcond=None)[0]
    return np.tanh(P / SCALES)


def pool(z):
    seg = max(1, len(z) // 9)
    s = np.stack([np.nanmean(z[i * seg:i * seg + seg], 0) for i in range(9)])
    return np.nanmean(s[1:], 0)


def resample(frames, fps, target):
    t = np.arange(0, len(frames) / fps, 1.0 / target)
    return frames[np.clip((t * fps).round().astype(int), 0, len(frames) - 1)]


def main():
    rows, keep = [], {}
    pts_cache = {}
    for m in MODELS:
        for path in sorted(glob.glob(f"{VID}/{m}/*.mp4")):
            name = os.path.basename(path)[:-4]; wi, d = name.split("_")[-2:]
            fr, fps = read(path); h, w = fr.shape[1:3]

            def rec(var, z, vis=None, nwin=None):
                rows.append(dict(model=m, window=wi, dir=d, variant=var, g0=float(z[0]), g1=float(z[1]),
                                 vis=float(np.nanmean(vis)) if vis is not None else np.nan,
                                 nwin=nwin, W=w, H=h, fps=fps))
            mo, vo, tr, vi = cot_windows(fr)
            rec("V0", pool(project(mo)), vo, len(mo))
            rec("V3", pool(project(mo, vo)), vo, len(mo))
            keep[name] = dict(tr=tr.astype(np.float16), vi=vi.astype(np.float16), mo=mo.astype(np.float32),
                              vo=vo.astype(np.float16))
            if (h, w) not in pts_cache:
                pts_cache[(h, w)] = grid_pts(h, w)
            rec("V4", pool(project(flow_windows(fr, pts_cache[(h, w)]))), None, None)
            m5, v5, _, _ = cot_windows(fr, compute_t=12)
            rec("V5", pool(project(m5)), v5, len(m5))
            if (w, h) != (832, 480):
                r = np.stack([cv2.resize(f, (832, 480), interpolation=cv2.INTER_AREA) for f in fr])
                m1, v1, _, _ = cot_windows(r); rec("V1", pool(project(m1)), v1, len(m1))
            else:
                r = fr; rows.append({**rows[-4], "variant": "V1"})
            r2 = resample(r, fps, 20.0)
            m2, v2, _, _ = cot_windows(r2); rec("V2", pool(project(m2)), v2, len(m2))
            if os.environ.get("TL_EXTRA", "1") == "0":
                pass
            elif m == "ours":
                for k in (2, 3, 4):
                    s = fr[::k]
                    mk, vk, _, _ = cot_windows(s); rec(f"s{k}_V0", pool(project(mk)), vk, len(mk))
                    rec(f"s{k}_V4", pool(project(flow_windows(s, pts_cache[(h, w)]))))
                    mk5, vk5, _, _ = cot_windows(s, compute_t=12); rec(f"s{k}_V5", pool(project(mk5)), vk5, len(mk5))
            else:
                s = np.repeat(fr, 2, axis=0)
                ms, vs, _, _ = cot_windows(s); rec("slow2_V0", pool(project(ms)), vs, len(ms))
            print(m, name, flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/probe_{m}.csv", index=False)
        np.savez_compressed(f"{OUT}/tracks_{m}.npz", **{f"{k}__{kk}": vv for k, v in keep.items() for kk, vv in v.items()})
        keep = {}
    print("TL_DONE")


if __name__ == "__main__":
    main()
