"""Pi3X yaw readout for calibration rollouts, the paper-1 way: reuses, unchanged, rebuttal/analysis/pose/pose_run.py
(frame loading at 8 fps, Pi3X inference) and pose_decode.py (yaw = sum of atan2(dR[0,2], dR[2,2]) over 0.25-s windows,
+ right; fwd = sum of z translation in median depths). Each video is cut to its first SECONDS of generated frames so
every model is measured over the same duration.
Usage: pi3x_readout.py <out.csv> SECONDS model:context:dir:video:ctx_frames [...]     (dir in F L R FL FR)"""
import os, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/ashish/ARRWM/rebuttal/analysis/pose")
import pose_run, pose_decode

out, SEC = sys.argv[1], float(sys.argv[2])
est = pose_run.Pi3XEst(Path("/nonexistent"))        # pi3 is importable from this env; weights from the local HF cache
rows = []
for spec in sys.argv[3:]:
    model, cid, d, path, ctx = spec.split(":"); ctx = int(ctx); t1 = time.time()
    meta = dict(model=model, window=0, dir=d, path=path, ctx=ctx, f_t=pose_run.FPS_T["pi3x"])
    try:
        frames, t, fps, G = pose_run.load_frames(path, ctx, pose_run.FPS_T["pi3x"])
        n = int(round(SEC * pose_run.FPS_T["pi3x"]))              # 48 samples at 8 fps for 6 s: what paper 1 got from a 96-frame rollout; same count for every model
        if len(frames) < n: raise RuntimeError(f"video has {len(frames)} samples at 8 fps, need {n} for {SEC} s")
        frames, t = frames[:n], t[:n]
        meta.update(fps=fps, gen_frames=G, n_frames=len(frames)); meta.update(est(frames)); meta["status"] = "ok"; meta["t"] = t
    except Exception as e:
        meta["status"] = "crash"; meta["err"] = (type(e).__name__ + ": " + str(e))[:300]; torch.cuda.empty_cache()
    meta["runtime"] = time.time() - t1
    z = {k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in meta.items()}
    r = pose_decode.decode(z); r["context"] = cid; r["seconds"] = SEC; rows.append(r)
    print(f"{model} {cid} {d} {r['status']} yaw={r.get('yaw', float('nan')):+.1f} fwd={r.get('fwd', float('nan')):+.3f}", flush=True)
df = pd.DataFrame(rows)
if os.path.exists(out): df = pd.concat([pd.read_csv(out), df]).drop_duplicates(["model", "context", "dir"], keep="last")
df.to_csv(out, index=False); print("wrote", out, len(df))
