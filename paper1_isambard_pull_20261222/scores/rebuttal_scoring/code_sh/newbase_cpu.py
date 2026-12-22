#!/usr/bin/env python3
"""CPU instruments for NEW panel-A baselines, scored against FROZEN reference sets (nothing existing is modified).
Replicates exactly:
  static : code_release/evaluation/quality/fleet_static_inl.py  (ORB inliers, frame ctx vs ctx+round(6 fps); cv2 seek)
  reloc  : grids/eval/scene_consensus.py (submitted: max inliers vs every member of the frozen pack = 13 fleet models + 4 real refs)
           grids/eval/reloc_cal_v2.py / build_final_flags.py (v2 'c_onerep': 6 externals + ours_pca8 + real refs)
           end frame min(n-2, ctx+round(6 fps)), ORB-3000 on 640x352 gray, BF-Hamming crossCheck, RANSAC 5.0
  hf     : code_release/evaluation/quality/fleet_hf.py d_blur (Laplacian var, 832x448; base ctx+fps..+3, end window to 6 s)
Usage: newbase_cpu.py MODEL CTX VIDEO_DIR OUT_CSV [scenes...]   (model files: VIDEO_DIR/<model>_<scene>.mp4)
Env: NB_PACK (reloc_reference_pack_3000.npz)."""
import os, sys, glob
import cv2, numpy as np, pandas as pd, imageio

model, ctx, vdir, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
scenes = sys.argv[5:] or [f"r{w:02d}_{d}" for w in range(32) for d in "F FR R BR B BL L FL".split()]
PACK = np.load(os.environ.get("NB_PACK", os.path.expanduser("~/ARRWM/grids/eval/out/reloc_reference_pack_3000.npz")))
KEYS = {}
for k in PACK.files:
    s, m, _ = k.split("|"); KEYS.setdefault(s, set()).add(m)
EXT = {"astra", "matrixgame", "minwm", "worldcam", "worldplay", "yume"}; REP = "ours_pca8"
orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

def frame_at(p, i):                       # as fleet_static_inl / scene_consensus (cv2 seek)
    c = cv2.VideoCapture(p); c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = c.read(); c.release()
    return f if ok else None
def meta(p):
    c = cv2.VideoCapture(p); fps = c.get(cv2.CAP_PROP_FPS) or 16; n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.release(); return fps, n
def desc(img):
    g = cv2.cvtColor(cv2.resize(img, (640, 352)), cv2.COLOR_BGR2GRAY)
    k, d = orb.detectAndCompute(g, None)
    if d is None: return np.zeros((0, 2), np.float32), None
    return np.float32([kp.pt for kp in k]), d
def inl(p0, d0, p1, d1):
    if d0 is None or d1 is None or len(d0) < 8 or len(d1) < 8: return 0
    ms = bf.match(d0, d1)
    if len(ms) < 8: return 0
    src = np.float32([p0[m.queryIdx] for m in ms]); dst = np.float32([p1[m.trainIdx] for m in ms])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0
def lap_var(rgb):
    g = cv2.cvtColor(cv2.resize(rgb, (832, 448)), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())

rows = []
for sc in scenes:
    p = os.path.join(vdir, f"{model}_{sc}.mp4")
    if not os.path.exists(p): print("missing", p, flush=True); continue
    fps, n = meta(p)
    e = min(n - 2, ctx + int(round(6.0 * fps)))
    f0, f1 = frame_at(p, ctx), frame_at(p, e)
    r = dict(scene=sc, model=model, n=n, fps=fps, end_frame=e)
    a, b = desc(f0), desc(f1)
    r["static_inl"] = inl(*a, *b)
    # relocation vs frozen pack (exclude the model itself if it is a pack member, as scene_consensus does)
    # RANSAC inliers are asymmetric in (query, train). Primary = 'rev': frozen member as query, new model as
    # train (the new model appended last in scene_consensus member order; best match to the released
    # c_any in a 78-rollout check). 'fwd' and 'max' kept as sensitivity columns.
    mem = sorted(KEYS.get(sc, set()) - {model}); R = {}
    for m in mem:
        pm, dm = PACK[f"{sc}|{m}|pts"], PACK[f"{sc}|{m}|desc"]
        R[m] = (inl(pm, dm, *b), inl(*b, pm, dm))
    v2set = [m for m in mem if m in EXT or m == REP or m.startswith("__ref")]
    for j, tag in ((0, ""), (1, "_fwd")):
        r["c_any" + tag] = max(R[m][j] for m in mem); r["c_onerep" + tag] = max(R[m][j] for m in v2set)
    r["c_any_max"] = max(max(R[m]) for m in mem); r["c_onerep_max"] = max(max(R[m]) for m in v2set)
    r["n_members"] = len(mem)
    # HF d_blur (fleet_hf.py; frames decoded with imageio as fleet_common.frames_at)
    rd = imageio.get_reader(p)
    b0 = ctx + int(round(fps)); end6 = min(n - 1, ctx + int(round(6.0 * fps)))
    base_idx = [i for i in range(b0, b0 + 4) if i < n]; end_idx = list(range(max(ctx, end6 - 14), end6 + 1, 2))
    fr = [np.asarray(rd.get_data(i)) for i in base_idx + end_idx]; rd.close()
    base = round(np.mean([lap_var(f) for f in fr[:len(base_idx)]]), 1); end = round(np.mean([lap_var(f) for f in fr[len(base_idx):]]), 1)
    r["base_blur"], r["end_blur"], r["d_blur"] = base, end, round(end - base, 1)
    rows.append(r); print(sc, r["static_inl"], r["c_any"], r["c_onerep"], r["d_blur"], flush=True)
pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out, len(rows))
