"""PER-CHUNK action following (Dec-10, user: "measure the action per chunk ... it breaks down as it goes on"). Same decode,
flow and affine fit as action_follow.py, but one reading per generated 0.75 s chunk (pairs every 0.125 s inside the chunk),
with the commanded action, the chunk index in the rollout and the chunk position inside its segment (0 = first chunk
after the command changed). Original docstring: Action following on random-segment eval rollouts (Dec-10, user: "test action following"). Decodes each rollout's
committed latents (same cached sequential Wan VAE decode as multi_video.py), then per 4-chunk segment, skipping the
segment's first chunk (reaction lag), fits the flow_checker affine model (Farneback flow at 416 px width, pairs every
0.125 s, Huber IRLS): divergence (> 0 forward), yaw = -shift (> 0 right). A segment PASSES if the sign of divergence
matches the commanded throttle sign (when throttle is commanded) and the sign of yaw matches the commanded steer sign
(when steer is commanded) -- the paper's per-axis sign rule. Usage: action_follow.py OUT.csv GPU_INDEX NGPU TAG [TAG ...]"""
import json, os, sys, cv2, numpy as np, torch
from pathlib import Path
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/scratch/u6ye/as1748.u6ye/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper
A = Path('/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis')
out, gi, ng, tags = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path(os.environ.get("ARRWM_WAN")); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
M = 0.5; D = M / 2 ** 0.5
CMD = {(M, 0.0): "F", (D, D): "FR", (0.0, M): "R", (-D, D): "BR", (-M, 0.0): "B", (-D, -D): "BL", (0.0, -M): "L", (D, -D): "FL"}
def name(a): return min(CMD, key=lambda k: abs(k[0] - a[0]) + abs(k[1] - a[1]))
def affine_fit(flow, step=8, iters=5):
    h, w = flow.shape[:2]; ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]; m = 2 * step
    keep = (xs > m) & (xs < w - m) & (ys > m) & (ys < h - m); xs, ys = xs[keep], ys[keep]; s = w / 2.0
    xn, yn = (xs - w / 2.0) / s, (ys - h / 2.0) / s; u, v = flow[ys, xs, 0] / s, flow[ys, xs, 1] / s
    Am = np.c_[np.ones_like(xn), xn, yn]; wt = np.ones_like(xn)
    for _ in range(iters):
        W = np.sqrt(wt)[:, None]
        pu = np.linalg.lstsq(Am * W, u * W[:, 0], rcond=None)[0]; pv = np.linalg.lstsq(Am * W, v * W[:, 0], rcond=None)[0]
        r = np.hypot(u - Am @ pu, v - Am @ pv); c = 1.345 * (np.median(r) / 0.6745 + 1e-9); wt = np.where(r <= c, 1.0, c / np.maximum(r, 1e-12))
    return pu, pv
def decode(rec):
    seed = torch.load(rows[rec["context_id"]]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
    seed = seed.reshape(-1, *seed.shape[-3:])
    lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])]).to("cuda", torch.bfloat16)
    vae.model.clear_cache(); per = []
    with torch.no_grad():
        for c in range(lat.shape[0] // 3):
            px = vae.decode_to_pixel(lat[None, 3 * c:3 * c + 3], use_cache=True)[0]
            g = ((px.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            per.append([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (416, 240), interpolation=cv2.INTER_AREA) for f in g])
    vae.model.clear_cache(); return per          # per[c] = frames of chunk c (c = 0..2 seed)
rowsout = []
jobs = [(t, f) for t in tags for f in sorted((A / 'out/long' / t).glob('*_long.pt'))]
for k, (t, f) in enumerate(jobs):
    if k % ng != gi: continue
    rec = torch.load(f, map_location='cpu', weights_only=False); seq = rec.get('action_seq')
    per = decode(rec); seg = int(rec.get('seg_len') or 4)
    if seq is None: seq = [[M, 0.0]] * (len(per) - 3)     # constant-F eval: score as F
    for c in range(3, len(per)):
        cmd = seq[c - 3] if c - 3 < len(seq) else seq[-1]; frames = per[c]
        if len(frames) < 6: continue
        div, sh = [], []
        for i in range(0, len(frames) - 2, 2):
            fl = cv2.calcOpticalFlowFarneback(frames[i], frames[i + 2], None, 0.5, 4, 21, 3, 5, 1.1, 0)
            pu, pv = affine_fit(fl); div.append((pu[1] + pv[2]) / 0.125); sh.append(pu[0] / 0.125)
        d, y = float(np.mean(div)), float(-np.mean(sh))
        pt = None if abs(cmd[0]) < 1e-6 else bool(np.sign(d) == np.sign(cmd[0]))
        ps = None if abs(cmd[1]) < 1e-6 else bool(np.sign(y) == np.sign(cmd[1]))
        rowsout.append(dict(tag=t, ride=rec['context_id'], dataset=rec['dataset'], chunk=c - 3, t_s=round((c - 3) * 0.75, 2),
                            pos_in_seg=(c - 3) % seg, seg_idx=(c - 3) // seg, cmd=name(cmd), div=round(d, 4), yaw=round(y, 4),
                            pass_thr=pt, pass_steer=ps, passed=all(p for p in (pt, ps) if p is not None)))
    print(f'[afc g{gi}] {t} {rec["context_id"]} chunks {sum(1 for r in rowsout if r["tag"] == t and r["ride"] == rec["context_id"])}', flush=True)
import pandas as pd
pd.DataFrame(rowsout).to_csv(out, index=False)
