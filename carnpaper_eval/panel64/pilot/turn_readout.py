"""Turn-intensity readout for the pilot: frozen CoTracker3 (offline, 10x10 grid) -> frozen PCA basis (same as the
control readout in grids/eval/fleet30s_pca.py), on frames resized to 832x480. Per 12-frame chunk the mean per-frame
point displacement is projected on the PCA basis: PC0 = throttle, PC1 = steer, in pixels per frame at 832x480.
Multiplying by the clip's frame rate gives pixels per second, comparable across models with different frame rates.
Usage: turn_readout.py <out.csv> model:context:video:ctx_frames [...]   (ctx_frames = real frames before generation starts)"""
import os, sys, csv
import numpy as np, torch, cv2, imageio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sched
DEV = "cuda"; SIZE = (832, 480); CH = 12; CT = 48
ck = torch.load("/home/ashish/ARRWM/action_query/checkpoints/ss_vae_8free.pt", map_location="cpu", weights_only=False)
mean = torch.tensor(np.asarray(ck["pca_mean"]), dtype=torch.float32, device=DEV)
compT = torch.tensor(np.asarray(ck["pca_comp"]).T, dtype=torch.float32, device=DEV)
cot = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(DEV).eval()
rows = []
for spec in sys.argv[2:]:
    model, cid, path, ctx = spec.split(":"); ctx = int(ctx)
    rd = imageio.get_reader(path); fps = float(rd.get_meta_data()["fps"])
    fr = [cv2.resize(f, SIZE) for f in rd]; rd.close()
    vid = torch.from_numpy(np.stack(fr[ctx:])).permute(0, 3, 1, 2)[None].float()
    with torch.no_grad():
        for cs in range(0, vid.shape[1] - CH + 1, CT):
            ch = vid[:, cs:cs + CT]; n = ch.shape[1] // CH
            if n == 0: continue
            ch = ch[:, :n * CH].to(DEV)
            with torch.amp.autocast(device_type="cuda"):
                tr, _ = cot(ch, grid_size=10)
            tw = tr.reshape(1, n, CH, 100, 2); mo = (tw[:, :, 1:] - tw[:, :, :-1]).mean(dim=2).squeeze(0)
            pc = ((mo.reshape(n, 200).float() - mean) @ compT)[:, :2].cpu().numpy()
            for k in range(n):
                t = (cs + k * CH + CH / 2) / fps
                rows.append(dict(model=model, context=cid, t_s=round(t, 3), cmd=sched.cmd_at(cid, t), fps=fps,
                                 pc0_px_per_frame=round(float(pc[k, 0]), 3), pc1_px_per_frame=round(float(pc[k, 1]), 3),
                                 thr_px_per_s=round(float(pc[k, 0]) * fps, 2), steer_px_per_s=round(float(pc[k, 1]) * fps, 2)))
    print(f"[readout] {model} {cid}: {len(fr)} frames at {fps} fps", flush=True)
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("wrote", sys.argv[1], len(rows))
