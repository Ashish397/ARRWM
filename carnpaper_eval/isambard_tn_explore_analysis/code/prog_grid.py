"""Progression grid per held-out ride: rows = KL ODE start (the init, identical in every column) / run 1 / run 4,
columns = steps 200/400/600/800 (same context, same noise,
same RANDSEG commands). Decoded with utils.wan_wrapper.decode_video (FrodoBots: 6 true zarr latents as warm-up; others
self-seed x3). Each panel 416x240.  python prog_grid.py OUTDIR RIDE [RIDE...]"""
import hashlib, json, os, random, subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, os.environ["ARRWM_ROOT"])
from utils.wan_wrapper import WanVAEWrapper, decode_video
from utils.zarr_dataset import ZarrRideDataset
A = Path("/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"); out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
FF = os.environ.get("FFMPEG", "ffmpeg")
rows = {r["context_id"]: r for r in json.load(open(os.environ["ARRWM_BUNDLES"]))["rows"]}
wan = Path(os.environ["ARRWM_WAN"]); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
RUNS = [("KL ODE start", "es_init"), ("Run 1", "es_r1_s{}"), ("Run 4", "es_r4_s{}")]; STEPS = [200, 400, 600, 800]; PW, PH = 416, 240
WORD = {"F": "FORWARD", "FR": "FORWARD-RIGHT", "R": "RIGHT", "BR": "BACK-RIGHT", "B": "BACK", "BL": "BACK-LEFT", "L": "LEFT", "FL": "FORWARD-LEFT"}
def lab(img, t, x, y, sc=0.5, col=(255, 255, 255)):
    (tw, th), bl = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + bl + 1), (0, 0, 0), -1)
    cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)
for cid in sys.argv[2:]:
    r = rows[cid]; seed = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float(); seed = seed.reshape(-1, *seed.shape[-3:])
    ctx = None
    if r.get("zarr") and r.get("offset") is not None and int(r["offset"]) >= 6:
        off = int(r["offset"]); ctx = ZarrRideDataset.load_latent_chunk(f"/projects/u6ye/fbots/frodobots_encoded/{r['zarr']}", off - 6, off).float()[None].to("cuda", torch.bfloat16)
    panels = {}
    for ri, (rn, pat) in enumerate(RUNS):
        for si, st in enumerate(STEPS):
            if "{}" not in pat and si > 0:          # the init does not change with training step: reuse its rollout
                panels[(ri, si)] = panels[(ri, 0)]; continue
            rec = torch.load(A / "out/long" / pat.format(st) / f"{cid}_RANDSEG_s0_long.pt", map_location="cpu", weights_only=False)
            lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])])[None].to("cuda", torch.bfloat16)
            fr = decode_video(vae, lat, context=ctx)
            panels[(ri, si)] = np.stack([cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA) for f in fr])
            del fr
    T = min(len(v) for v in panels.values()); nseed = 4 * int(seed.shape[0])
    rr = random.Random(int(hashlib.sha256(f"randseg:{cid}:0".encode()).hexdigest()[:12], 16)); seq, prev = [], None
    while len(seq) < 64:
        k = rr.choice([m for m in WORD if m != prev]); prev = k; seq.append(WORD[k])
    G = 4; NR = len(RUNS); HH, WW = NR * PH + (NR - 1) * G + 30, 4 * PW + 3 * G
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WW}x{HH}", "-r", "16", "-i", "-",
                          "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", str(out / f"progress_{cid}.mp4")], stdin=subprocess.PIPE)
    for t in range(T):
        fr = np.full((HH, WW, 3), 255, np.uint8)
        for (ri, si), v in panels.items():
            y, x = ri * (PH + G), si * (PW + G); fr[y:y + PH, x:x + PW] = v[t]
            lab(fr, RUNS[ri][0] if "{}" not in RUNS[ri][1] else f"{RUNS[ri][0]}  step {STEPS[si]}", x + 6, y + 16)
        s = t / 16.0; bar = f"t={int(s // 60)}:{s % 60:05.2f}   " + ("real context" if t < nseed else "command  " + seq[(t - nseed) // 96])
        lab(fr, bar, 10, HH - 9, 0.6, (255, 230, 0) if t >= nseed else (255, 255, 255))
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait(); print(f"[grid] {cid} done frames {T} rc {p.returncode}", flush=True)
