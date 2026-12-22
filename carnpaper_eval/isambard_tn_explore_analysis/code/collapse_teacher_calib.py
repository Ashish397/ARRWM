#!/usr/bin/env python3
"""Teacher-as-judge collapse test (Dec-08). Noise each 3-frame chunk to level t (fixed noise, the same for every chunk),
let the base Wan2.1-T2V-1.3B teacher (bidirectional, zero prompt = the DMD uncond input) predict x0, and score
  err(chunk) = ||x0_pred - x|| / ||x||  (relative denoising error).
A collapsed chunk should be one the teacher cannot explain -> high error. Reported as a ratio to the mean error on the
ride's 3 real seed chunks. Printed per chunk for the face-free rides with visual collapse onsets, plus all-ride quantiles.
  python collapse_teacher_calib.py PAIRS_DIR OUT_JSON"""
import json, os, sys, torch
from pathlib import Path
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanDiffusionWrapper  # noqa: E402
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
T = Wan = WanDiffusionWrapper(model_name="Wan2.1-T2V-1.3B", is_causal=False, timestep_shift=5.0).to("cuda", torch.bfloat16).eval()
Wan.seq_len = Wan._base_seq_len = 3 * 1560 if hasattr(Wan, "_base_seq_len") else 3 * 1560
Wan.seq_len = 3 * 1560
ctx = {"prompt_embeds": torch.zeros(1, 512, 4096, device="cuda", dtype=torch.bfloat16)}
sig, ts = Wan.scheduler.sigmas.float(), Wan.scheduler.timesteps.float()
LEVELS = [300, 500, 700]
g = torch.Generator(device="cuda").manual_seed(1234)
NOISE = torch.randn(1, 3, 16, 60, 104, device="cuda", generator=g)


@torch.no_grad()
def err(x):  # x [3,16,60,104] -> {t: rel err}
    x = x.to("cuda", torch.float32)[None]
    out = {}
    for t in LEVELS:
        i = int(torch.argmin((ts - t).abs())); s = float(sig[i])
        xt = ((1 - s) * x + s * NOISE).to(torch.bfloat16)
        tt = torch.full((1, 3), float(ts[i]), device="cuda")
        o = Wan(xt, ctx, tt)
        flow = o[0] if isinstance(o, tuple) else o
        x0 = xt.float() - s * flow.float()
        out[t] = float((x0 - x).norm() / x.norm())
    return out


onset = {"frodobots-m89": 33, "frodobots-a20": 30, "spatialvid-sample13": 21, "frodobots-m30": 36, "spatialvid-sample15": 33, "frodobots-b36": 27}
d = Path(sys.argv[1]); res = {}
for f in sorted(d.glob("*_s0_k3.pt")):
    a = torch.load(f, map_location="cpu", weights_only=False); cid = a["context_id"]
    seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float().reshape(-1, 16, 60, 104)
    base = {t: sum(err(seed[3 * c:3 * c + 3])[t] for c in range(3)) / 3 for t in LEVELS}
    per = {}
    for p, x in zip(a["positions"], a["committed"]):
        e = err(x.float().reshape(-1, 16, 60, 104)); per[int(p)] = {t: e[t] / base[t] for t in LEVELS}
    res[cid] = {"seed_err": base, "ratio": per}
    if cid in onset:
        for t in LEVELS:
            print(f"{cid:22s} onset~{onset[cid]:2d} t={t} seed {base[t]:.3f} | " +
                  " ".join(f"c{p}:{per[p][t]:.2f}" for p in sorted(per) if p % 3 == 0), flush=True)
    else:
        print(f"[done] {cid}", flush=True)
Path(sys.argv[2]).write_text(json.dumps(res))
print("all 32 rides, ratio median / p90 by chunk:")
for t in LEVELS:
    line = []
    for c in range(3, 43, 3):
        v = torch.tensor([r["ratio"][c][t] for r in res.values() if c in r["ratio"]])
        if len(v):
            line.append(f"c{c}:{v.median():.2f}/{torch.quantile(v, 0.9):.2f}")
    print(f" t={t}: " + " ".join(line), flush=True)
