#!/usr/bin/env python3
"""No-reference image quality as a collapse detector (Dec-08): decode the 3-in rollouts of the 6 rides with visual collapse
onsets (from the contact sheets) and score the middle frame of every chunk with ARNIQA (KonIQ regressor; higher = better)
and NIQE (lower = better). Prints the per-chunk series and the real-seed score for reference.
  python collapse_iqa_calib.py PAIRS_DIR"""
import json, os, sys, torch
from pathlib import Path
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402
import pyiqa
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path(os.environ["ARRWM_WAN"].rstrip("/")); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
mets = {}
for name in ("arniqa", "niqe"):
    try:
        mets[name] = pyiqa.create_metric(name, device="cuda")
        print(f"[iqa] loaded {name} (lower_better={mets[name].lower_better})", flush=True)
    except Exception as e:
        print(f"[iqa] cannot load {name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
onset = {"frodobots-m89": 33, "frodobots-a20": 30, "spatialvid-sample13": 21, "frodobots-m30": 36, "spatialvid-sample15": 33, "frodobots-b36": 27}
d = Path(sys.argv[1])
for cid, on in onset.items():
    a = torch.load(d / f"{cid}_F_s0_k3.pt", map_location="cpu", weights_only=False)
    seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float().reshape(-1, 16, 60, 104)
    lat = torch.cat([seed, a["committed"].float().reshape(-1, 16, 60, 104)]).to("cuda", torch.bfloat16)
    vae.model.clear_cache(); sc = {k: {} for k in mets}
    with torch.no_grad():
        for c in range(lat.shape[0] // 3):
            px = vae.decode_to_pixel(lat[None, 3 * c:3 * c + 3], use_cache=True)[0]
            img = ((px[px.shape[0] // 2].float().clamp(-1, 1) + 1) / 2)[None]       # [1,3,H,W] in [0,1]
            for k, m in mets.items():
                sc[k][c] = float(m(img))
    vae.model.clear_cache()
    for k in mets:
        seedv = sum(sc[k][c] for c in range(3)) / 3
        print(f"{cid:22s} onset~{on:2d} {k:6s} seed {seedv:.3f} | " + " ".join(f"c{c}:{sc[k][c]:.3f}" for c in sorted(sc[k]) if c >= 3 and c % 3 == 0), flush=True)
