#!/usr/bin/env python3
"""Contact sheets of matched 3-real-chunk-entry vs 1-real-chunk-entry rollouts (same ride, shared noise), for checking BY EYE
where the content diverges and whether the CARN cutoff lands there (Dec-08).
Per ride: top row = 3-in, bottom row = 1-in, the middle frame of every `--every`-th chunk from 3; each column labelled with the
chunk and the coarse 3-vs-1 difference D (15x15-pooled latents, causal 3-chunk mean = the training cutoff measure); the
cutoff chunk (global minimum of D over the measured chunks, cut = the chunk after it) gets a red border, the minimum a
yellow one. Writes sheet_<ctx>_s<seed>.jpg and cut_summary.json.
  python pair_contact_sheets.py PAIRS_DIR OUT_DIR --contexts ... [--seed 0] [--every 3]
"""
import argparse, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("pairs"); ap.add_argument("out"); ap.add_argument("--contexts", nargs="+", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--every", type=int, default=3)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/")); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()


def decode_mid(rec):
    """middle decoded frame of every chunk (absolute chunk index -> HxWx3 uint8)."""
    k = int(rec["seed_chunks"])
    seed = torch.load(rows[rec["context_id"]]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
    seed = seed.reshape(-1, *seed.shape[-3:])[:3 * k]
    lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])]).to("cuda", torch.bfloat16)
    vae.model.clear_cache(); mids = {}
    with torch.no_grad():
        for c in range(lat.shape[0] // 3):
            px = vae.decode_to_pixel(lat[None, 3 * c:3 * c + 3], use_cache=True)[0]
            f = px[px.shape[0] // 2]
            mids[c] = ((f.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    vae.model.clear_cache()
    return mids


summary = {}
for cid in a.contexts:
    f3 = Path(a.pairs) / f"{cid}_F_s{a.seed}_k3.pt"; f1 = Path(a.pairs) / f"{cid}_F_s{a.seed}_k1.pt"
    if not (f3.exists() and f1.exists()):
        continue
    r3 = torch.load(f3, map_location="cpu", weights_only=False); r1 = torch.load(f1, map_location="cpu", weights_only=False)
    p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p1 = {int(p): i for i, p in enumerate(r1["positions"])}
    cs = sorted(set(p3) & set(p1))
    raw, hist, D = {}, [], {}
    for c in cs:
        x3 = r3["raw"][p3[c]].float(); x1 = r1["raw"][p1[c]].float()
        q3 = Fn.avg_pool2d(x3, 15); q1 = Fn.avg_pool2d(x1, 15)
        raw[c] = float((q3 - q1).norm() / q3.norm()); hist.append(raw[c]); D[c] = sum(hist[-3:]) / len(hist[-3:])
    cmin = min(cs, key=lambda c: D[c]); cut = cmin + 1 if cmin < cs[-1] else None
    summary[cid] = {"D": {int(c): round(D[c], 4) for c in cs}, "min_chunk": int(cmin), "cut_chunk": cut}
    m3 = decode_mid(r3); m1 = decode_mid(r1)
    cols = [c for c in cs if (c - cs[0]) % a.every == 0]
    th, tw = 120, 208; pad = 4
    sheet = np.full((2 * th + 3 * pad + 26, len(cols) * (tw + pad) + pad + 70, 3), 255, np.uint8)
    cv2.putText(sheet, "3-in", (4, pad + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(sheet, "1-in", (4, 2 * pad + th + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for j, c in enumerate(cols):
        x0 = 70 + pad + j * (tw + pad)
        for rr, mm in enumerate((m3, m1)):
            y0 = pad + rr * (th + pad)
            im = cv2.cvtColor(cv2.resize(mm[c], (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
            sheet[y0:y0 + th, x0:x0 + tw] = im
        col = None
        if cut is not None and c <= cut < c + a.every:
            col = (0, 0, 230)
        elif c <= cmin < c + a.every:
            col = (0, 200, 230)
        if col:
            cv2.rectangle(sheet, (x0 - 2, pad - 2), (x0 + tw + 1, 2 * th + 2 * pad + 1), col, 3)
        cv2.putText(sheet, f"c{c} D={D[c]:.2f}", (x0 + 2, 2 * th + 3 * pad + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / f"sheet_{cid}_s{a.seed}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[sheet] {cid} min chunk {cmin} cut {cut}", flush=True)
(out / f"cut_summary_{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}.json").write_text(json.dumps(summary, indent=1))
