#!/usr/bin/env python3
"""Signature of ONE extra step of causal drift (2026-12-07). No training.

CARN pairs (gen_latents.py, paper model, same noise): k3 = 3 real seed chunks, k2 = 2 real seed chunks (chunk 2 generated with the
ride's recorded action), so k2 is "one more generated step" deep at every later chunk. Both streams are decoded with the Wan VAE.
For every frame of chunks 3..14 the k2 frame is ALIGNED to the k3 frame (ECC homography on luma, so small pose differences are
removed), the border that the warp leaves undefined is excluded, and paired statistics are computed on the common area:
  luma mean, luma std (contrast), saturation (HSV S mean), colour cast (mean a*, b* in Lab), sharpness (Laplacian variance),
  band power in 6 octaves (2-128 px), and alignment quality (post-warp NCC; frames with NCC < --min-ncc are dropped as
  "pose differs"). Output per context and pooled: signed k2-vs-k3 differences (log2 ratio for power-like stats), by chunk.
Also writes zoomed crop pairs for visual inspection.
  python drift_signature.py DIR OUTDIR ctx1 ctx2 ...      (DIR holds <ctx>_k2.pt / <ctx>_k3.pt from out/g1/view_dec07)
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/ashish/ARRWM")
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402

EDGES = [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 0.5 + 1e-9]
BAND = ["64-128px", "32-64px", "16-32px", "8-16px", "4-8px", "2-4px"]


def decode(vae, lat):
    with torch.no_grad():
        px = vae.decode_to_pixel(lat[None].to("cuda", torch.bfloat16), seed_first=True)[0].float().cpu()
    return ((px.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()   # [T,H,W,3] uint8 RGB


def bandpow(y, mask):  # y float luma HxW, mask bool HxW (valid area): fill invalid with mean, Hann, FFT
    yy = np.where(mask, y, y[mask].mean()) - y[mask].mean()
    H, W = yy.shape
    win = np.outer(np.hanning(H), np.hanning(W))
    F = np.abs(np.fft.fft2(yy * win)) ** 2
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    return np.array([F[(r >= EDGES[b]) & (r < EDGES[b + 1])].sum() for b in range(6)])


def stats(rgb, mask):
    f = rgb.astype(np.float32) / 255.0
    luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lap = cv2.Laplacian(luma, cv2.CV_32F)
    m = mask
    return dict(mean=luma[m].mean(), std=luma[m].std(), sat=hsv[..., 1][m].mean(), a=lab[..., 1][m].mean() - 128,
                b=lab[..., 2][m].mean() - 128, lapvar=lap[m].var(), bands=bandpow(luma, m))


def align(ref, mov):
    """ECC homography of mov onto ref (luma, half resolution for speed). Returns warped mov, valid mask, NCC."""
    g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r, m = g(ref), g(mov)
    rs, ms = cv2.resize(r, None, fx=0.5, fy=0.5), cv2.resize(m, None, fx=0.5, fy=0.5)
    Wm = np.eye(3, dtype=np.float32)
    try:
        _, Wm = cv2.findTransformECC(rs, ms, Wm, cv2.MOTION_HOMOGRAPHY,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
    except cv2.error:
        return None, None, -1.0, None
    S = np.diag([2, 2, 1]).astype(np.float32); Wf = S @ Wm @ np.linalg.inv(S)
    H, W = r.shape
    warped = cv2.warpPerspective(mov, Wf, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    valid = cv2.warpPerspective(np.ones((H, W), np.uint8), Wf, (W, H), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    wg = g(warped)
    a, b = r[valid] - r[valid].mean(), wg[valid] - wg[valid].mean()
    ncc = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
    return warped, valid, ncc, Wf


def main():
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("out"); ap.add_argument("ctxs", nargs="+")
    ap.add_argument("--g1", action="store_true", help="dir holds gen_latents outputs <ctx>_F_s<seed>_k<k>.pt")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--no-crops", action="store_true")
    ap.add_argument("--rows-name", default="rows.json")
    A = ap.parse_args()
    d, out = Path(A.dir), Path(A.out); out.mkdir(parents=True, exist_ok=True)
    min_ncc = 0.85
    wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
    root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
    vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
    allrows = []
    units = [(c, s_) for c in A.ctxs for s_ in (A.seeds if A.g1 else [0])]
    for cid0, sd in units:
        cid = f"{cid0}_s{sd}" if A.g1 else cid0
        if A.g1:
            k3 = torch.load(d / f"{cid0}_F_s{sd}_k3.pt", weights_only=False); k2 = torch.load(d / f"{cid0}_F_s{sd}_k2.pt", weights_only=False)
        else:
            k3 = torch.load(d / f"{cid}_k3.pt", weights_only=False); k2 = torch.load(d / f"{cid}_k2.pt", weights_only=False)
        seed = k3["real_seed"].float()
        s3 = torch.cat([seed, k3["committed"].float().reshape(-1, *seed.shape[-3:])])
        s2 = torch.cat([seed[:6], k2["committed"].float().reshape(-1, *seed.shape[-3:])])
        cache = out / f"dec_{cid}.npz"
        if cache.exists() and not A.g1:
            z = np.load(cache); p3, p2 = z["p3"], z["p2"]
        else:
            p3, p2 = decode(vae, s3), decode(vae, s2)
            if not A.g1:
                np.savez(cache, p3=p3, p2=p2)
        T = min(len(p3), len(p2)); fpc = T / 15.0
        for t in range(int(3 * fpc), T, 2):                      # generated chunks 3..14, every 2nd frame
            c = int(t // fpc)
            w, valid, ncc, Wf = align(p3[t], p2[t])
            row = dict(ctx=cid, chunk=int(c), frame=int(t), ncc=float(ncc))
            if w is not None and ncc >= min_ncc and valid.mean() > 0.6:
                # valid is in k3 coordinates; the same scene region in k2's own pixel grid is Wf(valid)
                Hh, Ww = valid.shape
                valid2 = cv2.warpPerspective(valid.astype(np.uint8), Wf, (Ww, Hh), flags=cv2.INTER_NEAREST) > 0
                valid2 = cv2.erode(valid2.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                s_3, s_2 = stats(p3[t], valid), stats(p2[t], valid2)
                row["area_ratio"] = float(valid2.mean() / max(valid.mean(), 1e-9))
                row.update({k: float(s_2[k] - s_3[k]) for k in ("mean", "a", "b")})
                row.update({k: float(np.log2(s_2[k] / s_3[k])) for k in ("std", "sat", "lapvar")})
                row["bands"] = [float(x) for x in np.log2(s_2["bands"] / s_3["bands"])]
                if (not A.no_crops) and c in (3, 5, 8) and t % 8 == 0:   # zoom crops for inspection
                    H, W = p3[t].shape[:2]
                    for nm, (y0, x0) in {"center": (H // 2 - 96, W // 2 - 128), "lower": (H - 232, W // 4 - 128)}.items():
                        a_ = p3[t][y0:y0 + 192, x0:x0 + 256]; b_ = w[y0:y0 + 192, x0:x0 + 256]
                        pair = cv2.resize(np.concatenate([a_, np.full((192, 4, 3), 255, np.uint8), b_], 1), None, fx=2, fy=2,
                                          interpolation=cv2.INTER_NEAREST)
                        cv2.imwrite(str(out / f"zoom_{cid}_c{c}_t{t}_{nm}.png"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
            allrows.append(row)
        print(f"[sig] {cid}: frames={sum(1 for r in allrows if r['ctx']==cid)} aligned={sum(1 for r in allrows if r['ctx']==cid and 'bands' in r)}", flush=True)
    json.dump(allrows, open(out / A.rows_name, "w"))
    ok = [r for r in allrows if "bands" in r]

    def summ(rows, label):
        if not rows:
            return
        B = np.array([r["bands"] for r in rows])
        f = lambda k: np.median([r[k] for r in rows])
        sign = lambda k: np.mean([np.sign(r[k]) for r in rows])
        print(f"{label:34s} n={len(rows):4d}  mean {f('mean')*255:+.2f}/255 ({sign('mean'):+.2f})  contrast {f('std'):+.3f} ({sign('std'):+.2f})  "
              f"sat {f('sat'):+.3f} ({sign('sat'):+.2f})  a* {f('a'):+.2f} b* {f('b'):+.2f}  sharp {f('lapvar'):+.3f} ({sign('lapvar'):+.2f})  "
              f"bands " + " ".join(f"{BAND[i]}:{np.median(B[:, i]):+.3f}({np.mean(np.sign(B[:, i])):+.2f})" for i in range(6)))
    print("k2 (one more generated step) minus k3, on pose-aligned frames (stats on each frame's OWN pixels over the matched region, no resampling); power-like stats as log2 ratio; (fraction-signed: +1 = always k2 higher)")
    summ(ok, "ALL")
    for cid in sorted(set(r["ctx"] for r in ok)):
        summ([r for r in ok if r["ctx"] == cid], cid)
    for lo, hi in ((3, 5), (6, 9), (10, 14)):
        summ([r for r in ok if lo <= r["chunk"] <= hi], f"chunks {lo}-{hi}")


if __name__ == "__main__":
    main()
