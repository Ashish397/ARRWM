#!/usr/bin/env python3
"""Pixel-space texture by frequency band, generated vs real (2026-12-07). No training.

For each saved long rollout (gen_long.py output: committed latents of chunks 3..82, frame-locked noise) the seed latents
(3 real chunks) + committed latents are decoded as ONE stream with the Wan VAE (cached sequential decode, cache cleared
per rollout: the same decode the engine uses for display). The real reference is the same ride's 3 real seed chunks
decoded through the same VAE (VAE round trip), so both sides share the decoder.

Per pixel frame (every 2nd frame, luma, Hann window, 2-D FFT) radially averaged power is summed in 6 octave bands of
cycles/pixel: [1/128,1/64) [1/64,1/32) [1/32,1/16) [1/16,1/8) [1/8,1/4) [1/4,1/2].
Also per band "temporal coherence": correlation between consecutive band-passed frames (structure persists across frames,
grain/flicker does not). Stored per generated chunk (0.75 s) and for the real seed (frames after the first chunk).

  python band_spectrum.py --long-dir OUT/long/paper_seam0 --out OUT/bands/paper_seam0.pt [--contexts ...]
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch

ROOT = Path(os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
sys.path.insert(0, str(ROOT))
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402

EDGES = [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 0.5 + 1e-9]
NB = len(EDGES) - 1


class Bands:
    def __init__(self, H, W, device):
        fy = torch.fft.fftfreq(H, device=device)[:, None]
        fx = torch.fft.fftfreq(W, device=device)[None, :]
        r = (fy ** 2 + fx ** 2).sqrt()
        self.masks = torch.stack([((r >= EDGES[b]) & (r < EDGES[b + 1])).float() for b in range(NB)])  # [NB,H,W]
        self.win = (torch.hann_window(H, device=device)[:, None] * torch.hann_window(W, device=device)[None, :])
        self.wnorm = self.win.square().mean()

    def __call__(self, y):  # y [T,H,W] luma in [0,1]
        y = y - y.mean(dim=(-2, -1), keepdim=True)
        Fy = torch.fft.fft2(y * self.win)
        P = Fy.abs().square() / (y.shape[-1] * y.shape[-2]) / self.wnorm          # per-pixel power density
        power = torch.einsum("thw,bhw->tb", P, self.masks) / (y.shape[-1] * y.shape[-2])   # band share of variance
        bp = torch.fft.ifft2(Fy[:, None] * self.masks[None]).real                  # [T,NB,H,W] band-passed
        a, b = bp[:-1].flatten(2), bp[1:].flatten(2)
        coh = (a * b).sum(-1) / (a.square().sum(-1).sqrt() * b.square().sum(-1).sqrt()).clamp_min(1e-12)  # [T-1,NB]
        return power, coh


def luma(px):  # px [T,3,H,W] in [-1,1]
    px = (px.float() + 1) * 0.5
    return 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", nargs="*", default=None)
    ap.add_argument("--max-chunks", type=int, default=0, help="debug: decode only this many generated chunks")
    a = ap.parse_args()
    dev = "cuda"
    bidx = json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())
    rows = {r["context_id"]: r for r in bidx["rows"]}
    wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
    root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
    vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(dev, torch.bfloat16).eval()
    files = sorted(Path(a.long_dir).glob("*_long.pt"))
    if a.contexts:
        files = [f for f in files if f.name.split("_")[0] in a.contexts]
    out = Path(a.out)
    res = torch.load(out, weights_only=False) if out.exists() else {}
    bands = None
    for f in files:
        rec = torch.load(f, map_location="cpu", weights_only=False)
        cid = rec["context_id"]
        if cid in res:
            continue
        t0 = time.time()
        seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
        seed = seed.reshape(-1, *seed.shape[-3:])                      # [9,16,h,w]
        com = rec["committed"].float().reshape(-1, *seed.shape[-3:])   # [3*n,16,h,w]
        if a.max_chunks:
            com = com[: 3 * a.max_chunks]
        lat = torch.cat([seed, com]).to(dev, torch.bfloat16)
        vae.model.clear_cache()
        per_chunk_p, per_chunk_c, real_p, real_c = [], [], None, None
        with torch.no_grad():
            for c in range(lat.shape[0] // 3):                         # stream in 3-latent-frame chunks
                px = vae.decode_to_pixel(lat[None, 3 * c:3 * c + 3], use_cache=True)[0]   # [T,3,H,W]
                y = luma(px)[::2]
                if bands is None:
                    bands = Bands(y.shape[-2], y.shape[-1], dev)
                p, co = bands(y)
                if c == 0:
                    continue                                           # first chunk: VAE special-first frame
                if c < 3:
                    real_p = p if real_p is None else torch.cat([real_p, p])
                    real_c = co if real_c is None else torch.cat([real_c, co])
                else:
                    per_chunk_p.append(p.mean(0).cpu()); per_chunk_c.append(co.mean(0).cpu())
        vae.model.clear_cache()
        res[cid] = {"positions": rec["positions"][: len(per_chunk_p)], "power": torch.stack(per_chunk_p),
                    "coh": torch.stack(per_chunk_c), "real_power": real_p.mean(0).cpu(), "real_coh": real_c.mean(0).cpu()}
        torch.save(res, str(out) + ".tmp"); Path(str(out) + ".tmp").rename(out)
        print(f"[bands] {cid} {len(per_chunk_p)} chunks {time.time()-t0:.0f}s", flush=True)
    print(f"[bands] done {len(res)} contexts -> {out}", flush=True)


if __name__ == "__main__":
    main()
