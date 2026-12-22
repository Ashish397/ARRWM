#!/usr/bin/env python3
"""Brightness and flicker of 60 s rollouts (gen_long.py outputs), decoded as one stream like the engine displays them.
Per generated chunk: mean luma (0-255), luma std, flicker1 = mean |Y_t - Y_t-1| and flicker2 = mean |Y_t+1 - 2Y_t + Y_t-1|
(temporal second difference: removes smooth camera motion, keeps frame-to-frame jitter), over all decoded frames incl. the
seam into the next chunk. Real seed chunks 1-2 give the per-context real reference.
   python luma_flicker.py --long-dir DIR --out OUT.pt [--contexts ...]
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402


def luma(px):
    px = (px.float().clamp(-1, 1) + 1) * 127.5
    return 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", nargs="*", default=None)
    a = ap.parse_args()
    dev = "cuda"
    rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
    wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
    root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
    vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(dev, torch.bfloat16).eval()
    files = sorted(Path(a.long_dir).glob("*_long.pt"))
    if a.contexts:
        files = [f for f in files if f.name.split("_")[0] in a.contexts]
    out = Path(a.out); res = torch.load(out, weights_only=False) if out.exists() else {}
    for f in files:
        rec = torch.load(f, map_location="cpu", weights_only=False); cid = rec["context_id"]
        if cid in res:
            continue
        t0 = time.time()
        seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
        seed = seed.reshape(-1, *seed.shape[-3:])
        com = rec["committed"].float().reshape(-1, *seed.shape[-3:])
        lat = torch.cat([seed, com]).to(dev, torch.bfloat16)
        vae.model.clear_cache()
        ys, chunk_of = [], []
        with torch.no_grad():
            for c in range(lat.shape[0] // 3):
                y = luma(vae.decode_to_pixel(lat[None, 3 * c:3 * c + 3], use_cache=True)[0])  # [T,H,W]
                ys.append(y.cpu()); chunk_of += [c] * y.shape[0]
        vae.model.clear_cache()
        Y = torch.cat(ys); ch = torch.tensor(chunk_of)
        d1 = (Y[1:] - Y[:-1]).abs().mean((-2, -1))                     # frame t vs t-1, indexed by t
        d2 = (Y[2:] - 2 * Y[1:-1] + Y[:-2]).abs().mean((-2, -1))         # centred at t
        per = {"mean": [], "std": [], "fl1": [], "fl2": []}
        nchunks = int(ch.max()) + 1
        for c in range(1, nchunks):
            idx = (ch == c).nonzero().flatten()
            per["mean"].append(Y[idx].mean().item()); per["std"].append(Y[idx].std(dim=(-2, -1)).mean().item())
            per["fl1"].append(d1[idx - 1].mean().item())
            i2 = idx[(idx >= 1) & (idx <= len(Y) - 2)] - 1
            per["fl2"].append(d2[i2].mean().item())
        per = {k: torch.tensor(v) for k, v in per.items()}
        real = {k: v[:2].mean().item() for k, v in per.items()}           # seed chunks 1-2
        res[cid] = {"positions": rec["positions"][: nchunks - 3], "gen": {k: v[2:] for k, v in per.items()}, "real": real}
        torch.save(res, str(out) + ".tmp"); Path(str(out) + ".tmp").rename(out)
        print(f"[luma] {cid} {nchunks - 3} chunks {time.time()-t0:.0f}s", flush=True)
    print(f"[luma] done {len(res)} contexts -> {out}", flush=True)


if __name__ == "__main__":
    main()
