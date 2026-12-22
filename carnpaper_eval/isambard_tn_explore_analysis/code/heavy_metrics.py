#!/usr/bin/env python3
"""Dec-15 eval-64 learned-feature drift metrics (lit review: NWM/GameNGen/DIAMOND error vs ground truth over the horizon;
VBench/Clean-Forcing style anchoring to the start). For every 6-panel video (REAL | 1d | no CARN | no G | no TN | Gaussian,
cols 3) at 2 fps after the 36 seed frames, per panel k >= 1:
  lpips_gt     LPIPS(alex) between generated frame t and the REAL frame t
  dino_gt      DINOv2-S/14 CLS cosine between generated t and REAL t
  dino_seed    DINOv2 cosine between frame t and the ride's last seed frame (also computed for REAL, panel 0)
    python heavy_metrics.py OUT.csv VIDEO.mp4 ...
"""
import csv, json, subprocess, sys
import numpy as np, torch, lpips

dev = "cuda"
lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
_H = "/scratch/u6ye/as1748.u6ye/torch_home/hub"   # offline: local repo + cached weights (as judge_frames.py)
dino = torch.hub.load(f"{_H}/facebookresearch_dinov2_main", "dinov2_vits14", source="local", pretrained=False)
dino.load_state_dict(torch.load(f"{_H}/checkpoints/dinov2_vits14_pretrain.pth", map_location="cpu"), strict=True)
dino = dino.to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def frames(path, w, h, ff):
    p = subprocess.Popen([ff, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3; i = 0
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield i, np.frombuffer(b, np.uint8).reshape(h, w, 3); i += 1
    p.wait()


@torch.no_grad()
def dino_feat(x):            # x [N,3,H,W] in [0,1]
    x = torch.nn.functional.interpolate(x, size=(224, 392), mode="bilinear", align_corners=False)
    f = dino((x - MEAN) / STD)
    return torch.nn.functional.normalize(f, dim=-1)


def main():
    out, ff, vids = sys.argv[1], sys.argv[2], sys.argv[3:]
    rows = []
    for v in vids:
        lay = json.load(open(v + ".layout.json")); H, W, G, TOP, cols = lay["H"], lay["W"], lay["gap"], lay["top"], lay["cols"]
        n = len(lay["labels"]); nrow = (n + cols - 1) // cols
        fw = cols * W + (cols - 1) * G; fh = TOP + nrow * H + (nrow - 1) * G; nseed = lay["nseed_frames"]
        seed_f = None
        for i, fr in frames(v, fw, fh, ff):
            if i != nseed - 1 and (i < nseed or (i - nseed) % 8):
                continue
            pans = []
            for k in range(n):
                y, x = TOP + (k // cols) * (H + G), (k % cols) * (W + G)
                pans.append(fr[y + 40:y + H - 30, x:x + W])
            t = torch.from_numpy(np.stack(pans)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            f = dino_feat(t)
            if i == nseed - 1:
                seed_f = f[0:1]; continue
            l = lp(t[1:] * 2 - 1, t[:1].expand(n - 1, -1, -1, -1) * 2 - 1).flatten()
            for k in range(n):
                rows.append({"cid": lay["cid"], "panel": k, "label": lay["labels"][k], "t": round((i - nseed) / 16.0, 3),
                             "lpips_gt": float(l[k - 1]) if k else 0.0, "dino_gt": float((f[k] * f[0]).sum()) if k else 1.0,
                             "dino_seed": float((f[k] * seed_f[0]).sum())})
        print("done", v, flush=True)
    with open(out, "w", newline="") as fh_:
        w = csv.DictWriter(fh_, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
