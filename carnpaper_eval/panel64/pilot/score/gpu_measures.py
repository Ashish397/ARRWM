"""Per-frame GPU measures. usage: python gpu_measures.py <video> <model key> <out prefix> [max_s]
Writes <out>_dino.npy (DINOv2-small CLS embedding per sampled frame, L2-normalised) and <out>_flow.csv:
t, flow (median flow magnitude in px at 832x480 between the sampled frame and the next native frame),
warp (mean |I_next(x+f) - I(x)| over pixels where forward and backward flow agree; melting/flickering texture does not move coherently),
incons (fraction of pixels where forward and backward flow disagree)."""
import sys, numpy as np, torch, timm, csv, torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import frames, LEAD
dev = "cuda"
dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True).to(dev).eval().half()
raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def t_(x): return torch.from_numpy(x).to(dev).permute(2, 0, 1)[None].float() / 255

def warp(img, flow):
    _, _, h, w = img.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    gx = (gx + flow[:, 0]) / (w - 1) * 2 - 1; gy = (gy + flow[:, 1]) / (h - 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), align_corners=True, padding_mode="border")

@torch.no_grad()
def run(v, key, out, ms):
    embs, rows = [], []
    for t, a, b in frames(v, LEAD[key], max_s=ms, pair=True):
        A, B = t_(a), t_(b)
        x = F.interpolate(A, size=(448, 784), mode="bilinear", antialias=True)          # 32x56 patches of 14 px
        e = dino(((x - MEAN) / STD).half()).float(); embs.append(F.normalize(e, dim=-1)[0].cpu().numpy())
        a2, b2 = A * 2 - 1, B * 2 - 1
        ff = raft(a2, b2)[-1]; fb = raft(b2, a2)[-1]
        back = warp(fb, ff); ok = ((ff + back).norm(dim=1) < 0.05 * (ff.norm(dim=1) + back.norm(dim=1)) + 0.5)
        err = (warp(B, ff) - A).abs().mean(1)
        rows.append(dict(t=round(t, 3), flow=float(ff.norm(dim=1).median()), warp=float(err[ok].mean()) if ok.any() else float("nan"),
                         incons=float(1 - ok.float().mean())))
    np.save(out + "_dino.npy", np.stack(embs))
    with open(out + "_flow.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"GPU_MEASURES {out} n={len(rows)}")

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 60.0)
