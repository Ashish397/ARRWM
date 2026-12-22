"""Shared helpers for the conditional-D tester (Dec-14). Cluster paths; nothing here writes outside the given out dir.

Conventions (fixed for every stage, decided before any result):
  * time = seconds after the end of the 9-latent real seed at the MODEL rate (16 fps, 1 latent = 4 frames = 0.25 s,
    gen_long chunk_seconds 0.75). Generated frame j (0-based, first frame after the seed) is at t = (j + 1) / 16 s.
    Real futures use the SAME latent indexing (zarr latents off+9 ... off+9+240), so block b covers the same latents.
  * fixed non-overlapping blocks BLOCKS (s): (0,15], (15,30], (30,45], (45,60]; 16 frames per block, j = 16*lo + 15*k.
  * scene groups: green | residential | built (street, plaza, campus, urban_other) | indoor.
  * decoding: utils.wan_wrapper.decode_video with the TRUE preceding latents (6) for display/metrics;
    decode_chunk_with_context (K=6) for anything a discriminator is trained on (CLAUDE.md "never decode cold").
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("ARRWM_ROOT", "/scratch/u6ye/as1748.u6ye/ARRWM"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
A = Path("/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis")
FB = Path("/projects/u6ye/fbots")
ENC = FB / "frodobots_encoded"
HUB = Path(os.environ.get("TORCH_HOME", "/scratch/u6ye/as1748.u6ye/torch_home")) / "hub"
HF = Path("/scratch/u6ye/as1748.u6ye/frodobots/hf_cache")
CLIP_H = HF / "hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/1c2b8495b28150b8a4922ee1c8edee224c284c0c/open_clip_model.safetensors"
CLIP_B32_OPENAI = HUB / "clip/ViT-B-32.pt"            # fallback (openai `clip` package format)
EVAL_INDEX = A / "bundles/evalset_dec12_index.json"
SCENE_LABELS = A / "scene_labels_frodobots_encoded.json"
HOLDOUT = ROOT / "configs/holdout_rides_run2.txt"
LG = Path("/scratch/u6ye/as1748.u6ye/ARRWM/logs")
R1D_DIR = LG / "dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d3_dec13"
R1D_CKPT = {s: R1D_DIR / f"dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d3_dec13_j{'9353519' if s <= 700 else '9374431'}"
            / f"phase1_step{s:07d}.pt" for s in (400, 500, 600, 700, 800, 900, 1000)}
R1_D800_EXTRACTED = A / "out/judge_r4/d_run1_vgg.pt"   # run 1 (old data) pixel-GAN state at step 800, already extracted

GROUP = {"green": "green", "residential": "residential", "indoor": "indoor",
         "street": "built", "plaza": "built", "campus": "built", "urban_other": "built"}
GROUPS = ["green", "residential", "built", "indoor"]
BLOCKS = [(0, 15), (15, 30), (30, 45), (45, 60)]
NK = 16                             # frames per block
# Dec-14 memory investigation: FAITH_BLOCKS="0:2.5,2.5:5,..." (seconds) and FAITH_NK override the blocks (default unchanged)
import os as _os
if _os.environ.get("FAITH_BLOCKS"):
    BLOCKS = [tuple(float(v) for v in p.split(":")) for p in _os.environ["FAITH_BLOCKS"].split(",")]
    NK = int(_os.environ.get("FAITH_NK", "8"))
FPS = 16
SEED_LAT = 9
FUT_LAT = 240                       # 80 generated chunks x 3 latents = 60 s
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# PixelGAN exactly as run 1d / run 1e build it (sbatch/dec/tn_explore_env.sh TN_AD_GAN)
PG_KW = dict(crop_hw=(240, 416), crops_per_image=1, frames_per_clip=5, gamma=3.0, scales=3,
             vgg_taps=("relu1_2", "relu2_2", "relu3_3", "relu4_3"), stat_proj=64, stat_hidden=256,
             patch_taps=("relu3_3", "relu4_3"), patch_dim=256)
GAN_LR, GAN_BETAS = 2e-4, (0.0, 0.9)


def block_frames(lo, hi, n=None):
    """Generated-frame indices of a block: NK frames evenly spaced from the block start (default 16 frames, 15 apart)."""
    n = NK if n is None else n
    step = max(1, int(FPS * (hi - lo)) // n)
    return [int(round(FPS * lo)) + step * k for k in range(n)]


def eval_rows(with_future=True, index=EVAL_INDEX):
    """FrodoBots eval rows with zarr/offset. with_future: only rides whose zarr holds the 60 s real future."""
    import zarr
    rows = []
    for r in json.load(open(index))["rows"]:
        if not r.get("zarr") or r.get("offset") is None:
            continue
        n_eff = int(zarr.open_group(str(ENC / r["zarr"]), mode="r")["latents"].shape[0]) - 1   # head latent dropped
        r = dict(r, n_eff=n_eff, has_future=int(r["offset"]) + SEED_LAT + FUT_LAT <= n_eff)
        if with_future and not r["has_future"]:
            continue
        rows.append(r)
    return rows


def zlat(zarr_name, a, b):
    from utils.zarr_dataset import ZarrRideDataset
    return ZarrRideDataset.load_latent_chunk(str(ENC / zarr_name), int(a), int(b)).float()


def load_vae(dev):
    from utils.wan_wrapper import WanVAEWrapper
    wan = Path(os.environ["ARRWM_WAN"])
    root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
    return WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(dev, torch.bfloat16).eval()


@torch.no_grad()
def decode_stream(vae, lat, ctx, dev):
    """decode_video (one warm stream, true context) -> uint8 [4F, H, W, 3] numpy."""
    from utils.wan_wrapper import decode_video
    return decode_video(vae, lat[None].to(dev, torch.bfloat16),
                        context=None if ctx is None else ctx[None].to(dev, torch.bfloat16))


@torch.no_grad()
def decode_latent_frames(vae, stream, idx, dev, keep=1):
    """Loss-path decode (as the trainer's GAN): latent stream[idx] decoded as the continuation of its 6 TRUE preceding
    stream latents (decode_chunk_with_context, K=6). Returns frame `keep` of its 4 pixel frames, uint8 [H, W, 3]."""
    from utils.wan_wrapper import decode_chunk_with_context
    assert idx >= 6
    px = decode_chunk_with_context(vae, stream[None, idx - 6:idx].to(dev, torch.bfloat16),
                                   stream[None, idx:idx + 1].to(dev, torch.bfloat16), use_checkpoint=False)
    return ((px[0, keep].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def decode_ctx_frames(vae, stream, dev):
    """v_ctx input exactly as the trainer (_pixel_gan_cond_context): last seed latent (8) decoded with latents 2..7 as
    context -> 4 frames, uint8 [4, H, W, 3]."""
    from utils.wan_wrapper import decode_chunk_with_context
    px = decode_chunk_with_context(vae, stream[None, 2:8].to(dev, torch.bfloat16),
                                   stream[None, 8:9].to(dev, torch.bfloat16), use_checkpoint=False)
    return ((px[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def u8_to_pm1(fr, dev):
    """uint8 [N, H, W, 3] (numpy or tensor) -> float [N, 3, H, W] in [-1, 1]."""
    x = torch.as_tensor(np.asarray(fr)).to(dev)
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1.0


# ---------------------------------------------------------------- frozen judges D never uses
class Dino:
    """DINOv2 ViT-L/14 CLS (x_norm_clstoken), local hub repo + local weights (never downloads)."""
    def __init__(self, dev):
        net = torch.hub.load(str(HUB / "facebookresearch_dinov2_main"), "dinov2_vitl14", source="local", pretrained=False)
        net.load_state_dict(torch.load(str(HUB / "checkpoints/dinov2_vitl14_pretrain.pth"), map_location="cpu"), strict=True)
        self.net = net.to(dev).eval().requires_grad_(False)
        self.dev = dev

    def __call__(self, x_pm1, grad=False):
        """x [N,3,480,832] in [-1,1] -> [N,1024] raw CLS (fp32). Area-resize to 224x392 (16x28 patches)."""
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            z = F.interpolate((x_pm1.float() + 1) / 2, size=(224, 392), mode="area")
            z = (z - MEAN.to(z.device)) / STD.to(z.device)
            outs = [self.net.forward_features(z[i:i + 16])["x_norm_clstoken"].float() for i in range(0, len(z), 16)]
        return torch.cat(outs)


class Clip:
    """Zero-shot scene-group classifier. open_clip ViT-H-14 (laion2b_s32b_b79k, local safetensors); fallback: openai
    ViT-B/32 from torch_home/hub/clip. Image embedding = mean over 3 square crops (left, centre, right) at 224 px."""
    PROMPTS = {
        "green": ["a photo of a park", "a photo of a path through trees and grass", "a photo of a garden",
                  "a photo of a lawn with trees", "a photo of a forest trail"],
        "residential": ["a photo of a residential street with houses", "a photo of a quiet neighborhood with homes",
                        "a photo of a street lined with apartment buildings"],
        "built": ["a photo of a city street", "a photo of a public plaza", "a photo of a university campus",
                  "a photo of a commercial district with shops", "a photo of a parking lot",
                  "a photo of a paved square in front of a building"],
        "indoor": ["a photo of an indoor hallway", "a photo taken inside a building", "a photo of an indoor lobby"],
    }

    def __init__(self, dev):
        self.dev, self.kind = dev, None
        try:
            import open_clip
            m, _, _ = open_clip.create_model_and_transforms("ViT-H-14", pretrained=str(CLIP_H))
            tok = open_clip.get_tokenizer("ViT-H-14")
            self.kind = "open_clip ViT-H-14 laion2b_s32b_b79k"
            enc_t = lambda t: m.encode_text(tok(t).to(dev))
        except Exception as e:      # noqa: BLE001
            print(f"[clip] open_clip ViT-H-14 failed ({e!r}); falling back to openai ViT-B/32", flush=True)
            import clip
            m, _ = clip.load(str(CLIP_B32_OPENAI), device="cpu", jit=False)
            self.kind = "openai ViT-B/32"
            enc_t = lambda t: m.encode_text(clip.tokenize(t).to(dev))
        self.m = m.to(dev).eval().requires_grad_(False)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
        with torch.no_grad():
            T = []
            for g in GROUPS:
                t = F.normalize(enc_t(self.PROMPTS[g]).float(), dim=-1).mean(0)
                T.append(F.normalize(t, dim=0))
            self.T = torch.stack(T)                                     # [4, D]
        print(f"[clip] {self.kind}", flush=True)

    @torch.no_grad()
    def embed(self, x_pm1):
        x = (x_pm1.float() + 1) / 2
        h, w = int(x.shape[-2]), int(x.shape[-1])
        crops = [x[..., :, :h], x[..., :, (w - h) // 2:(w - h) // 2 + h], x[..., :, w - h:]]
        e = 0
        for c in crops:
            z = F.interpolate(c, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
            z = (z - self.mean) / self.std
            e = e + F.normalize(torch.cat([self.m.encode_image(z[i:i + 16]).float() for i in range(0, len(z), 16)]), dim=-1)
        return F.normalize(e, dim=-1)

    def group(self, emb):
        """[N, D] normalised -> group index [N] into GROUPS."""
        return (emb.to(self.T.device) @ self.T.T).argmax(-1).cpu()


# ---------------------------------------------------------------- discriminator helpers
def build_pg(dev, cond):
    from model.pixel_gan import PixelGAN
    return PixelGAN(**PG_KW, cond_enabled=bool(cond)).to(dev)


def load_d_state(pg, sd, opt=None, osd=None):
    """Load an (unconditional) run-1d pixel_gan state into `pg`. Conditional pg: old keys strict, new head.cond_* keys
    stay at their (zero-initialised P) init; optimizer state mapped by index for the old head params (cond params are
    registered last in PixelDHead, so head_parameters() order = old params then cond params). Mirrors the Stage-2
    trainer patch (s2_warm_from_uncond.patch)."""
    missing, unexpected = pg.load_state_dict(sd, strict=False)
    exp_missing = sorted(k for k in pg.state_dict() if k.startswith("head.cond_"))
    if unexpected or sorted(missing) != exp_missing:
        raise RuntimeError(f"D warm-load mismatch: missing {missing} unexpected {unexpected}")
    if opt is not None and osd is not None:
        n_old = len(osd["param_groups"][0]["params"])
        new = opt.state_dict()
        n_new = len(new["param_groups"][0]["params"])
        n_cond = sum(1 for n, _ in pg.head.named_parameters() if n.startswith("cond_"))
        if n_new - n_old != n_cond:
            raise RuntimeError(f"optimizer param count: new {n_new} old {n_old} cond {n_cond}")
        new["state"] = {int(k): v for k, v in osd["state"].items() if int(k) < n_old}
        opt.load_state_dict(new)
    return missing


FIXED_CROPS = [(0, 0), (0, 416), (240, 0), (240, 416), (120, 208)]      # 4 corners + centre of 480x832, 240x416 crops


def crops5(x):
    """[N,3,480,832] -> [5N,3,240,416] (crop-major)."""
    return torch.cat([x[..., y:y + 240, l:l + 416] for y, l in FIXED_CROPS], 0)


def d_parts(pg, x, need_grad=False):
    """Per frame: base logit (stat + patch, mean over the 5 fixed crops) and, for a conditional D, the per-(scale, tap)
    pooled patch features averaged over the crops. cond_logit is affine in the pooled features, so
    D(x|c) averaged over crops == base + cond_logit(mean pooled, c) exactly. Returns (base [N], pooled list or None)."""
    n = int(x.shape[0])
    c = crops5(x)
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    bases, pooled = [], None
    with ctx, torch.autocast(device_type="cuda", enabled=False):
        maps = pg._feature_maps(c)
        head = pg.head
        out = head.stat(maps)
        acc, pl = 0.0, []
        for s_ in range(head.scales):
            for k, ti in enumerate(head.patch_tap_idx):
                h = head.patch[k][:-1](maps[s_ * head.n_taps + ti])
                acc = acc + head.patch[k][-1](h).float().mean(dim=(1, 2, 3))
                pl.append(h.float().mean(dim=(2, 3)))
        base = out.view(-1) + acc / float(head.scales * len(head.patch_tap_idx))
        base = base.view(5, n).mean(0)
        if getattr(head, "cond_enabled", False):
            pooled = [p.view(5, n, -1).mean(0) for p in pl]
    return base, pooled


def cond_logit(pg, pooled, v_ctx, off_scaled):
    """cond term for frames (pooled [N] list) under conditions (v_ctx [N, Dc], offset [N])."""
    with torch.no_grad():
        return pg.head.cond_logit(pooled, pg.head.cond_code(v_ctx, off_scaled)).view(-1)


def off_scale(off_frames):
    """Trainer's offset feature (_pixel_gan_cond_for): log1p(pixel frames after the seed end) / log(256)."""
    return torch.log1p(torch.as_tensor(off_frames, dtype=torch.float32).clamp_min(0)) / math.log(256.0)


# ---------------------------------------------------------------- statistics
def boot_ci(x, n=10000, seed=0, stat=np.mean):
    """Ride-level bootstrap 95% CI of stat(x) for per-ride values x."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_ratio(num, den, n=10000, seed=0):
    """Ratio of means with paired ride-level bootstrap."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(num), len(num))
        bs.append(num[i].mean() / max(den[i].mean(), 1e-12))
    return float(num.mean() / max(den.mean(), 1e-12)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(m, lo, hi, p=3):
    return f"{m:+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]"
