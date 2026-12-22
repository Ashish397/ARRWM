"""Was run 4's failure the DINO discriminator? Score late frames of the eval rollouts with BOTH trained judges:
run 4's DINO discriminator (step 800) and run 1's VGG discriminator (step 800), plus frozen-feature collapse / scene-keeping.
  extract:  python judge_frames.py extract OUTDIR
  score:    python judge_frames.py score OUTDIR TAG [TAG...]     (TAG = gen_long tag or 'real')
Frames: 30-45 s of each 60 s rollout (8 frames per ride), decoded with utils.wan_wrapper.decode_video and the 6 preceding
rollout latents as context (CLAUDE.md decoding rule); 'real' = the ride's real seed (FrodoBots: 6 true zarr latents as
context). D scores = mean logit over 5 crops of 240x416 (the size both discriminators were trained on)."""
import json, os, sys, glob
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.environ["ARRWM_ROOT"])
from pathlib import Path
A = Path("/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis")
R1 = "/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_4n/dmd10k_phase3_pureroll_asdesigned_dec11_4n_j9293584/phase1_step0000800.pt"
R4 = "/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R4_dec13/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R4_dec13_j9330196/phase1_step0000800.pt"
mode, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
if mode == "extract":
    for name, p in (("d_run1_vgg", R1), ("d_run4_dino", R4)):
        ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        torch.save({k: v.clone() for k, v in ck["pixel_gan"].items()}, out / f"{name}.pt"); print("saved", name, flush=True)
    sys.exit(0)
from model.pixel_gan import PixelGAN
from utils.wan_wrapper import WanVAEWrapper, decode_video
from utils.zarr_dataset import ZarrRideDataset
dev = "cuda"
D1 = PixelGAN(crop_hw=(240, 416), crops_per_image=1, frames_per_clip=5, gamma=3.0, scales=3,
              vgg_taps=("relu1_2", "relu2_2", "relu3_3", "relu4_3"), stat_proj=64, stat_hidden=256,
              patch_taps=("relu3_3", "relu4_3"), patch_dim=256).to(dev).eval()
D1.load_state_dict(torch.load(out / "d_run1_vgg.pt"), strict=True)
H = "/scratch/u6ye/as1748.u6ye/torch_home/hub"
D4 = PixelGAN(crop_hw=(240, 416), crops_per_image=1, frames_per_clip=5, gamma=3.0, vgg_enabled=False, dino_enabled=True,
              dino_repo=f"{H}/facebookresearch_dinov2_main", dino_weights=f"{H}/checkpoints/dinov2_vits14_pretrain.pth").to(dev).eval()
D4.load_state_dict(torch.load(out / "d_run4_dino.pt"), strict=True)
vgg_trunk = D1.features
wan = Path(os.environ["ARRWM_WAN"]); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(dev, torch.bfloat16).eval()
rows = {r["context_id"]: r for r in json.load(open(os.environ["ARRWM_BUNDLES"]))["rows"]}
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def crops(x):   # x [N,3,480,832] in [-1,1] -> [5N,3,240,416]
    H_, W_ = 240, 416
    cs = [x[..., :H_, :W_], x[..., :H_, -W_:], x[..., -H_:, :W_], x[..., -H_:, -W_:], x[..., 120:360, 208:624]]
    return torch.cat(cs, 0)

@torch.no_grad()
def score(fr_u8):
    x = torch.from_numpy(fr_u8).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    c = crops(x)
    d1 = float(torch.cat([D1.logits(c[i:i + 10]) for i in range(0, len(c), 10)]).mean())
    d4 = float(torch.cat([D4.dino_logits(c[i:i + 10]) for i in range(0, len(c), 10)]).mean())
    z = F.interpolate((x + 1) / 2, size=(224, 392), mode="area"); z = (z - MEAN) / STD
    cls = D4.dino.net.forward_features(z)["x_norm_clstoken"].float().mean(0)
    v = vgg_trunk(z)[-1].float().mean(dim=(0, 2, 3))
    return d1, d4, cls.cpu(), v.cpu()

def ctx_for(cid):
    r = rows[cid]
    if r.get("zarr") and r.get("offset") is not None and int(r["offset"]) >= 6:
        off = int(r["offset"])
        return ZarrRideDataset.load_latent_chunk(f"/projects/u6ye/fbots/frodobots_encoded/{r['zarr']}", off - 6, off).float()[None].to(dev, torch.bfloat16)
    return None

for tag in sys.argv[3:]:
    res = {}
    if tag == "real":
        for cid, r in rows.items():
            s = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float()
            lat = s.reshape(-1, *s.shape[-3:])[None].to(dev, torch.bfloat16)
            fr = decode_video(vae, lat, context=ctx_for(cid))
            res[cid] = score(fr[np.linspace(4, len(fr) - 1, 8).astype(int)])
    else:
        for f in sorted(glob.glob(str(A / "out/long" / tag / "*_long.pt"))):
            rec = torch.load(f, map_location="cpu", weights_only=False); cid = rec["context_id"]
            seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
            seed = seed.reshape(-1, *seed.shape[-3:])
            lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])])
            secs = (np.array(rec["positions"]) - 2) * rec["chunk_seconds"]
            k = np.where((secs > 30) & (secs <= 45))[0]
            s0, s1 = int(seed.shape[0]) + 3 * int(k[0]), int(seed.shape[0]) + 3 * (int(k[-1]) + 1)
            fr = decode_video(vae, lat[None, s0:s1].to(dev, torch.bfloat16), context=lat[None, s0 - 6:s0].to(dev, torch.bfloat16))
            res[cid] = score(fr[np.linspace(0, len(fr) - 1, 8).astype(int)])
    torch.save(res, out / f"judge_{tag}.pt"); print(f"[judge] {tag} done ({len(res)} rides)", flush=True)
