#!/usr/bin/env python3
"""Dec-12 (user): run the Action Forcing teacher on Wuhan / Manila contexts (never in its training data, weunz) and on
weunz controls, to see how good / bad it is out of domain.

Teacher = paper 1's v14e (logs/v14e_pca8_raw/causal_lora_step0005000.pt), built by paper 1's own code exactly as
tests/v1_teacher_equivalence.py::build_model_a does, sampled exactly as gen_lmdb_14e.py recorded the distillation data:
utils/causal_chain_rollout.stream_causal_chain, 3 real seed chunks, 6 generated chunks, 20 Euler steps (shift 5), the
ride's own recorded (throttle, steer) commands, per-window noise seed. Output per context: <name>.pt (latents) and a
side-by-side mp4 (real footage | teacher), commands of the real ride, plus a faces-review sheet (real frames).
    python teacher_clips.py CONTEXTS.json OUT_DIR SHARD NSHARDS
CONTEXTS.json: [{"name", "zarr_path", "offset", "group", "caption"}...]
"""
import gc, json, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch

REPO = Path(os.environ.get("ARRWM_ROOT", "/scratch/u6ye/as1748.u6ye/ARRWM"))
sys.path.insert(0, str(REPO))
os.environ.setdefault("WORLD_SIZE", "1"); os.environ.setdefault("RANK", "0"); os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", str(29700 + int(sys.argv[3])))
CKPT = "/scratch/u6ye/as1748.u6ye/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt"
CONFIG = REPO / "configs" / "causal_lora_diffusion_teacher_v14e.yaml"
FB = "/projects/u6ye/fbots"
NFB, SEED_CHUNKS, GEN_CHUNKS, STEPS = 3, 3, 6, 20
FF = os.environ.get("FFMPEG", "ffmpeg")

ctx_all = json.load(open(sys.argv[1]))
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
shard, nsh = int(sys.argv[3]), int(sys.argv[4])
ctxs = ctx_all[shard::nsh]
device = torch.device("cuda")


def build_teacher():
    from omegaconf import OmegaConf
    from trainer.causal_diffusion_teacher_train import CausalLoRADiffusionTrainer
    cfg = OmegaConf.merge(OmegaConf.load(str(REPO / "configs" / "default_config.yaml")), OmegaConf.load(str(CONFIG)))
    os.environ["ARRWM_ACTION_ENCODER"] = str(cfg.get("teacher_action_encoder", "pca_raw"))
    cfg.logdir = str(out / f".trainer_logdir_s{shard}")
    cfg.auto_resume = False; cfg.control_test = False; cfg.save_checkpoints = False
    cfg.skip_train_dataloader = True; cfg.disable_wandb = True; cfg.action_critic_enabled = False
    cfg.encoded_root = f"{FB}/frodobots_encoded_weunz"; cfg.caption_root = f"{FB}/frodobots_captions/train"
    cfg.motion_root = f"{FB}/frodobots_motion"
    trainer = CausalLoRADiffusionTrainer(cfg)
    trainer.config.resume_from = CKPT; trainer.start_step = 0
    try:
        trainer._maybe_resume()
    except Exception as exc:
        print(f"[teacher] _maybe_resume raised {exc!r}; loading the three model keys directly", flush=True)
        from peft import set_peft_model_state_dict
        ck = torch.load(CKPT, map_location="cpu")
        set_peft_model_state_dict(trainer.model.model, ck["lora"])
        trainer.action_projection.load_state_dict(ck["action_projection"])
        trainer.action_token_projection.load_state_dict(ck["action_token_projection"])
        del ck
    trainer.optimizer = None
    gc.collect(); torch.cuda.empty_cache()
    from torch.nn.parallel import DistributedDataParallel as DDP
    wrapper = trainer.model.module if isinstance(trainer.model, DDP) else trainer.model
    wrapper.eval()
    cm = wrapper.model
    if hasattr(cm, "base_model"):
        cm = cm.base_model.model
    cm.block_mask = None                           # as gen_lmdb_14e.py
    return trainer, wrapper, cfg


trainer, wrapper, cfg = build_teacher()
dtype = trainer.dtype
from utils.zarr_dataset import ZarrRideDataset, _index_single_zarr   # noqa: E402
from utils.causal_chain_rollout import stream_causal_chain          # noqa: E402
from gen_lmdb import window_noise_seed                               # noqa: E402
from utils.wan_wrapper import WanVAEWrapper                          # noqa: E402

rides, meta = [], {}
for c in ctxs:
    pe, attrs, n_lat = _index_single_zarr(Path(c["zarr_path"]), Path(f"{FB}/frodobots_captions/train"),
                                          Path(f"{FB}/frodobots_motion"))
    rides.append({"zarr_path": c["zarr_path"], "prompt_embeds": pe, "attrs": attrs, "n_latent_frames": n_lat})
    meta[c["zarr_path"]] = (pe, n_lat)
z_ds = ZarrRideDataset.from_manifest(rides_data=rides, motion_root=f"{FB}/frodobots_motion",
                                     ss_vae_checkpoint=str(REPO / str(cfg.ss_vae_checkpoint)), device="cpu",
                                     ss_vae_device=str(device))
action_dims = list(cfg.get("action_dims", [0, 1]))
wan = Path(os.environ.get("ARRWM_WAN", "/scratch/u6ye/as1748.u6ye/frodobots").rstrip("/"))
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(device, torch.bfloat16).eval()


def decode(lat):                                   # [T_lat, C, H, W] -> uint8 [T, 480, 832, 3], chunk-cached decode
    vae.model.clear_cache(); fr = []
    with torch.no_grad():
        for c in range(lat.shape[0] // NFB):
            px = vae.decode_to_pixel(lat[None, NFB * c:NFB * (c + 1)].to(device, torch.bfloat16), use_cache=True)[0]
            fr.append(((px.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    vae.model.clear_cache()
    return np.concatenate(fr)


def label(img, s, x, y, sc=0.8, col=(255, 255, 255)):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2, cv2.LINE_AA)


def cmd_word(th, st):
    a = ("forward" if th > 0.1 else "back" if th < -0.1 else "")
    b = ("right" if st > 0.1 else "left" if st < -0.1 else "")
    return (a + ("-" if a and b else "") + b) or "still"


seed_f, tot_f = NFB * SEED_CHUNKS, NFB * (SEED_CHUNKS + GEN_CHUNKS)
for c in ctxs:
    zp, off = c["zarr_path"], int(c["offset"])
    pe, n_lat = meta[zp]
    if off + tot_f > n_lat:
        print(f"[teacher] SKIP {c['name']}: span {off + tot_f} > {n_lat}", flush=True); continue
    ts_id = os.path.basename(zp).replace(".zarr", "")
    real = ZarrRideDataset.load_latent_chunk(zp, off, off + tot_f).to(torch.float32)          # [tot_f, C, H, W]
    seedlat = real[:seed_f].unsqueeze(0).to(device, torch.float32)
    z_win = z_ds.encode_z_actions_window(zp, n_lat, off, off + tot_f)
    z = z_win[:, action_dims].float().to(device, dtype).view(1, tot_f, -1)[..., :2]
    full = stream_causal_chain(wrapper, trainer.action_projection, trainer.action_token_projection,
                               pe.unsqueeze(0).to(device, dtype), seedlat, z, gen_chunks=GEN_CHUNKS, eval_steps=STEPS,
                               dtype=dtype, device=device, nfb=NFB, seed_base=window_noise_seed(ts_id, off))
    gen = full[0].detach().float().cpu()
    torch.save({"teacher": gen, "real": real, "z": z[0].float().cpu(), **c}, out / f"{c['name']}.pt")
    A, B = decode(real), decode(gen)
    T = min(len(A), len(B)); n_seed = len(decode(real[:seed_f]))
    zc = z[0].float().cpu().numpy()
    frames = []
    for t in range(T):
        f = np.concatenate([A[t], np.full((A.shape[1], 8, 3), 255, np.uint8), B[t]], 1).copy()
        label(f, "REAL footage", 12, 34); label(f, "TEACHER (20 steps)", A.shape[2] + 20, 34)
        lat_t = 0 if t == 0 else 1 + (t - 1) // 4
        lat_t = min(lat_t, tot_f - 1)
        if t < n_seed:
            label(f, "real context (both panels)", 12, f.shape[0] - 20, 0.8, (255, 255, 255))
        else:
            label(f, f"command (recorded): {cmd_word(zc[lat_t, 0], zc[lat_t, 1])}", 12, f.shape[0] - 20, 0.8, (255, 230, 0))
        label(f, f"{c['group']} | {c.get('scene', '')}", f.shape[1] - 420, f.shape[0] - 20, 0.7)
        frames.append(f)
    vid = np.stack(frames); h, w = vid.shape[1:3]
    p = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
                          str(out / f"{c['name']}.mp4")], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(vid).tobytes()); p.stdin.close(); p.wait()
    sheet = np.concatenate([np.concatenate([cv2.resize(A[t], (416, 240)) for t in idx], 1)
                            for idx in ([0, T // 4, T // 2], [3 * T // 4, T - 1, T - 1])], 0)
    sheetB = np.concatenate([cv2.resize(B[t], (416, 240)) for t in (n_seed, T // 2, T - 1)], 1)
    cv2.imwrite(str(out / f"{c['name']}_faces.jpg"), cv2.cvtColor(np.concatenate([sheet, sheetB], 0), cv2.COLOR_RGB2BGR))
    print(f"[teacher] {c['name']} done ({c['group']}, {c.get('scene')})", flush=True)
print("[teacher] SHARD DONE", flush=True)
