"""minWM (Wan2.1-1.3B Action2V, 4-step DMD) on OUR eval seeds with OUR actions.

Head-to-head vs our model: seed starts are encoded to one or more complete
four-latent blocks and passed through causal_inference's native multi-frame
initial_latent path.  MW_SEED_LAT selects the seed length (default 4); for the
Wan VAE this uses 4 * (MW_SEED_LAT - 1) + 1 input video frames.
actions translated throttle/steer -> camera trajectory (w/s translation 0.08/frame,
j/l yaw 3deg/frame), identity poses over the seed block.

Env: MW_WINDOWS "8,1,2" (window ids), MW_DIRS "F,B,L,R", MW_OUT.
Set MW_SEED_VIDEO to benchmark an arbitrary local clip (its first 13 frames)
and optionally MW_SEED_NAME for the output filename.  Run with cwd =
third_party/minWM (the runner adds Wan21 to sys.path).
Outputs <MW_OUT>/minwm_r{W}_{DIR}.mp4 @16fps.
"""
import json, os, sys, argparse
import numpy as np, torch, imageio
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.getcwd(), "Wan21"))
from pipeline.causal_inference import CausalInferencePipeline  # noqa
from pipeline.causal_diffusion_inference import CausalDiffusionInferencePipeline  # noqa
from wan_utils.wan_wrapper import WanVAEWrapper  # noqa
from torchvision.io import write_video

ARR = os.environ.get("AF_ROOT", "/scratch/u6ex/as1748.u6ex/ARRWM")
DEV = "cuda"
STEP_T = float(os.environ.get("MW_STEPT", "0.08"))
STEP_R = np.radians(float(os.environ.get("MW_STEPR", "3.0")))
CAP = os.environ.get("MW_CAP",
      "A first-person view from a small delivery robot driving on a sidewalk "
      "street in a residential area, houses and parked cars, daytime.")
CAP_SOURCE = "MW_CAP" if os.environ.get("MW_CAP") else "runner default"
if os.environ.get("MW_CAP_JSON"):
    cap_path = os.environ["MW_CAP_JSON"]
    with open(cap_path, "r", encoding="utf-8") as fh:
        cap_data = json.load(fh)
    CAP = cap_data.get("combined_analysis") or cap_data.get("caption")
    if not CAP and cap_data.get("chunks"):
        CAP = cap_data["chunks"][0].get("chunk_caption")
    if not CAP:
        raise ValueError(f"no caption text found in MW_CAP_JSON={cap_path}")
    CAP_SOURCE = os.path.abspath(cap_path)
WINDOWS = [int(x) if x.isdigit() else x for x in os.environ.get("MW_WINDOWS", "8,1,2").replace(":", ",").split(",")]
DIRS = os.environ.get("MW_DIRS", "F,B,L,R").replace(":", ",").split(",")
OUT = os.environ.get("MW_OUT", f"{ARR}/logs/eval_final/minwm_smoke")
NUM_LAT = int(os.environ.get("MW_NUMLAT", "20"))   # total latent frames
SEED_LAT = int(os.environ.get("MW_SEED_LAT", "4"))
SEED_FRAMES = 4 * (SEED_LAT - 1) + 1
SEED_VIDEO = os.environ.get("MW_SEED_VIDEO", "")
SEED_NAME = os.environ.get("MW_SEED_NAME", "seed")
MODEL_LABEL = os.environ.get(
    "MW_MODEL_LABEL", "minWM Wan2.1-1.3B Action2V 4-step DMD"
)


def make_viewmats(direction, n_total, n_seed):
    """w2c poses with the released minWM trajectory update convention.

    The released helper rotates the c2w pose first, then translates in the
    newly rotated local frame.  Keeping that order matters for the four
    simultaneous throttle+yaw commands.  The common benchmark's left command
    maps to minWM's released ``j``/negative-yaw trajectory and right maps to
    ``l``/positive yaw; this is an input adapter, never a result relabelling.
    """
    c2w = np.eye(4)
    mats = []
    for i in range(n_total):
        mats.append(np.linalg.inv(c2w))
        if i < n_seed - 1:
            continue                                  # static during seed
        if direction not in ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N", "NOOP"):
            raise ValueError(f"unsupported common action: {direction}")

        yaw = 0.0
        if direction in ("L", "FL", "BL"):
            # Released minWM ``j`` trajectory: negative yaw is visual left.
            yaw = -STEP_R
        elif direction in ("R", "FR", "BR"):
            # Released minWM ``l`` trajectory: positive yaw is visual right.
            yaw = STEP_R
        if yaw:
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, 0.0, s],
                                 [0.0, 1.0, 0.0],
                                 [-s, 0.0, c]])
            c2w[:3, :3] = c2w[:3, :3] @ rotation

        forward = 0.0
        if direction in ("F", "FL", "FR"):
            forward = STEP_T
        elif direction in ("B", "BL", "BR"):
            forward = -STEP_T
        if forward:
            c2w[:3, 3] += c2w[:3, :3] @ np.array([0.0, 0.0, forward])
    return np.stack(mats).astype(np.float32)          # (T,4,4) w2c


def main():
    os.makedirs(OUT, exist_ok=True)
    STAGE = os.environ.get("MW_STAGE", "dmd")
    cfg_map = {
        "dmd": "causal_forcing_dmd_camera.yaml",
        "ode": "causal_ode_camera.yaml",
        "ar_tf": "ar_camera_tf.yaml",
    }
    config = OmegaConf.load(f"Wan21/configs/{cfg_map[STAGE]}")
    default_cfg = OmegaConf.load("Wan21/configs/default_config.yaml")
    config = OmegaConf.merge(default_cfg, config)

    sub = {"dmd": "dmd", "ode": "causal_ode", "ar_tf": "ar_diffusion_tf"}[STAGE]
    ckpt = os.environ.get("MW_CKPT") or f"ckpts/Wan21/Action2V/{sub}/model.pt"
    print(f"[minwm] stage={STAGE} ckpt: {ckpt}", flush=True)
    # The released ODE, CD, and DMD checkpoints all use the causal four-rung
    # inference pipeline. Only the many-step AR teacher uses the diffusion
    # pipeline. This mirrors Wan21/scripts/inference/run_infer_causal_camera.sh.
    PipeCls = (
        CausalInferencePipeline
        if STAGE in ("dmd", "ode")
        else CausalDiffusionInferencePipeline
    )
    if os.environ.get("MW_GUIDE"):
        config.guidance_scale = float(os.environ["MW_GUIDE"])
    if os.environ.get("MW_ATTNSIZE"):
        # widen the rolling KV window so long rollouts never evict context
        # (kills the visible seam at latent 20 = frame 77 on 36-latent runs)
        config.model_kwargs.local_attn_size = int(os.environ["MW_ATTNSIZE"])
    pipeline = PipeCls(config, device=DEV)
    if SEED_LAT <= 0 or SEED_LAT % pipeline.num_frame_per_block:
        raise ValueError(
            f"MW_SEED_LAT={SEED_LAT} must be a positive multiple of minWM "
            f"block size {pipeline.num_frame_per_block}")
    if os.environ.get("MW_STEPS"):
        pipeline.sampling_steps = int(os.environ["MW_STEPS"])
    import time as _t
    _t0 = _t.time()
    state = torch.load(ckpt, map_location="cpu")
    key = "generator_ema" if os.environ.get("MW_EMA") else "generator"
    sd = state[key] if key in state else state
    pipeline.generator.load_state_dict(sd, strict=True)
    if os.environ.get("MW_CPU_T5"):
        # encode the (single, fixed) prompt on CPU and drop the 11GB umt5-xxl
        # so only the 1.3B generator + VAE occupy the GPU
        te = pipeline.text_encoder.float().cpu()
        ids, mask = te.tokenizer([CAP], return_mask=True, add_special_tokens=True)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            context = te.text_encoder(ids, mask)
        for u, v in zip(context, seq_lens):
            u[v:] = 0.0
        _cond = {"prompt_embeds": context.to(DEV, torch.bfloat16)}
        print("[minwm] prompt encoded on CPU; releasing T5", flush=True)

        class _CachedTE(torch.nn.Module):
            def forward(self, text_prompts):
                return {k: v.clone() for k, v in _cond.items()}
        pipeline.text_encoder = _CachedTE()
        del te, state, sd
        import gc; gc.collect()
    pipeline = pipeline.to(device=DEV, dtype=torch.bfloat16)
    vae = pipeline.vae
    if os.environ.get("MW_CHUNK_DECODE"):
        # decode in temporal chunks via the VAE's causal feat-cache instead of
        # one monolithic decode of the full rollout (a 493-frame decode crashed
        # the local GPU with Xid 79)
        _chunk = int(os.environ["MW_CHUNK_DECODE"])

        def _chunked_decode(latent, use_cache=False):
            zs = latent.permute(0, 2, 1, 3, 4)  # [B,T,C,H,W] -> [B,C,T,H,W]
            scale = [vae.mean.to(device=zs.device, dtype=zs.dtype),
                     1.0 / vae.std.to(device=zs.device, dtype=zs.dtype)]
            vae.model.clear_cache()
            outs = []
            for i in range(0, zs.shape[2], _chunk):
                outs.append(vae.model.cached_decode(
                    zs[:, :, i:i + _chunk], scale).float().clamp_(-1, 1).cpu())
            return torch.cat(outs, dim=2).permute(0, 2, 1, 3, 4)

        pipeline.vae.decode_to_pixel = _chunked_decode

    fx = fy = cx = cy = 0.5
    Ks_np = np.array([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]] * NUM_LAT, dtype=np.float32)

    seeds = ([(SEED_NAME, SEED_VIDEO)] if SEED_VIDEO else [
        (f"r{wi:02d}" if isinstance(wi, int) else str(wi),
         os.environ.get("MW_SEED_FMT", f"{ARR}/logs/eval_final/A/pca8_8node/control_test/step05000_r{{wi:02d}}_F_raw.mp4").format(wi=wi))
        for wi in WINDOWS
    ])
    for seed_name, src in seeds:
        if not os.path.isfile(src):
            raise FileNotFoundError(f"seed video not found: {src}")
        r = imageio.get_reader(src)
        _s0 = int(os.environ.get("MW_SEED_START", "0"))   # first seed frame (align generation start with other arms)
        frames = [np.asarray(r.get_data(i)) for i in range(_s0, _s0 + SEED_FRAMES)]
        r.close()
        vid = torch.tensor(np.stack(frames)).permute(3, 0, 1, 2).unsqueeze(0)   # [1,C,T,H,W]
        vid = (vid.float() / 127.5 - 1.0).to(DEV, torch.bfloat16)
        with torch.no_grad():
            init_lat = vae.encode_to_latent(vid).to(DEV, torch.bfloat16)
        seed_lat = init_lat.shape[1]
        if seed_lat != SEED_LAT:
            raise RuntimeError(
                f"{SEED_FRAMES} seed frames encoded to {seed_lat} latents, "
                f"expected {SEED_LAT}")
        num_gen_lat = NUM_LAT - seed_lat
        if num_gen_lat <= 0 or num_gen_lat % pipeline.num_frame_per_block:
            raise ValueError(
                f"MW_NUMLAT={NUM_LAT}: generated latent count ({num_gen_lat}) must be a "
                f"positive multiple of minWM block size {pipeline.num_frame_per_block}")
        print(f"[minwm] {seed_name} seed={src} latents={tuple(init_lat.shape)} ",
              f"generate={num_gen_lat} latents", flush=True)

        for d in DIRS:
            tag = os.environ.get("MW_TAG", "")
            outp = os.path.join(OUT, f"minwm{tag}_{seed_name}_{d}.mp4")
            if os.path.exists(outp):
                continue
            vm = torch.from_numpy(make_viewmats(d, NUM_LAT, seed_lat)).unsqueeze(0).to(DEV, torch.bfloat16)
            Ks = torch.from_numpy(Ks_np).unsqueeze(0).to(DEV, torch.bfloat16)
            noise = torch.randn([1, num_gen_lat, 16, 60, 104], device=DEV, dtype=torch.bfloat16,
                                generator=torch.Generator(DEV).manual_seed(1234))
            run_t0 = _t.time()
            with torch.no_grad():
                video, lat_out = pipeline.inference(
                    noise=noise, text_prompts=[CAP], viewmats=vm, Ks=Ks,
                    return_latents=True, initial_latent=init_lat)
            v = (video[0].permute(0, 2, 3, 1).float().clamp(0, 1) * 255).to(torch.uint8).cpu()
            write_video(outp, v, fps=16)
            if os.environ.get("MW_SAVE_LAT"):
                # generated latents for latent-space scoring (same Wan2.1 VAE space as ours)
                _l = lat_out[0].detach().float().cpu().numpy().astype(np.float16)
                np.savez_compressed(outp.replace(".mp4", "_latents.npz"), latents=_l,
                                    seed_lat=seed_lat, total_lat=NUM_LAT)
            wall_s = _t.time() - run_t0
            gen_frames = max(0, int(v.shape[0]) - SEED_FRAMES)
            meta = {
                "model": MODEL_LABEL,
                "stage": STAGE,
                "config": cfg_map[STAGE],
                "seed_video": os.path.abspath(src),
                "caption": CAP,
                "caption_source": CAP_SOURCE,
                "seed_frames": SEED_FRAMES,
                "seed_latents": SEED_LAT,
                "seed_start_frame": int(os.environ.get("MW_SEED_START", "0")),
                "generation_boundary_real_frame": int(os.environ.get("MW_SEED_START", "0")) + SEED_FRAMES - 1,
                "direction": d,
                "yaw_adapter": "released_minwm_yaw_negated_to_common_convention",
                "camera_pose_update": "released_rotate_then_local_translate",
                "total_latents": NUM_LAT,
                "generated_latents": num_gen_lat,
                "output_frames": int(v.shape[0]),
                "generated_frames": gen_frames,
                "fps": 16,
                "generated_seconds": gen_frames / 16.0,
                "wall_seconds": wall_s,
                "render_fps": gen_frames / wall_s,
                "local_attn_size": int(pipeline.local_attn_size),
            }
            with open(outp + ".json", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
                fh.write("\n")
            print(f"[minwm] saved {outp} frames={v.shape[0]} gen={gen_frames/16:.2f}s "
                  f"wall={wall_s:.1f}s ({gen_frames/wall_s:.2f} fps; +{_t.time()-_t0:.0f}s cum)",
                  flush=True)
    print("[minwm] DONE")


if __name__ == "__main__":
    main()
