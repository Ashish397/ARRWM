"""TEACHER-FORCED (GT-context, GT-action) 14e ODE-distill dataset generator.

Records the teacher EXACTLY the way 14e was itself trained, which is also how
minWM records its causal-ODE data:

  configs/causal_lora_diffusion_teacher_v14e.yaml
      teacher_forcing: true                 -> clean_x = GT latents
      noise_augmentation_max_timestep: 0    -> aug_t = None (context is clean)
  trainer/causal_diffusion_teacher_train.py:6-7
      "Per-block independent timestep sampling"
      "Teacher forcing: model sees clean context (clean_x + aug_t)"
  third_party/minWM/Wan21/get_causal_ode_data_prope.py:91-133
      whole clip denoised from noise, clean_x = GT for every step, one
      timestep across all frames, snapshots at a fixed rung grid.

So: ONE packed pass over the whole window. Every frame is noisy at the same
timestep at each solver step, and block-causal attention lets each block read
the clean GT blocks before it through ``clean_x``. There is no KV cache, no
chunk-by-chunk commit, and no seed prefix -- every block gets GT context.
Per-block independent timesteps are NOT applied here: they arise at STUDENT
training time, when the trainer gathers a per-block index from the stored
snapshots (af_model/ode_regression.py, _get_random_blockwise_index).

ACTIONS ARE GROUND TRUTH. The committed-context dir8n recording overwrites the
action stream with a constant compass command, which is coherent there because
the context is the teacher's own generation under that command. Here the
context is real video, so the actions must be the real ones that produced it.
One chain per window, not nine.

GEOMETRY (v14d's contract, widened from 21 to GL_FRAMES):
    clean_x = zarr[o             : o + F]          # GT context
    noisy   = zarr[o + NFB       : o + NFB + F]    # what the teacher generates
    span    = NFB + F
The clean window is the noisy window shifted back ONE chunk, so a noisy block
never sees its own answer through the clean-attention path.

Output (the v14 legacy layout that af_utils/dataset.py consumes):
    trajectory [n_snap, F, C, H, W] fp16, z_noisy [F,2], z_clean [F,2],
    zarr_path, window_offset, noise_seed, context="gt", actions="gt"

Env: GL_CONFIG GL_CKPT GL_POOL GL_OUT GL_MANIFEST GL_NUM GL_SHARD GL_NSHARDS
     GL_MOTION_ROOT GL_STEPS(20) GL_FRAMES(27) GL_TF_BATCH(1)
"""
import os, json, time
os.environ.setdefault("WORLD_SIZE", "1"); os.environ.setdefault("RANK", "0"); os.environ.setdefault("LOCAL_RANK", "0")
import torch

ARR = os.environ.get("GL_ARR", "/scratch/u6ex/as1748.u6ex/ARRWM")
CONFIG = os.environ.get("GL_CONFIG", f"{ARR}/configs/causal_lora_diffusion_teacher_v14e.yaml")
CKPT = os.environ.get("GL_CKPT", f"{ARR}/logs/v14e_pca8_raw/causal_lora_step0005000.pt")
POOL = os.environ.get("GL_POOL", f"{ARR}/paper_assets/v14e_train_windows_10k.json")
OUT = os.environ.get("GL_OUT", "/tmp/v14e_tf")
MANIFEST = os.environ.get("GL_MANIFEST", "")
MOTION_ROOT = os.environ.get("GL_MOTION_ROOT", "")
# The teacher config pins u6ex paths. The trainer constructor builds a
# dataloader (and hence a ride manifest) from cfg.encoded_root/caption_root
# before we ever touch it, so these must be overridden or it dies on a
# PermissionError against the other project.
ENCODED_ROOT = os.environ.get("GL_ENCODED_ROOT", "")
CAPTION_ROOT = os.environ.get("GL_CAPTION_ROOT", "")
# The trainer constructor also builds a train dataloader from
# cfg.train_window_manifest, and raises if no window matches a ride in the
# manifest. Point it at the same pool we record from so the two agree.
TRAIN_WINDOWS = os.environ.get("GL_TRAIN_WINDOWS", "")
# default_config.yaml pins wan_model_path to a u6ex scratch dir; the base Wan
# weights are staged elsewhere here.
WAN_ROOT = os.environ.get("GL_WAN_ROOT", "")
NUM = int(os.environ.get("GL_NUM", "100000"))
SHARD = int(os.environ.get("GL_SHARD", "0"))
NSHARDS = int(os.environ.get("GL_NSHARDS", "1"))
STEPS = int(os.environ.get("GL_STEPS", "20"))
assert STEPS == 20, "SNAPSHOT grid below is only valid for the 20-step schedule"
NFB = 3
FRAMES = int(os.environ.get("GL_FRAMES", "27"))     # 9 seed + 18 generated
assert FRAMES % NFB == 0, "GL_FRAMES must be a whole number of chunks"
SPAN = NFB + FRAMES                                  # clean lead-in + window
TF_BATCH = int(os.environ.get("GL_TF_BATCH", "1"))
assert TF_BATCH >= 1

# ODE-step values to snapshot, in gen_lmdb.py's vocabulary: 0 = the initial
# noise, k = the state after solver step k, -1 = the final x0. This is the
# positional twin of AF_SNAPSHOT_STEPS="0,15,18,19,-1", which the trainer uses
# to map random_steps=[0,15,18,19] onto stored slots and the last slot onto the
# regression target.
SNAPSHOT_STEPS = [0, 15, 18, 19, -1]


def snapshot_indices(n_steps):
    """ODE-step values -> the solver indices at which to store."""
    return [n_steps if s == -1 else int(s) for s in SNAPSHOT_STEPS]


def main():
    from omegaconf import OmegaConf
    from trainer.causal_diffusion_teacher_train import CausalLoRADiffusionTrainer
    from utils.zarr_dataset import ZarrRideDataset
    from utils.scheduler import FlowMatchScheduler
    from gen_lmdb import window_noise_seed

    os.makedirs(OUT, exist_ok=True)
    cfg = OmegaConf.merge(OmegaConf.load(f"{ARR}/configs/default_config.yaml"),
                          OmegaConf.load(CONFIG))
    os.environ["ARRWM_ACTION_ENCODER"] = str(cfg.get("teacher_action_encoder", "pca_raw"))
    if MOTION_ROOT:
        cfg.motion_root = MOTION_ROOT
    if ENCODED_ROOT:
        cfg.encoded_root = ENCODED_ROOT
    if CAPTION_ROOT:
        cfg.caption_root = CAPTION_ROOT
    if TRAIN_WINDOWS:
        cfg.train_window_manifest = TRAIN_WINDOWS
    if WAN_ROOT:
        cfg.wan_model_path = WAN_ROOT
    _scratch = f"{OUT}/.gen_scratch_s{SHARD}"
    os.makedirs(_scratch, exist_ok=True)
    # COPY the manifest cache per shard: build_ride_manifest rewrites it when it
    # judges it stale, and torch.save follows symlinks -- every shard would
    # otherwise write ~21 GB over the shared original at once.
    if MANIFEST and os.path.exists(MANIFEST):
        _mc = f"{_scratch}/.ride_manifest.pt"
        if not os.path.exists(_mc):
            import shutil
            _t = f"{_mc}.tmp{os.getpid()}"
            shutil.copyfile(MANIFEST, _t); os.replace(_t, _mc)
    cfg.logdir = _scratch; cfg.auto_resume = False; cfg.control_test = False
    cfg.save_checkpoints = False; cfg.stop_at_step = 0
    trainer = CausalLoRADiffusionTrainer(cfg)
    trainer.config.resume_from = CKPT; trainer.start_step = 0
    trainer._maybe_resume()
    trainer._offload_training_state()
    from torch.nn.parallel import DistributedDataParallel as DDP
    wrapper = trainer.model.module if isinstance(trainer.model, DDP) else trainer.model
    wrapper.eval()
    cm = wrapper.model
    if hasattr(cm, "base_model"):
        cm = cm.base_model.model
    cm.block_mask = None
    device, dtype = trainer.device, trainer.dtype

    # The wrapper's _base_seq_len is hardcoded to 32760 = 21*1560, i.e. the
    # frame count 14e trained at. We record GL_FRAMES (27) in one packed pass,
    # so the sequence budget has to be resized or _forward_train trips
    # `seq_lens.max() <= seq_len + num_frames_local * a_per_f`.
    _apf = 1 if trainer.action_token_projection is not None else 0
    wrapper.seq_len = FRAMES * (1560 + _apf)
    wrapper._base_seq_len = FRAMES * 1560
    print(f"[tf] seq_len set to {wrapper.seq_len} for {FRAMES} frames "
          f"(action tokens per frame={_apf})", flush=True)

    pool = json.load(open(POOL))
    if isinstance(pool, dict):
        pool = pool["windows"]
    windows = pool[SHARD::NSHARDS][:NUM]
    snaps = snapshot_indices(STEPS)
    print(f"[tf] shard {SHARD}/{NSHARDS}: {len(windows)} windows, frames={FRAMES}, "
          f"span={SPAN}, steps={STEPS}, snapshots at ode-steps {snaps}", flush=True)

    mpath = f"{_scratch}/.ride_manifest.pt" if MANIFEST else MANIFEST
    manifest = torch.load(mpath, map_location="cpu")
    rides = manifest["rides"] if isinstance(manifest, dict) else manifest
    pe_by_zarr = {r["zarr_path"]: r["prompt_embeds"] for r in rides}
    pool_zarrs = {w["zarr_path"] for w in windows}
    rides_for_ds, n_lat_by_zarr = [], {}
    for r in rides:
        if r["zarr_path"] not in pool_zarrs:
            continue
        n_lat = int(r["n_latent_frames"])
        rides_for_ds.append({"zarr_path": r["zarr_path"],
                             "prompt_embeds": r["prompt_embeds"],
                             "attrs": r.get("attrs", {}),
                             "n_latent_frames": n_lat})
        n_lat_by_zarr[r["zarr_path"]] = n_lat
    z_ds = ZarrRideDataset.from_manifest(
        rides_data=rides_for_ds,
        motion_root=str(MOTION_ROOT or cfg.get("motion_root")),
        ss_vae_checkpoint=str(cfg.ss_vae_checkpoint),
        device="cpu", ss_vae_device=str(device))
    action_dims = list(cfg.get("action_dims", [0, 1]))

    sched = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    sched.set_timesteps(num_inference_steps=STEPS, denoising_strength=1.0)
    sched.sigmas = sched.sigmas.to(device)

    qa = open(f"{OUT}/qa_shard{SHARD}.jsonl", "a")
    n_done = n_skip = 0
    for w in windows:
        zp, off = w["zarr_path"], int(w.get("offset", w.get("start")))
        ts_id = os.path.basename(zp).replace(".zarr", "")
        dst = f"{OUT}/{ts_id}_o{off:05d}.pt"
        if os.path.exists(dst):
            continue
        cap = min(n_lat_by_zarr.get(zp, 0), int(w.get("n_latent_frames", 1 << 30)))
        if zp not in pe_by_zarr or off + SPAN > cap:
            n_skip += 1
            continue

        # GT context: the window shifted back one chunk (v14 label-leak fix).
        clean_x = ZarrRideDataset.load_latent_chunk(zp, off, off + FRAMES) \
            .unsqueeze(0).to(device, torch.float32)
        if int(clean_x.shape[1]) != FRAMES:
            n_skip += 1
            print(f"[tf] SKIP {ts_id}_o{off:05d} (short zarr read)", flush=True)
            continue
        pe = pe_by_zarr[zp].unsqueeze(0).to(device, dtype)
        z_win = z_ds.encode_z_actions_window(zp, n_lat_by_zarr[zp], off, off + SPAN)
        z_all = z_win[:, action_dims].float().to(device, dtype).view(1, SPAN, -1)[..., :2]
        z_clean = z_all[:, :FRAMES]              # actions of the clean window
        z_noisy = z_all[:, NFB:NFB + FRAMES]     # actions of the generated window

        cond = trainer._build_conditional(pe, z_noisy, z_clean, num_frames=FRAMES)
        seed = window_noise_seed(ts_id, off)
        g = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFF)
        C, H, W_ = clean_x.shape[2], clean_x.shape[3], clean_x.shape[4]
        lat = torch.randn([1, FRAMES, C, H, W_], dtype=torch.float32,
                          device=device, generator=g)

        t0 = time.time()
        store = {}
        if 0 in snaps:
            store[0] = lat[0].detach().to(torch.float16).cpu()
        with torch.no_grad():
            for si, t in enumerate(sched.timesteps):
                ts = t * torch.ones([1, FRAMES], device=device, dtype=torch.float32)
                with torch.amp.autocast(device_type="cuda", dtype=dtype):
                    out = wrapper(lat, cond, ts, clean_x=clean_x, aug_t=None)
                flow = out[0] if isinstance(out, (tuple, list)) else out
                lat = sched.step(flow.flatten(0, 1), ts.flatten(0, 1),
                                 lat.flatten(0, 1)).unflatten(dim=0, sizes=flow.shape[:2])
                if (si + 1) in snaps:
                    store[si + 1] = lat[0].detach().to(torch.float16).cpu()

        traj = torch.stack([store[k] for k in snaps])       # [n_snap, F, C, H, W]
        x0 = traj[-1].float()
        stats = {"mean": float(x0.mean()), "std": float(x0.std())}
        _tmp = f"{dst}.tmp{os.getpid()}"
        torch.save({"trajectory": traj,
                    "z_noisy": z_noisy[0].cpu(), "z_clean": z_clean[0].cpu(),
                    "zarr_path": zp, "ride_ts": ts_id, "window_offset": off,
                    "noise_seed": int(seed), "snapshot_steps": SNAPSHOT_STEPS,
                    "num_frames": FRAMES, "context_frames": NFB,
                    "context": "gt", "actions": "gt",
                    "teacher_stats": stats}, _tmp)
        os.rename(_tmp, dst)
        qa.write(json.dumps({"w": f"{ts_id}_o{off}", **stats}) + "\n"); qa.flush()
        n_done += 1
        print(f"[tf] {ts_id}_o{off:05d} ({time.time()-t0:.1f}s)", flush=True)
    qa.close()
    print(f"[tf] shard done: {n_done} written, {n_skip} skipped", flush=True)


if __name__ == "__main__":
    main()
