"""30 s compass fleet for one of OUR DMD checkpoints through the interactive engine, in-process
(model loaded once). Same protocol as the external fleets and the E1 battery:
  32 E1 windows (experiments/e1/scene_shortlist/e1_32_windows.json), seeded from the ride zarr at the
  window offset with 3 real chunks (9 latents) and GT seed actions from the motion mirror; 9 compass
  commands held constant, (throttle, steer) in squashed pca_raw units, |a| = 0.5 as in the E1 recorder
  (F=(0.5,0), R=(0,0.5), L=(0,-0.5), diagonals 0.354 each, N=(0,0)); 8 horizons x 5 chunks = 40 chunks
  = 480 generated frames (30 s @16fps); 4 rungs, Wan decoder, CARN commit as the checkpoint provides
  ('auto'), same chunk-noise stream for every command (engine reset seeds the RNG).
Args: --ckpt --tag --out [--windows csv] [--dirs csv] [--horizons 8] [--horizon_chunks 5]
Outputs <out>/<tag>_<uid>_<dir>.mp4 (seed frames + generated) + .json sidecar; skips existing.
"""
import argparse, json, os, sys, time
import numpy as np, torch
ARR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ARR)
from interactive.engine import EngineConfig, WorldModelEngine, Action
from utils.play_world_model import FrameSink

M = 0.5; Dv = M / 2 ** 0.5
DIRS = {"F": (M, 0.0), "FR": (Dv, Dv), "R": (0.0, M), "BR": (-Dv, Dv), "B": (-M, 0.0), "BL": (-Dv, -Dv), "L": (0.0, -M), "FL": (Dv, -Dv), "N": (0.0, 0.0)}
ROOTS = [os.path.expanduser("~/frodobots"), "/home/ashish/ARRWM_data"]   # <root>/frodobots_encoded, <root>/frodobots_motion

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--windows", default=""); ap.add_argument("--dirs", default=",".join(DIRS))
ap.add_argument("--horizons", type=int, default=8); ap.add_argument("--horizon_chunks", type=int, default=5)
ap.add_argument("--seed_prefill_chunks", type=int, default=3); ap.add_argument("--denoising_steps", type=int, default=4)
ap.add_argument("--decoder", default="wan"); ap.add_argument("--carn_commit", default="auto")
ap.add_argument("--bundle", default="", help="dir of <uid>.pt seed bundles (experiments/e1/build_seed_bundle.py); no zarr/motion/caption mirrors needed")
ap.add_argument("--wan_model_path", default="/home/ashish/Wan2.1/Wan2.1-T2V-1.3B/"); ap.add_argument("--config_path", default=f"{ARR}/configs/action_forcing_phase3_dmd.yaml")
ap.add_argument("--windows_json", default=f"{ARR}/experiments/e1/scene_shortlist/e1_32_windows.json")
a = ap.parse_args()

wins = json.load(open(a.windows_json))
if a.windows: wins = [w for w in wins if w["uid"] in a.windows.split(",")]
dirs = [d for d in a.dirs.split(",") if d]
os.makedirs(a.out, exist_ok=True)

def locate(ride):
    if a.bundle: return f"{a.bundle}/{ride}.zarr-bundle", ""   # placeholder ids only; latents/actions/caption come from the bundle
    for r in ROOTS:
        z = f"{r}/frodobots_encoded/{ride}"
        if os.path.isdir(z): return z, f"{r}/frodobots_motion"
    raise FileNotFoundError(ride)

first_zarr, first_motion = locate(wins[0]["ride"])
if a.bundle: first_zarr = ""   # engine must not try to read a zarr; everything is injected per window
cfg = EngineConfig(ckpt_path=a.ckpt, config_path=a.config_path,
                   wan_model_path=a.wan_model_path, seed_zarr=first_zarr, use_ema=False,
                   precision="bf16", denoising_steps=a.denoising_steps, kv_cache_chunks=7, horizon_chunks=a.horizon_chunks,
                   block_chunks=EngineConfig.block_chunks, seed_prefill_chunks=a.seed_prefill_chunks, device="cuda:0",
                   decoder=a.decoder, compile_mode="off",
                   extra={"carn_commit": a.carn_commit, "decode_same_stream": False, "ladder_mode": "interp",
                          "seed_frame_index": int(wins[0]["offset"]), "motion_root": first_motion,
                          "frame_locked_noise": False, "carn_seam_affine_lambda": 0.0})
t0 = time.time(); eng = WorldModelEngine(cfg)
print(f"[ours] {a.tag}: engine built in {time.time()-t0:.0f}s; weights {eng.p.weights_source}; carn {'on' if eng.reverse_noiser is not None else 'off'}", flush=True)
n_done = 0
for w in wins:
    uid = w["uid"]; zarr, motion = locate(w["ride"])
    todo = [d for d in dirs if not os.path.exists(f"{a.out}/{a.tag}_{uid}_{d}.mp4")]
    if not todo: print(f"[ours] {uid}: all exist", flush=True); continue
    if a.bundle:
        b = torch.load(f"{a.bundle}/{uid}.pt", map_location="cpu", weights_only=False)
        act_path = f"{a.out}/.seed_actions_{uid}.pt"; torch.save(b["seed_actions"].float(), act_path)
        eng.cfg.seed_zarr = f"bundle:{uid}"; eng.cfg.extra["seed_actions"] = act_path; eng.cfg.extra["prompt"] = "bundle"
        eng._seed_latents = b["seed"].float().unsqueeze(0)                     # [1,9,16,60,104]
        eng._prompt_embeds = b["prompt_embeds"].float().unsqueeze(0)           # [1,512,4096]
        seed_frames = eng.reset()
    else:
        eng.cfg.extra["seed_frame_index"] = int(w["offset"]); eng.cfg.extra["motion_root"] = motion
        seed_frames = eng.reset_with_seed(zarr)       # re-reads the seed latents for this ride/offset
    for d in todo:
        thr, ste = DIRS[d]; outp = f"{a.out}/{a.tag}_{uid}_{d}.mp4"
        seed_frames = eng.reset()                     # fresh caches + same RNG seed for every command
        sink = FrameSink(outp, 16.0); sink.add(seed_frames); n_gen = 0; t1 = time.time()
        for _ in range(a.horizons):
            for chunk in eng.generate_horizon(Action(throttle=thr, steer=ste)):
                sink.add(chunk); n_gen += int(chunk.shape[0])
        sink.write(); dt = time.time() - t1; n_done += 1
        json.dump({"model": a.tag, "ckpt": a.ckpt, "window": uid, "ride": w["ride"], "offset": int(w["offset"]), "direction": d,
                   "throttle": thr, "steer": ste, "seed_frames": int(seed_frames.shape[0]), "generated_frames": n_gen,
                   "fps": 16, "gen_seconds": dt, "denoising_steps": a.denoising_steps, "decoder": a.decoder,
                   "carn": eng.reverse_noiser is not None}, open(outp + ".json", "w"), indent=1)
        print(f"[ours] saved {outp} seed={seed_frames.shape[0]} gen={n_gen} frames in {dt:.1f}s (+{time.time()-t0:.0f}s cum)", flush=True)
eng.close(); print(f"[ours] {a.tag} DONE ({n_done} new clips)", flush=True)
