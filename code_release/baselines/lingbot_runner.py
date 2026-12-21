"""LingBot-World-V2-1.3B-Causal-Fast on OUR eval seeds with compass commands.

Single-image conditioning: canonical real-video frame 32, supplied as frame
zero of the model input (hence the ``_f0.png`` filename). The model is pose-driven
(c2w OpenCV camera poses + intrinsics per frame; its wasd_action file is not
read by the released pipeline). Compass commands are held constant for the
whole rollout, composed per frame exactly as the minWM runner does:
  F/B   = +/- LB_STEPT along the camera z axis per frame
  L/R   = +/- LB_STEPR degrees of yaw per frame (turn in place)
  diagonals = translation and yaw together; N = identity pose every frame.
Env: LB_WINDOWS "0,1,..." (default all 32), LB_DIRS "F,FR,R,BR,B,BL,L,FL,N",
LB_FRAMES (default 493 -> 124 latents, 1 seed + 492 generated @16fps),
LB_OUT, LB_STEPT (0.25), LB_STEPR (0.75 deg), LB_SEED (1), LB_CAP,
LB_OFFLOAD (0/1, default 0 = keep the DiT resident), LB_CKPT, LB_ASSETS.
Run with cwd = third_party/lingbot-world-v2. Model is loaded ONCE.
Outputs <LB_OUT>/lingbot_rNN_D.mp4 @16fps + per-video wall time printed.
"""
import os, sys, time, json
import hashlib
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
import wan  # noqa: E402
from wan.configs import WAN_CONFIGS  # noqa: E402
from wan.utils.utils import save_video  # noqa: E402

ARR = os.environ.get("AF_ROOT", "/home/ashish/ARRWM")
ALL_DIRS = ["F", "FR", "R", "BR", "B", "BL", "L", "FL", "N"]
WINDOWS = [x for x in os.environ.get("LB_WINDOWS", ",".join(f"r{i:02d}" for i in range(32))).replace(":", ",").split(",") if x]
SEED_DIR = os.environ.get("LB_SEED_DIR", f"{ARR}/analysis/eval_final/seed65")
DIRS = os.environ.get("LB_DIRS", ",".join(ALL_DIRS)).replace(":", ",").split(",")
FRAMES = int(os.environ.get("LB_FRAMES", "493"))
OUT = os.environ.get("LB_OUT", f"{ARR}/logs/eval_final/fleet30s/lingbot")
STEP_T = float(os.environ.get("LB_STEPT", "0.25"))
STEP_R = np.radians(float(os.environ.get("LB_STEPR", "0.75")))
SEED = int(os.environ.get("LB_SEED", "1"))
OFFLOAD = os.environ.get("LB_OFFLOAD", "0") == "1"
CKPT = os.environ.get("LB_CKPT", os.path.join(os.getcwd(), "weights/lingbot-world-v2-1.3b-causal-fast"))
ASSETS = os.environ.get("LB_ASSETS", os.path.join(os.getcwd(), "weights/assets"))
CAP = os.environ.get("LB_CAP",
      "A first-person view from a small delivery robot driving on a sidewalk "
      "street in a residential area, houses and parked cars, daytime.")
# intrinsics of the released 832x480 examples (fx, fy, cx, cy)
K_ROW = np.array([502.9116, 503.10812, 415.77786, 239.77779], dtype=np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_poses(direction, n):
    """c2w 4x4 OpenCV poses (x right, y down, z forward), identity at frame 0."""
    if direction not in ALL_DIRS:
        raise ValueError(f"unmapped direction {direction!r}")
    fwd = {"F": 1, "FR": 1, "FL": 1, "B": -1, "BR": -1, "BL": -1}.get(direction, 0)
    # c2w composition: a NEGATIVE angle about +y (OpenCV, y down) turns the camera LEFT;
    # verified on the a00 smoke clip by optical-flow sign against DreamX's look-left key.
    yaw = {"L": -1, "FL": -1, "BL": -1, "R": 1, "FR": 1, "BR": 1}.get(direction, 0)
    c2w = np.eye(4); mats = []
    for i in range(n):
        mats.append(c2w.copy())
        d = np.eye(4)
        if yaw:
            a = yaw * STEP_R
            d[0, 0] = np.cos(a); d[0, 2] = np.sin(a)
            d[2, 0] = -np.sin(a); d[2, 2] = np.cos(a)
        d[2, 3] = fwd * STEP_T
        c2w = c2w @ d
    return np.stack(mats).astype(np.float32)


def write_action_dir(direction, n, path):
    os.makedirs(path, exist_ok=True)
    np.save(os.path.join(path, "poses.npy"), make_poses(direction, n))
    np.save(os.path.join(path, "intrinsics.npy"), np.tile(K_ROW, (n, 1)))
    w = np.zeros((n, 4), dtype=np.int32)
    if direction in ("F", "FR", "FL"): w[:, 0] = 1
    if direction in ("B", "BR", "BL"): w[:, 1] = 1
    np.save(os.path.join(path, "wasd_action.npy"), w)
    np.save(os.path.join(path, "action.npy"), w)


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = WAN_CONFIGS["i2v-1.3B"]
    print(f"[lingbot] loading {CKPT} (assets {ASSETS}) offload={OFFLOAD}", flush=True)
    pipe = wan.WanI2VCausal(config=cfg, checkpoint_dir=CKPT, device_id=0, rank=0,
                            t5_fsdp=False, dit_fsdp=False, use_sp=False, t5_cpu=False,
                            convert_model_dtype=False, local_attn_size=18, sink_size=6,
                            infer_mode="causal_fast", assets_dir=ASSETS)
    # Fleet shards share OUT; keep each process's pose files private so one
    # shard cannot truncate a direction file while another is loading it.
    act_root = os.path.join(OUT, f".actions_{os.getpid()}")
    t_start = time.time()
    for wi in WINDOWS:
        seed_path = f"{SEED_DIR}/seed65_{wi}_f0.png"
        img = Image.open(seed_path).convert("RGB")
        for d in DIRS:
            outp = os.path.join(OUT, f"lingbot_{wi}_{d}.mp4")
            if os.path.exists(outp):
                print(f"[lingbot] exists {outp}"); continue
            act = os.path.join(act_root, d)
            write_action_dir(d, FRAMES, act)
            # with offload_model=True the vendor pipeline parks the DiT (and VAE) on CPU at the end of
            # a generation and never restores them (their generate.py runs one clip per process)
            _dev = torch.device("cuda:0")
            for _m in (getattr(pipe, "model", None), getattr(getattr(pipe, "vae", None), "model", None)):
                if _m is not None: _m.to(_dev)
            t0 = time.time()
            video = pipe.generate(CAP, img, action_path=act, chunk_size=4, max_area=480 * 832,
                                  frame_num=FRAMES, shift=cfg.sample_shift, seed=SEED,
                                  offload_model=OFFLOAD, max_attention_size=None)
            dt = time.time() - t0
            save_video(tensor=video[None], save_file=outp, fps=cfg.sample_fps, nrow=1,
                       normalize=True, value_range=(-1, 1))
            n = int(video.shape[1])
            print(f"[lingbot] saved {outp} frames={n} gen={dt:.1f}s (+{time.time()-t_start:.0f}s cum)", flush=True)
            with open(outp + ".json", "w") as f:
                json.dump({"model": "LingBot-World-V2-1.3B-Causal-Fast", "window": wi, "direction": d,
                           "frames": n, "fps": cfg.sample_fps, "gen_seconds": dt,
                           "step_t": STEP_T, "step_r_deg": float(np.degrees(STEP_R)), "seed": SEED,
                           "seed_image": os.path.abspath(seed_path), "seed_sha256": sha256(seed_path),
                           "generation_boundary_real_frame": int(os.environ.get("EVAL_REAL_FRAME", "0")),
                           "caption": CAP}, f, indent=1)
            del video; torch.cuda.empty_cache()
    print("[lingbot] DONE", flush=True)


if __name__ == "__main__":
    main()
