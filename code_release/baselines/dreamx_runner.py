"""DreamX-World-5B (autoregressive, 4-step) on OUR eval seeds with compass commands.

Single-image conditioning: canonical real-video frame 32, supplied as frame
zero of the model input (hence the ``_f0.png`` filename) and resized by the
vendor script to its fixed 704x1280. Commands use the released keyboard interface held for
the whole clip at the released default speed (1.5: 0.075 units/frame
translation, 1.5 deg/frame yaw):
  F "w", B "s", L "j" (look left), R "l" (look right),
  FR "wl", FL "wj", BR "sl", BL "sj", N " " (stay still).
The vendor main() loads the model once and loops over a JSON item list, so
this runner writes the list and invokes interactive/external_models/
dreamx_ar_lowmem.py (streaming VAE decode; the stock decode OOMs on 32 GB).
Env: DX_WINDOWS (default all 32), DX_DIRS "F,FR,R,BR,B,BL,L,FL,N",
DX_NLAT (latent frames, default 123 -> 489 pixel frames @16fps), DX_OUT,
DX_SEED (1), DX_CAP, DX_PYTHON.
Run with cwd = third_party/DreamX-World.
Outputs <DX_OUT>/dreamx_rNN_D.mp4 (symlink to the vendor-named file).
"""
import os, sys, json, subprocess, time, hashlib

ARR = os.environ.get("AF_ROOT", "/home/ashish/ARRWM")
ALL_DIRS = ["F", "FR", "R", "BR", "B", "BL", "L", "FL", "N"]
KEYS = {"F": "w", "B": "s", "L": "j", "R": "l", "FR": "wl", "FL": "wj", "BR": "sl", "BL": "sj", "N": " "}
WINDOWS = [x for x in os.environ.get("DX_WINDOWS", ",".join(f"r{i:02d}" for i in range(32))).replace(":", ",").split(",") if x]
SEED_DIR = os.environ.get("DX_SEED_DIR", f"{ARR}/analysis/eval_final/seed65")
DIRS = os.environ.get("DX_DIRS", ",".join(ALL_DIRS)).replace(":", ",").split(",")
NLAT = int(os.environ.get("DX_NLAT", "123"))
OUT = os.environ.get("DX_OUT", f"{ARR}/logs/eval_final/fleet30s/dreamx")
SEED = int(os.environ.get("DX_SEED", "1"))
PY = os.environ.get("DX_PYTHON", os.path.expanduser("~/miniconda3/envs/flash/bin/python"))
CAP = os.environ.get("DX_CAP",
      "A first-person view from a small delivery robot driving on a sidewalk "
      "street in a residential area, houses and parked cars, daytime.")


def context_seed(context_id, base_seed=SEED):
    """Stable action-independent seed for one context.

    Every action branch from a context must share its stochastic path, while
    sharding, resume order, and dataset-prefixed IDs must not change it.
    """
    digest = hashlib.sha256(str(context_id).encode("utf-8")).digest()
    return (int(base_seed) + int.from_bytes(digest[:4], "big")) % (2**31 - 1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    items = []
    for wi in WINDOWS:
        for d in DIRS:
            if d not in KEYS:
                raise ValueError(f"unmapped direction {d!r}")
            items.append({"task_id": f"{wi}_{d}", "context_id": wi,
                          "image_path": f"{SEED_DIR}/seed65_{wi}_f0.png",
                          "caption": CAP, "action_seq": [KEYS[d]], "action_speed_list": [1],
                          "seed": context_seed(wi)})
    # Four fleet shards share OUT.  A process-specific manifest prevents them
    # from truncating/interleaving one another's JSON during concurrent load.
    jpath = os.path.join(OUT, f".items_{os.getpid()}.json")
    with open(jpath, "w", encoding="utf-8") as stream:
        json.dump(items, stream, indent=1)
        stream.write("\n")
    cwd = os.getcwd()
    cmd = [PY, f"{ARR}/interactive/external_models/dreamx_ar_lowmem.py",
           "--config_path", "configs/dreamx-ar/causal_camera_forcing_5b.yaml",
           "--model_name", f"{cwd}/weights/Wan2.2-TI2V-5B",
           "--transformer_path", "configs/dreamx-ar/",
           "--base_checkpoint_path", f"{cwd}/weights/DreamX-World-5B/model.safetensors",
           "--data_path", jpath, "--output_folder", OUT,
           "--num_output_frames", str(NLAT), "--fps", "16", "--seed", str(SEED),
           "--color_correction_strength", "1.0", "--chunk_relative"]
    env = dict(os.environ, PYTHONPATH=cwd, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print("[dreamx]", " ".join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, env=env)
    print(f"[dreamx] vendor main exit {rc} after {time.time()-t0:.0f}s", flush=True)
    for it in items:
        wi, d = it["task_id"].rsplit("_", 1)
        parent = os.path.basename(os.path.dirname(it["image_path"]))
        base = os.path.splitext(os.path.basename(it["image_path"]))[0]
        vendor = os.path.join(OUT, f"{it['task_id']}_{parent}_{base}.mp4")
        link = os.path.join(OUT, f"dreamx_{wi}_{d}.mp4")
        if os.path.exists(vendor) and not os.path.exists(link):
            os.symlink(os.path.basename(vendor), link)
        if os.path.exists(vendor):
            with open(link + ".json", "w") as f:
                json.dump({"model": "DreamX-World-5B", "window": wi, "direction": d,
                           "seed_image": os.path.abspath(it["image_path"]),
                           "seed_sha256": sha256(it["image_path"]),
                           "generation_boundary_real_frame": int(os.environ.get("EVAL_REAL_FRAME", "0")),
                           "action_keys": KEYS[d], "seed": int(it["seed"]),
                           "seed_rule": "base + first32bits(sha256(context_id)), modulo 2^31-1",
                           "latent_frames": NLAT,
                           "fps": 16, "caption": CAP}, f, indent=1)
    print("[dreamx] DONE", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
