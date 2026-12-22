"""Pilot DreamX driver: one item per context with the pilot schedule as a 10-key action sequence (equal weights).
Run from third_party/DreamX-World. Env: DX_WINDOWS, DX_OUT, DX_SEED_DIR, DX_NLAT, DX_CAP, DX_TRAJ_SPEED."""
import hashlib, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sched
KEY = {"F": "w", "L": "j", "R": "l", "FR": "wl", "FL": "wj", "N": " "}
W = [x for x in os.environ["DX_WINDOWS"].split(",") if x]; OUT = os.environ["DX_OUT"]; SD = os.environ["DX_SEED_DIR"]
NLAT = int(os.environ.get("DX_NLAT", "243")); CAP = os.environ["DX_CAP"]; PY = sys.executable
def cseed(c): return (1 + int(hashlib.sha256(c.encode()).hexdigest()[:8], 16)) % (2**31 - 1)   # dreamx_runner.context_seed
os.makedirs(OUT, exist_ok=True)
def seq(c): return [os.environ["PILOT_CONST_CMD"]] if os.environ.get("PILOT_CONST_CMD") else sched.schedule(c)   # calibration: one held command
items = [{"task_id": f"{c}_S", "context_id": c, "image_path": f"{SD}/seed65_{c}_f0.png", "caption": CAP,
          "action_seq": [KEY[k] for k in seq(c)], "action_speed_list": [1] * len(seq(c)), "seed": cseed(c)} for c in W]
jp = os.path.join(OUT, f".items_{os.getpid()}.json"); json.dump(items, open(jp, "w"), indent=1)
cwd = os.getcwd()
cmd = [PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dreamx_ar_lowmem_speed.py"),
       "--config_path", "configs/dreamx-ar/causal_camera_forcing_5b.yaml", "--model_name", f"{cwd}/weights/Wan2.2-TI2V-5B",
       "--transformer_path", "configs/dreamx-ar/", "--base_checkpoint_path", f"{cwd}/weights/DreamX-World-5B/model.safetensors",
       "--data_path", jp, "--output_folder", OUT, "--num_output_frames", str(NLAT), "--fps", "16", "--seed", "1",
       "--color_correction_strength", "1.0", "--chunk_relative"]
t0 = time.time(); rc = subprocess.call(cmd, env=dict(os.environ, PYTHONPATH=cwd, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
print(f"[pilot dreamx] exit {rc} after {time.time()-t0:.0f}s", flush=True)
for it in items:
    v = os.path.join(OUT, f"{it['task_id']}_frame32_seed65_{it['context_id']}_f0.mp4"); l = os.path.join(OUT, f"dreamx_{it['context_id']}_S.mp4")
    if os.path.exists(v) and not os.path.exists(l): os.symlink(os.path.basename(v), l)
sys.exit(rc)
