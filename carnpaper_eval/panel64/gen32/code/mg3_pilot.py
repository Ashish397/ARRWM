"""Matrix-Game 3.0 (5B distilled) under the pilot random-command schedule.
Reuses the unchanged paper-1 runner (ARRWM/code_release/baselines/matrixgame3_runner.py) for everything; only the
per-segment action source is replaced: one keyboard key + one mouse yaw value per autoregressive segment
(57 frames first, then 40), taken from sched.cmd_at at the segment's start time. Mouse yaw magnitude PILOT_MG3_CAM
(vendor interactive value 0.1). Turns use mouse yaw, forward uses W, as in the paper-1 mapping."""
import importlib.util, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sched
spec = importlib.util.spec_from_file_location("mg3r", os.environ.get("PILOT_MG3_RUNNER", "/home/ashish/ARRWM/code_release/baselines/matrixgame3_runner.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
CID = os.environ["PILOT_CTX"]; CAM = float(os.environ.get("PILOT_MG3_CAM", "0.1"))
CAM_L = float(os.environ.get("PILOT_MG3_CAM_L", CAM)); CAM_R = float(os.environ.get("PILOT_MG3_CAM_R", CAM))   # per-side mouse yaw (paper 1: L 0.040, R 0.030)
st = {"k": 0, "log": [], "t": []}

def act():
    k = st["k"]; st["k"] += 1; st["t"].append(time.time())
    start = 0 if k == 0 else 57 + 40 * (k - 1)
    c = sched.cmd_at(CID, start / m.FPS)
    yaw = sched.YAW.get(c, 0)
    st["log"].append([k, start, c])
    print(f"[mg3-pilot] segment {k} start frame {start} ({start / m.FPS:.2f} s) cmd {c}", flush=True)
    return {"mouse": torch.tensor([0, yaw * (CAM_L if yaw < 0 else CAM_R)] if yaw else [0, 0]),
            "keyboard": torch.tensor([1, 0, 0, 0, 0, 0] if c in sched.FWD else [0, 0, 0, 0, 0, 0])}

m.mg3ip.get_current_action = act
if os.environ.get("PILOT_MG3_T5CPU"):      # 32 GB card: keep the text encoder on the CPU (prompt is encoded once; output unchanged)
    _Pipe = m.mg3ip.MatrixGame3Pipeline
    def _mk(*a, **k): k["t5_cpu"] = True; return _Pipe(*a, **k)
    m.mg3ip.MatrixGame3Pipeline = _mk
    print("[mg3-pilot] text encoder on CPU", flush=True)
torch.cuda.reset_peak_memory_stats()
m.main()
t = st["t"]; d = [b - a for a, b in zip(t[1:], t[2:])]          # wall per 40-frame segment, first (57-frame) one excluded
info = {"context": CID, "cam": CAM, "cam_l": CAM_L, "cam_r": CAM_R, "fps": m.FPS, "segments": st["log"], "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
        "seg_wall_s_median": (sorted(d)[len(d) // 2] if d else None),
        "steady_state_rtf": ((40 / m.FPS) / sorted(d)[len(d) // 2] if d else None)}
json.dump(info, open(os.path.join(m.OUT, f"pilot_{CID}.json"), "w"), indent=1)
print("[mg3-pilot] DONE " + json.dumps({k: v for k, v in info.items() if k != "segments"}), flush=True)
