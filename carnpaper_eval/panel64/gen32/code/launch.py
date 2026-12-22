"""Pilot launcher: run an existing baseline runner unchanged except that the command 'S' means the pilot's random
schedule (sched.py) for the single context in *_WINDOWS. Usage: launch.py <lingbot|mg2|minwm> <runner.py>"""
import importlib.util, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sched

kind, path = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("pilot_runner", path)
m = importlib.util.module_from_spec(spec); sys.modules["pilot_runner"] = m
spec.loader.exec_module(m)
assert len(m.WINDOWS) == 1 and m.DIRS == ["S"], (m.WINDOWS, m.DIRS)
CID = str(m.WINDOWS[0])
print(f"[pilot] {kind} context {CID} schedule {','.join(sched.schedule(CID))}", flush=True)

if kind == "lingbot":      # per-frame c2w poses, 16 fps; same update as the runner's make_poses
    def make_poses(direction, n):
        c2w = np.eye(4); mats = []
        for i in range(n):
            mats.append(c2w.copy())
            c = sched.cmd_at(CID, i / 16.0)
            d = np.eye(4); yaw = sched.YAW.get(c, 0)
            if yaw:
                deg = os.environ.get('PILOT_LB_STEPR_L' if yaw < 0 else 'PILOT_LB_STEPR_R')
                a = yaw * (np.radians(float(deg)) if deg else m.STEP_R)
                d[0, 0] = np.cos(a); d[0, 2] = np.sin(a); d[2, 0] = -np.sin(a); d[2, 2] = np.cos(a)
            d[2, 3] = sched.FWD.get(c, 0) * m.STEP_T
            c2w = c2w @ d
        return np.stack(mats).astype(np.float32)
    m.make_poses = make_poses
elif kind == "mg2":        # per-frame keyboard/mouse, 25 fps
    import torch
    def make_actions(direction, num_frames):
        kb = torch.zeros(num_frames, m.KDIM); ms = torch.zeros(num_frames, 2)
        for i in range(num_frames):
            c = sched.cmd_at(CID, i / 25.0)
            kb[i, 0] = sched.FWD.get(c, 0); ms[i, 1] = sched.YAW.get(c, 0) * float(os.environ.get("PILOT_MG_CAM", m.CAM))
        return kb, ms
    m.make_actions = make_actions
elif kind == "minwm":      # one pose per latent frame (0.25 s); same update order as the runner's make_viewmats
    def make_viewmats(direction, n_total, n_seed):
        c2w = np.eye(4); mats = []
        for i in range(n_total):
            mats.append(np.linalg.inv(c2w))
            if i < n_seed - 1:
                continue
            c = sched.cmd_at(CID, (i - (n_seed - 1)) * 0.25)
            yaw = sched.YAW.get(c, 0) * m.STEP_R
            if yaw:
                cs, s = np.cos(yaw), np.sin(yaw)
                c2w[:3, :3] = c2w[:3, :3] @ np.array([[cs, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, cs]])
            fwd = sched.FWD.get(c, 0) * m.STEP_T
            if fwd:
                c2w[:3, 3] += c2w[:3, :3] @ np.array([0.0, 0.0, fwd])
        return np.stack(mats).astype(np.float32)
    m.make_viewmats = make_viewmats
else:
    raise SystemExit(f"unknown kind {kind}")
m.main()
