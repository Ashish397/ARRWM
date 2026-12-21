"""CARN commit ablation: 8 rollouts = 4 E1 video seeds x 2 checkpoints.

A: recovery_base step-1000, CARN inference ON  (as shipped)
B: no_commit  j6186525 step-1000, CARN inference OFF (matches its training)

ONE engine build per checkpoint; seeds swapped in-process via reset_with_seed.
Identical seed latents, frame-locked noise and action script across all 8.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path("/home/ashish/ARRWM")
sys.path.insert(0, str(REPO))

from interactive.engine import (Action, EngineConfig,  # noqa: E402
                                WorldModelEngine)


class Mp4Writer:
    """Stream uint8 [H,W,3] frames straight to ffmpeg.

    The engine's decoder can emit an off-shape chunk; rather than letting
    np.stack blow up at the end we resize those and count them.
    """

    def __init__(self, path, w=832, h=480, fps=16.0):
        import subprocess
        self.w, self.h, self.odd = w, h, 0
        self.p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def add(self, arr):
        import numpy as _np
        for f in arr:
            if f.shape[:2] != (self.h, self.w):
                self.odd += 1
                from PIL import Image
                f = _np.asarray(Image.fromarray(f).resize((self.w, self.h)))
            self.p.stdin.write(_np.ascontiguousarray(f, dtype=_np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        return self.odd

SC = Path("/tmp/claude-1000/-home-ashish-ARRWM/ef97e9f3-c293-46ef-825f-30128b8d4535/scratchpad")
OUT = REPO / "interactive" / "carn_ablation_out"
SEEDS = ["a00", "b40", "m33", "u37"]
HORIZONS = 10

CKPTS = {
    "base_carnON": dict(
        ckpt="/home/ashish/isambard_weights_august26/phase3_rolling/"
             "dmd10k_phase3_rolling_recovery_base_from_noaux_parent_gbs16_3008/"
             "dmd10k_phase3_rolling_recovery_base_from_noaux_parent_gbs16_3008_j6186195/"
             "keep/phase1_step0001000.pt.lean.pt",
        carn="on"),
    "nocommit_carnOFF": dict(ckpt=str(SC / "no_commit_s1000.lean.pt"), carn="off"),
}


def make_cfg(ckpt, carn, seed_video):
    return EngineConfig(
        ckpt_path=ckpt,
        config_path=str(REPO / "configs/action_forcing_phase3_dmd.yaml"),
        wan_model_path="/home/ashish/Wan2.1/Wan2.1-T2V-1.3B/",
        seed_zarr=str(seed_video),
        use_ema=False, precision="bf16", denoising_steps=4,
        kv_cache_chunks=7, horizon_chunks=6, seed_prefill_chunks=7,
        device="cuda:0", decoder="taew2_1", compile_mode="off",
        extra={"carn_commit": carn, "frame_locked_noise": True,
               "seed_video_start_s": 0.0, "seed_video_fisheye": 0.0,
               "seed_video_crop": "bottom"},
    )


def frame_metrics(fr):
    """Per-frame contrast/detail on a uint8 [H,W,3] frame."""
    g = fr.astype(np.float32).mean(2)
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    return dict(std=float(g.std()), mean=float(g.mean()),
                grad=float(0.5 * (gx + gy)))


def main():
    t_start = time.perf_counter()
    rows = []
    total = len(CKPTS) * len(SEEDS)
    done = 0
    for arm, spec in CKPTS.items():
        print(f"\n########## BUILD {arm} (carn={spec['carn']})", flush=True)
        tb = time.perf_counter()
        eng = WorldModelEngine(make_cfg(spec["ckpt"], spec["carn"],
                                        SC / "seeds" / f"seed_{SEEDS[0]}.mp4"))
        print(f"[build] {arm} ready in {time.perf_counter() - tb:.1f}s  "
              f"carn={'ON' if eng.reverse_noiser is not None else 'OFF'}",
              flush=True)
        assert (eng.reverse_noiser is not None) == (spec["carn"] == "on")

        for si, w in enumerate(SEEDS):
            t0 = time.perf_counter()
            d = OUT / w / arm
            d.mkdir(parents=True, exist_ok=True)
            sv = str(SC / "seeds" / f"seed_{w}.mp4")
            seed_frames = (eng.reset_with_seed(sv) if si or True else eng.reset())

            sink = Mp4Writer(d / "rollout.mp4")
            sink.add(seed_frames)
            n_seed = int(seed_frames.shape[0])

            per_frame, carn_log, shapes = [], [], set()
            for h in range(HORIZONS):
                for chunk in eng.generate_horizon(Action(throttle=0.5)):
                    sink.add(chunk)
                    shapes.add(tuple(chunk.shape[1:]))
                    for f in chunk:
                        per_frame.append(frame_metrics(f))
                if eng._last_carn is not None:
                    carn_log.append([h, int(eng._last_carn[0]),
                                     float(eng._last_carn[1])])
            odd = sink.close()
            if odd:
                print(f"    NOTE {odd} off-shape frames resized; shapes={shapes}",
                      flush=True)

            lat_std = [float(t.float().std()) for t in eng.latents_log]

            rec = dict(seed=w, arm=arm, n_seed_frames=n_seed,
                       n_gen_frames=len(per_frame),
                       per_frame=per_frame, lat_std=lat_std, carn=carn_log,
                       secs=time.perf_counter() - t0)
            (d / "metrics.json").write_text(json.dumps(rec))
            rows.append(rec)

            done += 1
            el = time.perf_counter() - t_start
            eta = el / done * (total - done)
            s0 = np.mean([m["std"] for m in per_frame[:60]])
            s1 = np.mean([m["std"] for m in per_frame[-60:]])
            print(f"[{done}/{total}] {arm:18s} {w}  {rec['secs']:.0f}s  "
                  f"std {s0:.2f}->{s1:.2f} ({s1 / s0 * 100:.0f}%)  "
                  f"elapsed {el / 60:.1f}m  ETA {eta / 60:.1f}m", flush=True)

        eng.close()
        del eng
        torch.cuda.empty_cache()

    (OUT / "all_metrics.json").write_text(json.dumps(rows))
    print(f"\nALL DONE in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
