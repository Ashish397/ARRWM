#!/usr/bin/env python3
"""Local (RTX 5090) latent rollouts for the CARN / TN diagnostics. No training.

Uses the exact panel inference path (interactive.engine.WorldModelEngine, the
same EngineConfig as interactive/external_models/ours_panel32.py), with
frame-locked noise so that rollouts seeded with 3 vs 2 real chunks receive the
SAME noise at every absolute latent frame and ladder rung. This reproduces the
CARN training pair (r1: 3 real chunks, r2: 2 real chunks -> one extra
autoregressive step; levels are absolute positions minus (seed_chunks-1)).

Per rollout it saves (fp16):
  committed [L,3,16,60,104]  - what is emitted and written to the KV cache
  raw       [L,3,16,60,104]  - ladder endpoint before the CARN commit correction
  rung0     [L,3,16,60,104]  - x0 prediction at the first (pure-noise) rung
  positions - absolute chunk index of each generated chunk
Optional --decode writes the mp4 (seed + generated) like the panel runner.

  python gen_latents.py --ckpt X --tag T --carn-commit on|off --seed-chunks 3 \
      --last-chunk 14 --seeds 0 1 2 3 --action F --contexts all --out DIR
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(os.environ.get("ARRWM_ROOT", str(Path.home() / "ARRWM")))
sys.path.insert(0, str(ROOT))
from interactive.engine import EngineConfig, WorldModelEngine  # noqa: E402
from interactive.engine_api import PHYSICAL_NULL_STEER, PHYSICAL_NULL_THROTTLE  # noqa: E402

BUNDLES = Path(os.environ.get("ARRWM_BUNDLES", str(ROOT / "analysis/panel32_v3/seed_bundles_local/panel32_seed_bundles.json")))
PROMPT = "A first-person view of an outdoor environment."
M = 0.5
D = M / 2 ** 0.5
ACTIONS = {"F": (M, 0.0), "FR": (D, D), "R": (0.0, M), "BR": (-D, D), "B": (-M, 0.0),
           "BL": (-D, -D), "L": (0.0, -M), "FL": (D, -D),
           "N": (PHYSICAL_NULL_THROTTLE, PHYSICAL_NULL_STEER)}


def context_seed(cid, base):
    dig = hashlib.sha256(cid.encode()).digest()
    return (base + int.from_bytes(dig[:4], "big")) % (2 ** 31 - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--carn-commit", choices=["on", "off", "auto"], default="auto")
    ap.add_argument("--seed-chunks", type=int, default=3)
    ap.add_argument("--last-chunk", type=int, default=14, help="absolute index of last generated chunk")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--action", default="F")
    ap.add_argument("--contexts", nargs="+", default=["all"])
    ap.add_argument("--rung0", action="store_true")
    ap.add_argument("--real-seed-actions", action="store_true",
                    help="generate any chunk with index < 3 (the seed window) under the ride's REAL recorded action for that "
                         "chunk instead of --action, so a 2-real-chunk rollout is not driven forward one chunk early "
                         "relative to the 3-real-chunk rollout (CARN pair confound found 2026-12-07)")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    idx = json.loads(BUNDLES.read_text())
    rows = {r["context_id"]: r for r in idx["rows"]}
    ctxs = sorted(rows) if a.contexts == ["all"] else a.contexts
    prompt = torch.load(idx["neutral_prompt_embedding"], map_location="cpu", weights_only=False)
    assert prompt["prompt"] == PROMPT
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)

    first = torch.load(rows[ctxs[0]]["bundle"], map_location="cpu", weights_only=False)
    cfg = EngineConfig(
        ckpt_path=a.ckpt, config_path=str(ROOT / "configs/action_forcing_phase3_dmd.yaml"),
        wan_model_path=os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1"), seed_zarr=f"bundle:{ctxs[0]}", use_ema=False,
        precision="bf16", denoising_steps=4, kv_cache_chunks=7, horizon_chunks=5,
        block_chunks=1, seed_prefill_chunks=3, device="cuda:0", decoder="wan",
        compile_mode="off", seed=0,
        extra={"carn_commit": a.carn_commit, "decode_same_stream": True, "ladder_mode": "interp",
               "frame_locked_noise": True, "carn_seam_affine_lambda": 0.0, "prompt": PROMPT})
    t0 = time.time()
    eng = WorldModelEngine(cfg)
    print(f"[gen] model ready {time.time()-t0:.0f}s carn={'on' if eng.reverse_noiser is not None else 'off'}", flush=True)
    if a.carn_commit == "on" and eng.reverse_noiser is None:
        raise SystemExit("carn on requested but checkpoint has no reverse_noiser")
    eng._prompt_embeds = prompt["prompt_embeds"].float()
    thr, ste = ACTIONS[a.action]
    npb = eng.npb
    for cid in ctxs:
        bundle = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)
        for s in a.seeds:
            f = out / f"{cid}_{a.action}_s{s}_k{a.seed_chunks}.pt"
            if f.exists():
                continue
            t1 = time.time()
            eng.cfg.seed_prefill_chunks = a.seed_chunks
            eng.cfg.seed = context_seed(cid, 1000 * s)
            eng.cfg.extra["seed_actions"] = rows[cid]["bundle"]
            eng._seed_latents = bundle["seed"].float().unsqueeze(0)
            # reset() builds a new KV cache while the old one is still referenced; on a 32 GB card
            # the two do not fit together, so drop the old caches first (no effect on the computation).
            eng.p.kv_cache = None
            eng.p.crossattn_cache = None
            torch.cuda.empty_cache()
            seed_frames = eng.reset()
            assert eng.cfg.seed_prefill_chunks == a.seed_chunks
            frames = [seed_frames] if a.decode else None
            cond_cmd = eng._cond(eng._action_vector_raw(thr, ste))
            seed_acts = eng._load_seed_actions(3 * npb) if a.real_seed_actions else None
            com, raw, r0, pos = [], [], [], []
            with torch.no_grad():
                for c in range(a.seed_chunks, a.last_chunk + 1):
                    assert eng.p.current_start_frame == c * npb
                    cond = (eng._cond(eng._action_vector_raw(*seed_acts[c])) if (seed_acts is not None and c < 3)
                            else cond_cmd)
                    x = eng._init_noise(npb, int(eng.p.current_start_frame))
                    if a.rung0:
                        r0.append(eng._denoise_chunk(x, cond, rung_to=1).half().cpu())
                    pred = eng._denoise_chunk(x, cond)
                    committed = eng._commit_chunk(pred, cond)
                    raw.append(pred.half().cpu()); com.append(committed.half().cpu()); pos.append(c)
                    if a.decode:
                        frames.append(eng._decode_to_np(committed))
            rec = {"context_id": cid, "dataset": rows[cid]["dataset"], "action": a.action, "seed_index": s,
                   "sampling_seed": eng.cfg.seed, "seed_chunks": a.seed_chunks, "positions": pos,
                   "committed": torch.cat(com), "raw": torch.cat(raw),
                   "rung0": torch.cat(r0) if r0 else None, "carn_commit": eng.reverse_noiser is not None,
                   "ckpt": a.ckpt, "real_seed": bundle["seed"].half(),
                   "real_seed_actions": bool(a.real_seed_actions),
                   "seed_actions_used": [tuple(map(float, x)) for x in seed_acts] if seed_acts is not None else None}
            torch.save(rec, str(f) + ".tmp"); Path(str(f) + ".tmp").rename(f)
            if a.decode:
                from utils.play_world_model import FrameSink
                sink = FrameSink(str(f).replace(".pt", ".mp4"), 16.0)
                for fr in frames:
                    sink.add(fr)
                sink.write()
            print(f"[gen] {f.name} {time.time()-t1:.1f}s", flush=True)
    eng.close()
    print("[gen] DONE", flush=True)


if __name__ == "__main__":
    main()
