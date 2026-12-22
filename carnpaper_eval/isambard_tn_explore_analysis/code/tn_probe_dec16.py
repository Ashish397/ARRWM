#!/usr/bin/env python3
"""Dec-16 TN tests (user: run both tests; also: is TN's gradient mostly MEAN+M1 or TV+M2?). Inference + one backward, no training.

MODE probe  (test 2, single chunk from REAL context): for each ride and position q (ride latent index), prefill the KV with
  6 REAL chunks [q-18, q) and their true actions, generate ONE chunk with the true action at q, and compare it with the REAL
  chunk [q, q+3): latent TN statistics (MEAN, M2, TV) and, after a warm decode (decode_video with the 6 real latents
  [q-6, q) as context, for both the generated and the real chunk), pixel brightness and optical flow (Farneback on 208x112
  grey, frame step 2 = 8 fps, same as flow_e64.py): speed, fwd (radial expansion), yaw, vflow.
MODE grad   (TN gradient split): eval-style rollout (3 real seed chunks, true actions, no pinning); at generated chunk
  indices DEPTHS, run the last denoising rung WITH grad and compute run 1d's TN loss (gt_window, k=2, short horizon,
  per-term weights M2 1.108, TV 3.548, M1 5.27e-7, MEAN 23.42, lambda 0.1, rel_tol 0) one term at a time with
  model.anti_collapse.compute_stat_anchor_loss; record each term's loss and the L2 norm of its gradient w.r.t. all
  generator parameters and w.r.t. the chunk output. Then commit the (detached) chunk and continue.
    python tn_probe_dec16.py MODE CKPT TAG OUT_DIR CID [CID ...]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch, cv2

sys.path.insert(0, str(Path(__file__).parent))
from gen_latents import BUNDLES, PROMPT, ROOT, context_seed  # noqa: E402
from interactive.engine import EngineConfig, WorldModelEngine  # noqa: E402
from true_actions import ride_actions, ENC  # noqa: E402
from utils.zarr_dataset import ZarrRideDataset  # noqa: E402

MODE, CKPT, TAG, OUT = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]); CIDS = sys.argv[5:]
OUT.mkdir(parents=True, exist_ok=True)
DEV = os.environ.get("ARRWM_DEVICE", "cuda:0")
idx = json.loads(BUNDLES.read_text()); rows = {r["context_id"]: r for r in idx["rows"]}
prompt = torch.load(idx["neutral_prompt_embedding"], map_location="cpu", weights_only=False)
cfg = EngineConfig(
    ckpt_path=CKPT, config_path=str(ROOT / "configs/action_forcing_phase3_dmd.yaml"),
    wan_model_path=os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1"), seed_zarr=f"bundle:{CIDS[0]}", use_ema=False,
    precision="bf16", denoising_steps=4, kv_cache_chunks=7, horizon_chunks=5, block_chunks=1, seed_prefill_chunks=3,
    device=DEV, decoder="wan", compile_mode="off", seed=0,
    extra={"carn_commit": "off", "decode_same_stream": True, "ladder_mode": "interp", "frame_locked_noise": True,
           "sink_size": 0, "carn_seam_affine_lambda": 0.0, "prompt": PROMPT})
eng = WorldModelEngine(cfg)
eng._prompt_embeds = prompt["prompt_embeds"].float()
npb = eng.npb
PW, PH = 208, 112


def lat(z, a, b):
    return ZarrRideDataset.load_latent_chunk(str(ENC / z), a, b).float()      # [T,C,H,W]


def prefill(cid, seed_lat, seed_act, seed_key):
    sa = OUT / f"_sa_{TAG}_{cid}.pt"; torch.save(seed_act, sa)
    eng.cfg.seed_prefill_chunks = int(seed_lat.shape[0]) // npb
    eng.cfg.extra["seed_actions"] = str(sa)
    eng.cfg.seed = context_seed(cid, seed_key)
    eng._seed_latents = seed_lat.unsqueeze(0)
    eng.p.kv_cache = None; eng.p.crossattn_cache = None
    eng.reset()


def tv_mean_m2(x):  # x [F,C,H,W] -> per-frame MEAN [F,C], M2 [F], TV [F]
    from model.anti_collapse import _per_frame_M2, _per_frame_TV, _per_frame_MEAN
    x = x[None].float()
    return _per_frame_MEAN(x)[0], _per_frame_M2(x)[0], _per_frame_TV(x)[0]


def flow_stats(fr):  # fr [T,H,W,3] uint8 -> dict
    g = [cv2.cvtColor(cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in fr[:, 40:-30]]
    ys, xs = np.mgrid[0:PH, 0:PW].astype(np.float32); rx, ry = xs - (PW - 1) / 2, ys - (PH - 1) / 2
    rn = np.sqrt(rx ** 2 + ry ** 2) + 1e-6; rx, ry = rx / rn, ry / rn
    out = {"speed": [], "fwd": [], "yaw": [], "vflow": []}
    for i in range(0, len(g) - 2, 2):
        f = cv2.calcOpticalFlowFarneback(g[i], g[i + 2], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        out["speed"].append(float(np.median(np.sqrt((f ** 2).sum(-1))))); out["fwd"].append(float((f[..., 0] * rx + f[..., 1] * ry).mean()))
        out["yaw"].append(float(f[..., 0].mean())); out["vflow"].append(float(f[..., 1].mean()))
    r = {k: float(np.mean(v)) for k, v in out.items()}
    r["lum"] = float(np.mean([gi.mean() for gi in g]))
    return r


def run_probe():
    from utils.wan_wrapper import WanVAEWrapper, decode_video
    w = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/")); root = w if (w / "Wan2.1-T2V-1.3B").exists() else w.parent
    vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to(DEV, torch.bfloat16).eval()
    res = []
    for cid in CIDS:
        z, off = rows[cid]["zarr"], int(rows[cid]["offset"])
        acts = np.asarray(ride_actions(z, off + 9 + 240))
        for k in range(6):
            q = off + 9 + 3 * 13 * k
            L = lat(z, q - 18, q + 3)                          # 6 real chunks + the real next chunk
            sact = torch.tensor(acts[q - 18:q:3], dtype=torch.float32)
            prefill(cid, L[:18], sact, q)
            with torch.no_grad():
                assert eng.p.current_start_frame == 18
                x = eng._init_noise(npb, 18)
                cond = eng._cond(eng._action_vector_raw(float(acts[q][0]), float(acts[q][1])))
                pred = eng._denoise_chunk(x, cond).float()[0].cpu()          # [3,C,H,W]
                ctx = L[12:18][None].to(DEV, torch.bfloat16)
                fg = decode_video(vae, pred[None].to(DEV, torch.bfloat16), context=ctx)
                fr = decode_video(vae, L[18:21][None].to(DEV, torch.bfloat16), context=ctx)
            mg, m2g, tvg = tv_mean_m2(pred); mr, m2r, tvr = tv_mean_m2(L[18:21])
            row = {"tag": TAG, "cid": cid, "k": k, "q": q, "thr": float(acts[q][0]), "steer": float(acts[q][1]),
                   "lat_mean_diff": (mg - mr).mean(0).tolist(), "lat_mean_absdiff": float((mg - mr).abs().mean()),
                   "lat_m2_ratio": float(m2g.mean() / m2r.mean()), "lat_tv_ratio": float(tvg.mean() / tvr.mean())}
            fsg, fsr = flow_stats(np.asarray(fg)), flow_stats(np.asarray(fr))
            row.update({f"gen_{a}": v for a, v in fsg.items()}); row.update({f"real_{a}": v for a, v in fsr.items()})
            res.append(row)
        print(f"[probe {TAG}] {cid} done", flush=True)
    json.dump(res, open(OUT / f"probe_{TAG}.json", "w"))


def detach_cache(c):
    if isinstance(c, (list, tuple)):
        for e in c:
            if isinstance(e, dict):
                for kk, v in list(e.items()):
                    if torch.is_tensor(v):
                        e[kk] = v.detach()
            else:
                detach_cache(e)
    elif isinstance(c, dict):
        for kk, v in list(c.items()):
            if torch.is_tensor(v):
                c[kk] = v.detach()
            else:
                detach_cache(v)


def run_grad(depths=(4, 14, 24)):
    from model.anti_collapse import (compute_stat_anchor_loss, _per_frame_STD, _per_frame_M2, _per_frame_TV,
                                     _per_frame_SOS, _per_frame_M1, _per_frame_MEAN)
    W = {"MEAN": 23.42, "M1": 5.27e-7, "M2": 1.108, "TV": 3.548}; LAM = 0.1
    gen = eng.p.generator
    params = [p for p in gen.parameters()]
    for p in params:
        p.requires_grad_(True)
    n_all = int(eng._ladder.shape[0])
    res = []
    for cid in CIDS:
        z, off = rows[cid]["zarr"], int(rows[cid]["offset"])
        acts = np.asarray(ride_actions(z, off + 9 + 240)); lo = off + 9 - 9
        ride = lat(z, lo, off + 9 + 3 * (max(depths) + 1) + 9)
        prefill(cid, ride[:9], torch.tensor(acts[lo:off + 9:3], dtype=torch.float32), 0)
        for c in range(max(depths) + 1):
            f0 = int(eng.p.current_start_frame)
            cond = eng._cond(eng._action_vector_raw(float(acts[lo + f0][0]), float(acts[lo + f0][1])))
            x = eng._init_noise(npb, f0)
            if c not in depths:
                with torch.no_grad():
                    pred = eng._denoise_chunk(x, cond)
                    eng._commit_chunk(pred, cond)
                continue
            with torch.no_grad():
                xn = eng._denoise_chunk(x, cond, rung_to=n_all - 1, return_noised=True)
            with torch.enable_grad():
                # _denoise_chunk is @torch.no_grad()-decorated: call the undecorated function so the graph is kept
                pred = type(eng)._denoise_chunk.__wrapped__(eng, xn, cond, rung_from=n_all - 1).float()     # [1,3,C,H,W] graph to params
                assert pred.requires_grad, 'no graph through the generator'
                win = ride[max(0, f0 - 2 * npb):f0 + 3 * npb][None].to(pred.device)
                A = {"STD": _per_frame_STD(win).mean(1, keepdim=True).expand(1, npb), "M2": _per_frame_M2(win).mean(1, keepdim=True).expand(1, npb),
                     "TV": _per_frame_TV(win).mean(1, keepdim=True).expand(1, npb), "SOS": _per_frame_SOS(win).mean(1, keepdim=True).expand(1, npb),
                     "M1": _per_frame_M1(win).mean(1, keepdim=True).expand(1, npb, -1), "MEAN": _per_frame_MEAN(win).mean(1, keepdim=True).expand(1, npb, -1)}
                row = {"tag": TAG, "cid": cid, "depth": c}
                for term in ["MEAN", "M1", "M2", "TV", "ALL"]:
                    wk = {f"{t}_{h}_weight": 0.0 for t in ["STD", "M2", "TV", "SOS", "M1", "MEAN"] for h in ["short", "long"]}
                    for t in (W if term == "ALL" else [term]):
                        wk[f"{t}_short_weight"] = W[t]
                    loss, _ = compute_stat_anchor_loss(pred_x0=pred, seed_latents=None, seed_STD_anchor=A["STD"], seed_M2_anchor=A["M2"],
                                                       seed_TV_anchor=A["TV"], seed_SOS_anchor=A["SOS"], seed_M1_anchor=A["M1"],
                                                       seed_MEAN_anchor=A["MEAN"], rel_tol_short=0.0, rel_tol_long=0.0, **wk)
                    loss = LAM * loss
                    go = torch.autograd.grad(loss, pred, retain_graph=True)[0]
                    gp = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                    gn = float(torch.sqrt(sum((g.float() ** 2).sum() for g in gp if g is not None)))
                    row[f"{term}_loss"] = float(loss); row[f"{term}_gparam"] = gn; row[f"{term}_gout"] = float(go.norm())
                    del gp, go
                res.append(row)
                print(f"[grad {TAG}] {cid} d{c} " + " ".join(f"{t}:{row[t + '_gparam']:.3g}" for t in ["MEAN", "M1", "M2", "TV", "ALL"]), flush=True)
            for p in params:
                p.grad = None
            detach_cache(eng.p.kv_cache); detach_cache(eng.p.crossattn_cache)
            with torch.no_grad():
                eng._commit_chunk(pred.detach().to(eng.dtype), cond)
            torch.cuda.empty_cache()
    json.dump(res, open(OUT / f"grad_{TAG}.json", "w"))


t0 = time.time()
run_probe() if MODE == "probe" else run_grad()
print(f"[{MODE} {TAG}] done {time.time() - t0:.0f}s", flush=True)
eng.close()
