#!/usr/bin/env python3
"""Long (to ~60 s) local rollouts of one checkpoint for the TN-statistics curves. No training.

Same inference path as gen_latents.py (interactive.engine.WorldModelEngine, panel EngineConfig, frame-locked noise).
3 real seed chunks, then chunks 3..last_chunk (one chunk = 3 latent frames = 12 video frames = 0.75 s at 16 fps;
last_chunk 82 -> 80 generated chunks = 60 s). Per generated chunk it stores the statistics TN anchors
(per-channel mean and std over the chunk, spatial total variation) plus the committed latents (fp16) for reuse.

  python gen_long.py --ckpt X --tag final_F_long --contexts <id> --action F --seed 0 --last-chunk 82 --out DIR
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from gen_latents import ACTIONS, BUNDLES, PROMPT, ROOT, context_seed  # noqa: E402
from interactive.engine import EngineConfig, WorldModelEngine  # noqa: E402


def chunk_stats(x):  # x [3,16,H,W] float
    mu = x.mean(dim=(0, 2, 3))
    sd = x.std(dim=(0, 2, 3))
    tv = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
    return mu, sd, tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--contexts", nargs="+", required=True)
    ap.add_argument("--action", default="F")
    ap.add_argument("--seg-len", type=int, default=8,
                    help="Dec-10 (user): with --action RANDSEG, hold each random command for this many chunks (8 = 6 s; user Dec-10: 3 s too short), then "
                         "switch to a different random one of the 8 movement commands; the sequence is seeded by the context id "
                         "only, so every model gets the same command sequence on a given ride")
    ap.add_argument("--action-file", default="",
                    help="Dec-10 (user: use recorded motion): JSON {context_id: [[throttle, steer], ...]} giving the RECORDED "
                         "action of each generated chunk 3,4,... (chunk-grain, already squashed pca_raw). Used with --action REC; "
                         "contexts missing from the file are skipped. Past the end of the list the last action is held.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--last-chunk", type=int, default=82)
    ap.add_argument("--seam-affine", type=float, default=0.0,
                    help="inference-time anchor: pull each committed chunk's channel mean/std this fraction toward the seed")
    ap.add_argument("--carn-commit", choices=["auto", "on", "off"], default="auto",
                    help="trained CARN commit correction at inference (auto = on if the checkpoint has a reverse noiser)")
    ap.add_argument("--carn-lowpass", action="store_true",
                    help="Dec-08: apply only the coarse (low-passed, ~120 px blocks) part of G's delta, for CARN trained "
                         "with carn_fg_mode=coarse (implies the no-preserve commit path)")
    ap.add_argument("--carn-alpha", type=float, default=None,
                    help="CARN commit blend alpha at inference (engine default 0.125); set to the training value")
    ap.add_argument("--carn-cap", type=float, default=None,
                    help="CARN commit max relative shift at inference (engine default 0.015); set to the training value")
    ap.add_argument("--carn-no-preserve", action="store_true",
                    help="apply CARN at commit WITHOUT the engine's hard-coded per-channel mean/contrast restore "
                         "(matches a CARN trained with reverse_noiser_preserve_moments=false)")
    ap.add_argument("--spec-commit", default="",
                    help="commit-time spectral correction (2026-12-07): comma list of fractional POWER changes for the pixel bands "
                         "2-4,4-8,8-16,16-32,32-64,64-128 px (e.g. '-0.07,-0.055' removes 7%%/5.5%% of 2-4/4-8 px energy per "
                         "commit). Applied to each committed chunk: decode -> band-scale every frame -> latent change = "
                         "encode(corrected) - encode(original) (cancels the VAE round-trip error to first order).")
    ap.add_argument("--spec-strength", type=float, default=1.0, help="multiplier on the latent change from --spec-commit")
    ap.add_argument("--spec-guard", choices=["none", "seed"], default="seed",
                    help="seed: per band, only REMOVE energy (never add), at most the --spec-commit fraction, and only down to the "
                         "real seed's band power (luma, real seed chunks 1-2 decoded once per rollout); none: fixed fraction")
    ap.add_argument("--carn-moments", default="",
                    help="commit-time per-step drift removal in LATENT moments (2026-12-07): 'dsig,dmu' = at most this much per "
                         "commit: per channel, scale the centred chunk down by up to dsig (log2 std) while its std is above the "
                         "real seed's (never up, never below the seed), and move its mean toward the seed's by up to dmu (in units "
                         "of the seed channel std), never past it. Seed reference = per-channel latent mean/std of the 3 real seed "
                         "chunks.")
    ap.add_argument("--seed-fnoise", type=int, default=0,
                    help="Dec-08 test: pass the 3 real seed chunks through the checkpoint's F at this drift level before the "
                         "prefill, exactly as A2/A3 seed_fnoise training does (x + F(x, level)); 0 = off")
    ap.add_argument("--seed-fnoise-lowpass", action="store_true", help="low-pass F's change (A3.1 carn_fg_mode=coarse)")
    ap.add_argument("--out", required=True)
    # Dec-14 memory investigation (gen_long_mem.py): pinned seed frames and attention span, inference only.
    ap.add_argument("--sink", type=int, default=0, help="attention sink frames (first buffer frames = seed) kept in every window; default 0 = no pinning (user, Dec-15 evening); 9 = 3 seed chunks pinned")
    ap.add_argument("--kv-chunks", type=int, default=7, help="attention span in chunks INCL. the sink (default 7 = trained window, no pinning; pinned option 10 = 3 pinned + 7 recent)")
    # Dec-14 (user): longer real seed and the ride's TRUE actions (gen_long_true.py). --action TRUE: seed = the
    # --seed-chunks real chunks ENDING where the 9-latent eval seed ends (zarr [off+9-3N, off+9)), seed actions and every
    # generated chunk's action = the ride's recorded action at that latent (true_actions.ride_actions, training's recipe).
    ap.add_argument("--seed-chunks", type=int, default=3)
    ap.add_argument("--gen-chunks", type=int, default=40, help="generated chunks with --action TRUE (40 = 30 s)")
    # Dec-16 TN test (user): inference-only per-chunk MEAN anchor. Before each generated chunk is committed (and emitted),
    # every latent frame's per-channel spatial mean is replaced by a target: 'seed' = per-channel mean of the real seed
    # latents; 'gt' = TN's gt_window MEAN anchor (mean over the REAL ride's latents in [p-2*npb, p+3*npb) around the
    # chunk's ride position p, as model.dmd_action_forcing._gt_window_stat_anchors with k=2). Contrast/texture untouched.
    ap.add_argument("--mean-anchor", choices=["none", "seed", "gt"], default="none")
    a = ap.parse_args()
    # Dec-08 runtime override (for jobs whose sbatch env was fixed at submission): carn_tag_overrides.json next to this
    # script maps an output tag to a CARN mode, e.g. {"post1200_gan": "off"} (CARN is a training-time mechanism; the
    # model is evaluated without it). Only an "auto" request is overridden; an explicit on/off from the command wins.
    _ovr = Path(__file__).resolve().parent / "carn_tag_overrides.json"
    if a.carn_commit == "auto" and _ovr.exists():
        _m = json.loads(_ovr.read_text()).get(a.tag)
        if _m in ("on", "off"):
            print(f"[long] carn_commit auto -> {_m} for tag {a.tag} (carn_tag_overrides.json)", flush=True)
            a.carn_commit = _m

    idx = json.loads(BUNDLES.read_text())
    rows = {r["context_id"]: r for r in idx["rows"]}
    prompt = torch.load(idx["neutral_prompt_embedding"], map_location="cpu", weights_only=False)
    assert prompt["prompt"] == PROMPT
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    cfg = EngineConfig(
        ckpt_path=a.ckpt, config_path=str(ROOT / "configs/action_forcing_phase3_dmd.yaml"),
        wan_model_path=os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1"), seed_zarr=f"bundle:{a.contexts[0]}", use_ema=False,
        precision="bf16", denoising_steps=4, kv_cache_chunks=int(a.kv_chunks), horizon_chunks=5,
        block_chunks=1, seed_prefill_chunks=3, device=os.environ.get("ARRWM_DEVICE", "cuda:0"), decoder="wan",
        compile_mode="off", seed=0,
        extra={"carn_commit": a.carn_commit, "decode_same_stream": True, "ladder_mode": "interp",
               **({"carn_commit_alpha": a.carn_alpha} if a.carn_alpha is not None else {}),
               **({"carn_commit_max_relative_shift": a.carn_cap} if a.carn_cap is not None else {}),
               "frame_locked_noise": True, "sink_size": int(a.sink), "carn_seam_affine_lambda": a.seam_affine, "prompt": PROMPT})
    eng = WorldModelEngine(cfg)
    eng._prompt_embeds = prompt["prompt_embeds"].float()
    if a.carn_lowpass:
        a.carn_no_preserve = True
    if a.carn_no_preserve:
        import types
        import numpy as np
        from interactive import engine as _engmod

        def _correct_chunk_no_preserve(self, pred_x0):
            # interactive/engine.py WorldModelEngine._correct_chunk minus the moment-preserve block (2026-12-07)
            from model.carn_commit import absolute_carn_level, blend_carn_commit
            out = pred_x0
            if self.reverse_noiser is not None:
                level = absolute_carn_level(
                    frame_start=int(self.p.current_start_frame), frames_per_block=self.npb,
                    num_seed_chunks=int(np.clip(getattr(self.cfg, "seed_prefill_chunks", _engmod.SEED_PREFILL_CHUNKS),
                                                1, _engmod.SEED_PREFILL_CHUNKS)),
                    max_level=self.carn_max_level)
                if level >= self.carn_min_level:
                    lvl = torch.full((out.shape[0],), level, dtype=torch.long, device=out.device)
                    delta = self.reverse_noiser(out.to(self.dtype), lvl, residual=False)
                    if a.carn_lowpass:
                        from model.carn_align import lowpass as _lp
                        delta = _lp(delta[None] if delta.dim() == 4 else delta)
                        delta = delta[0] if out.dim() == 4 else delta
                    cur = out + delta.to(out.dtype)
                    out, eff = blend_carn_commit(out, cur, alpha=self.carn_alpha,
                                                 max_relative_shift=self.carn_max_rel_shift)
                    self._last_carn = (level, float(eff.max()))
            if self._seam_target is not None:
                from utils.eval_causal_AR import _apply_carn_seam_affine
                out = _apply_carn_seam_affine(out, target_mean=self._seam_target[0],
                                              target_std=self._seam_target[1], strength=self.seam_affine_lambda)
            return out

        eng._correct_chunk = types.MethodType(_correct_chunk_no_preserve, eng)
        print("[long] CARN commit WITHOUT moment preservation", flush=True)
    spec_log, spec_frac = [], []
    if a.spec_commit:
        from utils.wan_wrapper import WanVAEWrapper
        _w = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
        _root = _w if (_w / "Wan2.1-T2V-1.3B").exists() else _w.parent
        _dev = os.environ.get("ARRWM_DEVICE", "cuda:0")
        spec_vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=_root / "Wan2.1-T2V-1.3B").to(_dev, torch.bfloat16).eval()
        _fr = [float(x) for x in a.spec_commit.split(",")] + [0.0] * 6
        _edges = [0.5 + 1e-9, 1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64, 1 / 128]      # 2-4, 4-8, ... 64-128 px
        _amp = [(1.0 + f) ** 0.5 for f in _fr[:6]]                               # power change -> amplitude factor
        _gain_cache = {}

        def _gain(H, W, dev, amp):
            k = (H, W, str(dev))
            if k not in _gain_cache:
                fy = torch.fft.fftfreq(H, device=dev)[:, None]; fx = torch.fft.fftfreq(W, device=dev)[None, :]
                r = (fy ** 2 + fx ** 2).sqrt()
                _gain_cache[k] = [((r < _edges[b]) & (r >= _edges[b + 1])).float() for b in range(6)]
            masks = _gain_cache[k]
            g = torch.ones_like(masks[0])
            for b in range(6):
                g = g + (float(amp[b]) - 1.0) * masks[b]
            return g

        _ref = {}

        def _bandpow(px):  # px [1,T,3,H,W] -> [6] mean band power of luma over frames (2-4 ... 64-128 px)
            y = 0.299 * px[0, :, 0] + 0.587 * px[0, :, 1] + 0.114 * px[0, :, 2]
            y = y - y.mean(dim=(-2, -1), keepdim=True)
            H, W = y.shape[-2:]
            win = torch.hann_window(H, device=y.device)[:, None] * torch.hann_window(W, device=y.device)[None, :]
            P = torch.fft.fft2(y * win).abs().square().mean(0)
            fy = torch.fft.fftfreq(H, device=y.device)[:, None]; fx = torch.fft.fftfreq(W, device=y.device)[None, :]
            r = (fy ** 2 + fx ** 2).sqrt()
            return torch.stack([P[(r < _edges[b]) & (r >= _edges[b + 1])].sum() for b in range(6)])

        def _spec_set_ref(seed_lat):  # seed_lat [1,9,16,h,w]; reference = real seed chunks 1 and 2, EACH decoded standalone
            # exactly like a committed chunk is decoded in _spec_correct (seed_first, 3 latent frames), so the guard compares
            # like with like (a standalone chunk decode carries more fine-band energy than the same frames decoded in-stream).
            with torch.no_grad():
                Ps = [_bandpow(spec_vae.decode_to_pixel(seed_lat[:, 3 * c:3 * c + 3].to(_dev, torch.bfloat16), seed_first=True).float())
                      for c in (1, 2)]
            _ref["P"] = torch.stack(Ps).mean(0)

        def _enc(px):  # px [1,T,3,H,W] in [-1,1] -> latents [1,T//4,16,h,w] (special first frame = duplicate of frame 0, dropped)
            p = torch.cat([px[:, :1], px], 1).permute(0, 2, 1, 3, 4)
            return spec_vae.encode_to_latent(p.to(torch.bfloat16)).float()[:, 1:]

        _orig_correct = eng._correct_chunk

        def _spec_correct(pred_x0):
            out = _orig_correct(pred_x0)
            with torch.no_grad():
                px = spec_vae.decode_to_pixel(out.to(_dev, torch.bfloat16), seed_first=True).float()   # [1,T,3,H,W]
                if a.spec_guard == "seed":
                    P = _bandpow(px)
                    frac = [max(min(0.0, _fr[b]), min(0.0, float(_ref["P"][b] / P[b]) - 1.0)) for b in range(6)]
                    amp = [(1.0 + f) ** 0.5 for f in frac]
                    spec_frac.append(frac)
                else:
                    amp = _amp
                g = _gain(px.shape[-2], px.shape[-1], px.device, amp)
                pxe = torch.fft.ifft2(torch.fft.fft2(px) * g).real.clamp(-1, 1)
                dz = _enc(pxe) - _enc(px)
                if dz.shape[1] != out.shape[1]:
                    raise RuntimeError(f"spec-commit frame mismatch: dz {tuple(dz.shape)} vs chunk {tuple(out.shape)}")
                spec_log.append(float(dz.norm() / out.float().norm()))
            return out + (a.spec_strength * dz).to(out.dtype)

        eng._correct_chunk = _spec_correct
        print(f"[long] spectral commit correction ON: power change per band (2-4..64-128 px) {_fr[:6]} strength {a.spec_strength}", flush=True)
    mom_log = []
    if a.carn_moments:
        _dsig, _dmu = [float(x) for x in a.carn_moments.split(",")][:2]
        _mref = {}

        def _mom_set_ref(seed_lat):  # [1,9,16,h,w]
            x = seed_lat.float()
            _mref["mu"] = x.mean(dim=(0, 1, 3, 4))
            _mref["sd"] = x.std(dim=(0, 1, 3, 4))

        _prev_correct = eng._correct_chunk

        def _mom_correct(pred_x0):
            out = _prev_correct(pred_x0)
            x = out.float()                                       # [1,F,C,h,w]
            mu = x.mean(dim=(0, 1, 3, 4)); sd = x.std(dim=(0, 1, 3, 4))
            mu_r, sd_r = _mref["mu"].to(x.device), _mref["sd"].to(x.device)
            # contrast: one-sided, bounded by one step and by the seed level
            ratio = torch.clamp(sd_r / sd.clamp_min(1e-6), min=2.0 ** (-_dsig), max=1.0)
            # mean: toward the seed, at most dmu seed-stds, never past it
            step = torch.clamp(mu_r - mu, min=-_dmu * sd_r, max=_dmu * sd_r)
            xc = x - mu.view(1, 1, -1, 1, 1)
            y = xc * ratio.view(1, 1, -1, 1, 1) + (mu + step).view(1, 1, -1, 1, 1)
            mom_log.append((float(torch.log2(ratio).mean()), float((step / sd_r).abs().mean())))
            return y.to(out.dtype)

        eng._correct_chunk = _mom_correct
        print(f"[long] CARN moment correction ON: dsig {_dsig} (log2 std / commit), dmu {_dmu} (seed std / commit)", flush=True)
    ma_log, _maref = [], {}
    if a.mean_anchor != "none":
        if a.action != "TRUE":
            raise SystemExit("--mean-anchor needs --action TRUE (ride position known)")
        _prev_ma = eng._correct_chunk

        def _ma_correct(pred_x0):
            out = _prev_ma(pred_x0)
            x = out.float()                                         # [1,F,C,h,w]
            if a.mean_anchor == "seed":
                tgt = _maref["seed_mu"].to(x.device)                # [C]
            else:
                p_abs = int(eng.p.current_start_frame)   # index into _maref["ride"] (which starts at zarr latent lo = seed start)
                ride, T = _maref["ride"], _maref["ride"].shape[0]
                lo_, hi_ = max(0, p_abs - 2 * npb), min(T, p_abs + 3 * npb)
                tgt = ride[lo_:hi_].float().mean(dim=(2, 3)).mean(0).to(x.device)   # per-frame mean, averaged over window
            mu = x.mean(dim=(3, 4), keepdim=True)                   # [1,F,C,1,1]
            ma_log.append(float((tgt.view(1, 1, -1, 1, 1) - mu).abs().mean()))
            return (x - mu + tgt.view(1, 1, -1, 1, 1)).to(out.dtype)

        eng._correct_chunk = _ma_correct
        print(f"[long] MEAN anchor ON: {a.mean_anchor}", flush=True)
    _rec = None
    if a.action == "RANDSEG":
        import hashlib as _hl, random as _rnd
        _MOVE = ["F", "FR", "R", "BR", "B", "BL", "L", "FL"]
        _rec = {}
        for _c in a.contexts:
            _r = _rnd.Random(int(_hl.sha256(f"randseg:{_c}:{a.seed}".encode()).hexdigest()[:12], 16))
            _seq, _prev = [], None
            while len(_seq) < a.last_chunk:
                _k = _r.choice([m for m in _MOVE if m != _prev]); _prev = _k
                _seq += [list(ACTIONS[_k])] * a.seg_len
            _rec[_c] = _seq
        _randseg_names = {}
        thr, ste = 0.0, 0.0
    elif a.action == "TRUE":
        from true_actions import ride_actions, ENC
        from utils.zarr_dataset import ZarrRideDataset
        thr, ste = 0.0, 0.0
    elif a.action == "REC":
        import json as _json
        _rec = _json.load(open(a.action_file))
        _rec = _rec.get("actions", _rec)
        a.contexts = [c for c in a.contexts if c in _rec]
        thr, ste = 0.0, 0.0
    else:
        thr, ste = ACTIONS[a.action]
    npb = eng.npb
    _fn = None
    if a.seed_fnoise > 0:
        from model.forward_noiser import ForwardNoiser
        _raw = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
        _fsd = {k.replace("_fsdp_wrapped_module.", "").replace("module.", ""): v for k, v in _raw["forward_noiser"].items()}
        _nb = 1 + max(int(k.split(".")[1]) for k in _fsd if k.startswith("blocks."))
        _ms = next((int(v.shape[0]) - 1 for k, v in _fsd.items() if k.endswith("emb.weight") and v.dim() == 2), 16)  # engine default
        _fn = ForwardNoiser(latent_channels=int(_fsd["out_proj.weight"].shape[0]), hidden_dim=int(_fsd["out_proj.weight"].shape[1]),
                            num_blocks=_nb, max_carn_step=_ms)
        _fn.load_state_dict(_fsd, strict=True)
        _fn = _fn.to(device=os.environ.get("ARRWM_DEVICE", "cuda:0"), dtype=torch.bfloat16).eval().requires_grad_(False)
        del _raw
        print(f"[long] seed F-noise ON: level {a.seed_fnoise} lowpass {a.seed_fnoise_lowpass} (forward_noiser from ckpt)", flush=True)

    def _seed_fnoise(seed):  # seed [1,T,16,h,w]; the 3 prefill chunks -> x + F(x, level) per chunk (training _carn_seed_fnoise)
        out = seed.clone(); dev = _fn.out_proj.weight.device
        for c in range(3):
            x = seed[:, 3 * c:3 * c + 3].to(dev, torch.float32)
            with torch.no_grad():
                d = _fn(x.to(torch.bfloat16), torch.full((1,), a.seed_fnoise, dtype=torch.long, device=dev), residual=False).float()
            if a.seed_fnoise_lowpass:
                from model.carn_align import lowpass as _lp
                d = _lp(d)
            out[:, 3 * c:3 * c + 3] = (x + d).cpu()
        rel = float((out[:, :9] - seed[:, :9]).norm() / seed[:, :9].norm())
        return out, rel
    for cid in a.contexts:
        f = out / f"{cid}_{a.action}_s{a.seed}_long.pt"
        if f.exists():
            continue
        t1 = time.time()
        bundle = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)
        eng.cfg.seed_prefill_chunks = 3
        eng.cfg.seed = context_seed(cid, 1000 * a.seed)
        eng.cfg.extra["seed_actions"] = rows[cid]["bundle"]
        eng._seed_latents = bundle["seed"].float().unsqueeze(0)
        NS, c_end, true_seq = 3, a.last_chunk, None
        if a.action == "TRUE":
            NS = int(a.seed_chunks); off = int(rows[cid]["offset"]); lo = off + 9 - 3 * NS
            assert lo >= 6, (cid, lo)
            z = ride_actions(rows[cid]["zarr"], off + 9 + 3 * a.gen_chunks)
            slat = ZarrRideDataset.load_latent_chunk(str(ENC / rows[cid]["zarr"]), lo, off + 9).float()
            assert float((slat[-9:].reshape(bundle["seed"].shape) - bundle["seed"].float()).abs().max()) == 0.0, cid
            sact = torch.tensor(z[lo:off + 9:3], dtype=torch.float32)            # [NS, 2] chunk-grain
            # 2026-12-17 action-seam fix: bundle seed_actions were baked with the OLD (drifting) mapping, so they only
            # match live actions when the old mapping is on or the seed lies where both mappings agree (blocks 0-1).
            _sa_err = float((sact[-3:] - torch.as_tensor(bundle["seed_actions"]).float().reshape(-1, 2)[:3]).abs().max())
            if os.environ.get("ARRWM_ACTION_SEAM_ALIGN", "1") == "0":
                assert _sa_err < 1e-5, cid
            elif _sa_err >= 1e-5:
                print(f"[long] {cid} seed actions differ from the bundle by {_sa_err:.3f} (bundle = old drifting mapping; "
                      f"using the corrected live actions)", flush=True)
            sa_path = out / f"_seedact_{cid}_{NS}.pt"; torch.save(sact, sa_path)
            eng.cfg.seed_prefill_chunks = NS
            eng.cfg.extra["seed_actions"] = str(sa_path)
            eng._seed_latents = slat.unsqueeze(0)
            true_seq = [[float(z[off + 9 + 3 * k][0]), float(z[off + 9 + 3 * k][1])] for k in range(a.gen_chunks)]
            c_end = NS + a.gen_chunks - 1
            if a.mean_anchor != "none":
                _maref["lo"] = lo
                _maref["seed_mu"] = slat.float().mean(dim=(0, 2, 3))           # [C] over all seed latents
                _maref["ride"] = ZarrRideDataset.load_latent_chunk(str(ENC / rows[cid]["zarr"]), lo, off + 9 + 3 * a.gen_chunks + 6).float()
            print(f"[long] {cid} TRUE actions: seed {NS} chunks zarr [{lo},{off + 9}) sink {a.sink} kv {a.kv_chunks} "
                  f"thr mean {sum(t[0] for t in true_seq) / len(true_seq):+.3f}", flush=True)
        if _fn is not None:
            eng._seed_latents, _frel = _seed_fnoise(eng._seed_latents)
            print(f"[long] {cid} seed F-noise relative change {_frel:.4f}", flush=True)
        if a.spec_commit and a.spec_guard == "seed":
            _spec_set_ref(eng._seed_latents)
        if a.carn_moments:
            _mom_set_ref(eng._seed_latents)
        eng.p.kv_cache = None
        eng.p.crossattn_cache = None
        torch.cuda.empty_cache()
        eng.reset()
        cond = eng._cond(eng._action_vector_raw(thr, ste))
        com, mus, sds, tvs, pos = [], [], [], [], []
        rmus, rsds, rtvs = [], [], []   # raw model prediction (before CARN / seam-affine commit corrections)
        with torch.no_grad():
            for c in range(NS, c_end + 1):
                assert eng.p.current_start_frame == c * npb
                x = eng._init_noise(npb, int(eng.p.current_start_frame))
                if true_seq is not None:
                    cond = eng._cond(eng._action_vector_raw(*true_seq[c - NS]))
                elif _rec is not None:
                    _ra = _rec[cid][min(c - 3, len(_rec[cid]) - 1)]
                    cond = eng._cond(eng._action_vector_raw(float(_ra[0]), float(_ra[1])))
                pred = eng._denoise_chunk(x, cond)
                committed = eng._commit_chunk(pred, cond)
                xc = committed.float().reshape(-1, *committed.shape[-3:])  # [3,16,H,W]
                mu, sd, tv = chunk_stats(xc)
                mus.append(mu.cpu()); sds.append(sd.cpu()); tvs.append(float(tv)); pos.append(c)
                rmu_, rsd_, rtv_ = chunk_stats(pred.float().reshape(-1, *pred.shape[-3:]))
                rmus.append(rmu_.cpu()); rsds.append(rsd_.cpu()); rtvs.append(float(rtv_))
                com.append(committed.half().cpu())
        real = bundle["seed"].float()
        rmu, rsd, rtv = chunk_stats(real.reshape(-1, *real.shape[-3:]))
        rec = {"context_id": cid, "dataset": rows[cid]["dataset"], "action": a.action, "seed_index": a.seed,
               "action_seq": (_rec[cid][:a.last_chunk - 2] if _rec is not None else None), "seg_len": a.seg_len,
               "sampling_seed": eng.cfg.seed, "positions": pos, "chunk_seconds": 0.75,
               "mean": torch.stack(mus), "std": torch.stack(sds), "tv": torch.tensor(tvs),
               "real_mean": rmu.cpu(), "real_std": rsd.cpu(), "real_tv": float(rtv),
               "raw_pred_mean": torch.stack(rmus), "raw_pred_std": torch.stack(rsds), "raw_pred_tv": torch.tensor(rtvs),
               "spec_commit": a.spec_commit, "spec_strength": a.spec_strength,
               "spec_rel_dz_median": (float(sorted(spec_log)[len(spec_log) // 2]) if spec_log else None),
               "carn_moments": a.carn_moments, "mean_anchor": a.mean_anchor,
               "mean_anchor_shift": (torch.tensor(ma_log) if ma_log else None),
               "mom_log": (torch.tensor(mom_log) if mom_log else None),
               "spec_guard": a.spec_guard, "spec_frac": (torch.tensor(spec_frac) if spec_frac else None),
               "seam_affine": a.seam_affine, "carn_commit": a.carn_commit, "carn_no_preserve": bool(a.carn_no_preserve), "carn_lowpass": bool(a.carn_lowpass),
               "seed_fnoise": a.seed_fnoise, "seed_fnoise_lowpass": bool(a.seed_fnoise_lowpass), "committed": torch.cat(com), "ckpt": a.ckpt,
               "n_seed_chunks": NS, "true_actions": true_seq, "sink": a.sink, "kv_chunks": a.kv_chunks,
               "seed_latents": eng._seed_latents[0].half().cpu() if true_seq is not None else None,
               "seed_lo": (int(rows[cid]["offset"]) + 9 - 3 * NS) if true_seq is not None else None}
        torch.save(rec, str(f) + ".tmp"); Path(str(f) + ".tmp").rename(f)
        print(f"[long] {f.name} {len(pos)} chunks {time.time()-t1:.0f}s" + (f" spec rel|dz| median {sorted(spec_log)[len(spec_log)//2]:.4f}" if spec_log else ""), flush=True)
        spec_log.clear(); spec_frac.clear(); mom_log.clear(); ma_log.clear()
    eng.close()


if __name__ == "__main__":
    main()
