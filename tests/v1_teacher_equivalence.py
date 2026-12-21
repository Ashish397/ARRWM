#!/usr/bin/env python
"""V1: paper 2's DMD teacher (real_score) must answer EXACTLY the query paper 1 (v14e_pca8_raw) was trained on.

Standalone GPU check (one GPU, no data, no distributed). Run from anywhere:

    python tests/v1_teacher_equivalence.py \
        --ckpt /scratch/u6ye/as1748.u6ye/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt \
        --wan-root /scratch/u6ye/as1748.u6ye/frodobots/Wan2.1-T2V-1.3B

Model A = paper 1, built by paper 1's OWN code: trainer.causal_diffusion_teacher_train.CausalLoRADiffusionTrainer
          (eval-driver mode exactly as utils/inject_eval.py:61-70 builds it), checkpoint loaded by its _maybe_resume.
          CausalWanModel + apply_action_patches + LoRA r256/a256, fp32 weights, bf16 autocast, teacher forcing
          (clean_x, aug_t=None -> zeros), causal TF block mask (context_shift=1, nfb=3), RoPE clean [0,21) noisy [3,24).
Model B = paper 2's real_score: WanDiffusionWrapper(is_causal=False) + apply_action_patches_critic + v14e LoRA merged
          by ActionForcingDMD._load_real_score_with_v14_lora (called on a stub `self`), TF attrs as in
          ActionForcingDMD init, conditional from ActionForcingDMD._build_scorer_conditional, pure bf16 (no autocast),
          called like _compute_kl_grad: real_score(noisy_image_or_video=, conditional_dict=, timestep=, clean_x=, aug_t=).

Reports, per noise level: A vs B (gated), A vs B-fed-A's-conditional (backbone only), A vs B with the TF mask
replaced by full bidirectional flash attention (the pre-Dec-10 query), A(fp32 weights) vs A(bf16 weights) (numerics
floor). Then a direct no-future-leakage test on B. Prints PASS/FAIL and writes results.json to --out-dir.
"""

import argparse
import gc
import json
import math
import os
import sys
import time
import types
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)  # configs reference repo-relative paths
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("RANK", "0")

import torch  # noqa: E402

NFB = 3          # num_frame_per_block (v14e)
F = 21           # frames per half
CS = 1           # context_shift (chunks)
REL_TOL, COS_TOL = 2e-2, 0.999
CAUSAL_TOL = 1e-3   # protected-chunk relative change allowed in the leakage test
EFFECT_MIN = 1e-3   # perturbed region must move at least this much (else the test is vacuous)


def _default_wan_root():
    if os.environ.get("WAN_MODELS"):  # convention used by code_release/ and sbatch/*.sh (parent of the model dir)
        return os.path.join(os.environ["WAN_MODELS"], "Wan2.1-T2V-1.3B")
    return "/scratch/u6ye/as1748.u6ye/frodobots/Wan2.1-T2V-1.3B"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/scratch/u6ye/as1748.u6ye/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt")
    p.add_argument("--config", default=str(REPO / "configs" / "causal_lora_diffusion_teacher_v14e.yaml"))
    p.add_argument("--wan-root", default=_default_wan_root(),
                   help="directory of the Wan2.1-T2V-1.3B weights (default: $WAN_MODELS/Wan2.1-T2V-1.3B, else u6ye)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--t", default="625,208", help="noise levels in scheduler units (snapped to the shift-5 grid)")
    p.add_argument("--perturb-chunk", type=int, default=4, help="chunk k perturbed in the leakage test (1..6)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--latents", default=None, help="optional .pt latent video [1,24,16,60,104] (else synthetic)")
    p.add_argument("--prompt-embeds", default=None, help="optional .pt T5 embedding [1,512,4096] (else synthetic)")
    p.add_argument("--out-dir", default=None, help="fresh output dir (default: <ckpt>/../../v1_teacher_equivalence_<ts>)")
    return p.parse_args()


# ----------------------------------------------------------------------------- metrics
def compare(a, b):
    a = a.detach().double().flatten()
    b = b.detach().to(a.device).double().flatten()
    d = a - b
    return {
        "max_abs": d.abs().max().item(),
        "mean_abs": d.abs().mean().item(),
        "rel": (d.norm() / a.norm().clamp_min(1e-30)).item(),
        "cos": (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item(),
    }


def per_chunk_rel(a, b):
    """a, b: [B, 21, C, H, W] -> relative error per 3-frame chunk."""
    out = []
    for j in range(a.shape[1] // NFB):
        aj = a[:, NFB * j:NFB * (j + 1)].double()
        bj = b[:, NFB * j:NFB * (j + 1)].to(aj.device).double()
        out.append(((aj - bj).norm() / aj.norm().clamp_min(1e-30)).item())
    return out


def fmt(m):
    return f"max_abs={m['max_abs']:.4e} mean_abs={m['mean_abs']:.4e} rel={m['rel']:.4e} cos={m['cos']:.6f}"


def fmt_chunks(c):
    return "[" + " ".join(f"{x:.2e}" for x in c) + "]"


# ----------------------------------------------------------------------------- model A (paper 1)
def build_model_a(args, wan_name, device, out_dir):
    """Paper 1's own construction path. Mirrors utils/inject_eval.py:61-70 (the existing eval-driver recipe for
    CausalLoRADiffusionTrainer): merge default_config + v14e config, skip data / wandb, then _maybe_resume(ckpt).
    _build_model (trainer.py:694-835) does: WanDiffusionWrapper(is_causal=True, timestep_shift=5.0) ->
    num_frame_per_block=3, context_shift=context_frames//nfb=1 -> apply_action_patches -> ActionModulationProjection +
    ActionTokenProjection, action_tokens_per_frame=1, adjust_seq_len_for_action_tokens(21,1) -> _apply_lora(r256,a256).
    _maybe_resume (trainer.py:1337-1427) loads 'lora' (set_peft_model_state_dict), 'action_projection',
    'action_token_projection'."""
    from omegaconf import OmegaConf
    from trainer.causal_diffusion_teacher_train import CausalLoRADiffusionTrainer

    cfg = OmegaConf.merge(OmegaConf.load(str(REPO / "configs" / "default_config.yaml")), OmegaConf.load(args.config))
    os.environ["ARRWM_ACTION_ENCODER"] = str(cfg.get("teacher_action_encoder", "pca_raw"))
    cfg.logdir = str(out_dir / "trainer_logdir")
    cfg.auto_resume = False
    cfg.control_test = False
    cfg.save_checkpoints = False
    cfg.skip_train_dataloader = True
    cfg.disable_wandb = True
    cfg.action_critic_enabled = False   # critic is a separate head; it does not touch the DiT forward
    cfg.model_name = wan_name
    trainer = CausalLoRADiffusionTrainer(cfg)
    trainer.config.resume_from = args.ckpt
    trainer.start_step = 0
    try:
        trainer._maybe_resume()
    except Exception as exc:  # optimizer-state restore is irrelevant here; load the three model keys the same way
        print(f"[A] _maybe_resume raised {exc!r}; loading lora/action_projection/action_token_projection with the "
              f"same calls as trainer.py:1365,1421,1426", flush=True)
        from peft import set_peft_model_state_dict
        ck = torch.load(args.ckpt, map_location="cpu")
        set_peft_model_state_dict(trainer.model.model, ck["lora"])
        trainer.action_projection.load_state_dict(ck["action_projection"])
        trainer.action_token_projection.load_state_dict(ck["action_token_projection"])
        del ck
    trainer.optimizer = None      # free Adam state
    gc.collect()
    torch.cuda.empty_cache()
    wrapper = trainer.model
    wrapper.eval()
    return trainer, wrapper


def verify_a_loaded(trainer, ck):
    from peft import get_peft_model_state_dict
    cur = get_peft_model_state_dict(trainer.model.model)
    n_bad = sum(1 for k, v in ck["lora"].items() if k not in cur or not torch.equal(cur[k].detach().cpu(), v.cpu()))
    for key, mod in (("action_projection", trainer.action_projection),
                     ("action_token_projection", trainer.action_token_projection)):
        sd = mod.state_dict()
        n_bad += sum(1 for k, v in ck[key].items() if not torch.equal(sd[k].detach().cpu(), v.cpu()))
    base = trainer.model.model.get_base_model()
    print(f"[A] checkpoint load check: {len(ck['lora'])} LoRA tensors + projections, mismatches={n_bad}; "
          f"nfb={base.num_frame_per_block} context_shift={base.context_shift} "
          f"tf_rope_offset_frames={getattr(base, 'tf_rope_offset_frames', None)} (None -> context_shift*nfb=3) "
          f"tf_use_causal_mask={getattr(base, 'tf_use_causal_mask', True)} a_per_f={base.action_tokens_per_frame}",
          flush=True)
    return n_bad == 0


# ----------------------------------------------------------------------------- model B (paper 2)
def build_model_b(args, wan_name, device):
    from types import SimpleNamespace
    from utils.wan_wrapper import WanDiffusionWrapper
    from model.action_model_patch import apply_action_patches_critic
    from model.action_modulation import ActionModulationProjection, ActionTokenProjection
    from model.dmd_action_forcing import ActionForcingDMD

    dtype = torch.bfloat16                                            # model/base.py:55 (mixed_precision: true)
    # model/base.py:202-208
    rs = WanDiffusionWrapper(model_name=wan_name, is_causal=False, timestep_shift=5.0)
    # model/base.py:177-178, 213-214 (real_score_num_gt_chunks default 2 -> 4*npb frames)
    real_scorer_num_frames = (2 + 2) * NFB
    rs._base_seq_len = real_scorer_num_frames * 1560
    rs.seq_len = rs._base_seq_len
    # model/base.py:215-227
    apply_action_patches_critic(rs)
    rs.model.action_tokens_per_frame = 1
    rs.adjust_seq_len_for_action_tokens(num_frames=real_scorer_num_frames, action_per_frame=1)
    rs.model.requires_grad_(False)
    # model/dmd_action_forcing.py:4069-4079 (n_score_frames = num_training_frames = 21)
    rs._base_seq_len = F * 1560
    rs.seq_len = rs._base_seq_len
    rs.adjust_seq_len_for_action_tokens(num_frames=F, action_per_frame=1)

    # Projection templates the teacher copies are deep-copied from: model/base.py:265-280 and 310-325
    # (raw_action_dim=2, action_modulation_activation=silu in configs/action_forcing_phase1.yaml).
    model_dim = int(getattr(rs.model, "dim", 2048))
    ap = ActionModulationProjection(action_dim=2, activation="silu", hidden_dim=model_dim, num_frames=1,
                                    zero_init=True).to(device=device, dtype=dtype)
    atp = ActionTokenProjection(action_dim=2, activation="silu", hidden_dim=model_dim,
                                zero_init=True).to(device=device, dtype=dtype)

    # REUSED verbatim: ActionForcingDMD._load_real_score_with_v14_lora (dmd_action_forcing.py:6013-6283),
    # legacy frozen-teacher branch (real_teacher_train_online=False), with scorer_teacher_action_proj=True
    # (dmd_action_forcing.py:1701-1702) so it also builds self._teacher_proj from the checkpoint.
    stub = SimpleNamespace(
        real_score=rs,
        fake_score=SimpleNamespace(model=SimpleNamespace()),
        real_score_frozen=None,
        dtype=dtype,
        scorer_teacher_action_proj=True,
        scorer_tf_causal_mask=True,
        action_projection=ap,
        action_token_projection=atp,
        _teacher_proj=None,
        real_teacher_train_online=False,
        dmd_frozen_teacher_pass_enabled=False,
        real_teacher_causal_mask=True,
        cfg_uncond_keep_actions=False,
        _collect_target_modules=ActionForcingDMD._collect_target_modules,
        _assert_lora_load_ok=ActionForcingDMD._assert_lora_load_ok,
    )
    dargs = SimpleNamespace(v14_teacher_checkpoint=args.ckpt, v14_lora=None, fake_score_causal_mask=True)
    ActionForcingDMD._load_real_score_with_v14_lora(stub, dargs, device)

    # model/dmd_action_forcing.py:5281-5312 (TF context attrs on the scorer DiT)
    m = rs.model.get_base_model() if hasattr(rs.model, "get_base_model") else rs.model
    m.context_shift = 1
    m.tf_rope_offset_frames = NFB
    m.num_frame_per_block = NFB
    m.block_mask = None
    if hasattr(m, "_tf_block_mask_cache"):
        m._tf_block_mask_cache = {}
    for blk in getattr(m, "blocks", []):
        blk.self_attn.tf_causal_mask = bool(stub.scorer_tf_causal_mask)
        blk.self_attn.tf_mask_nfb = NFB
        blk.self_attn.tf_mask_context_shift = 1
    rs.model.requires_grad_(False)
    rs.model.eval()
    print(f"[B] real_score: {type(m).__name__} dtype={next(m.parameters()).dtype} a_per_f={m.action_tokens_per_frame} "
          f"tf_rope_offset_frames={m.tf_rope_offset_frames} context_shift={m.context_shift} nfb={m.num_frame_per_block} "
          f"teacher_proj={'yes' if stub._teacher_proj is not None else 'NO'}", flush=True)
    return rs, stub


def build_b_conditional(stub, prompt, z_noisy, z_clean):
    """Replicates model/dmd_action_forcing.py:16695-16704 (noisy + clean halves through
    ActionForcingDMD._build_scorer_conditional, which is REUSED)."""
    from model.dmd_action_forcing import ActionForcingDMD
    noisy_cond, _ = ActionForcingDMD._build_scorer_conditional(stub, prompt_embeds=prompt, gt_actions=z_noisy)
    clean_cond, _ = ActionForcingDMD._build_scorer_conditional(stub, prompt_embeds=prompt, gt_actions=z_clean)
    cond = dict(noisy_cond)
    cond["_action_modulation_clean"] = clean_cond.get("_action_modulation")
    cond["_action_tokens_clean"] = clean_cond.get("_action_tokens")
    return cond


# ----------------------------------------------------------------------------- inputs
def build_inputs(args, scheduler, device):
    g = torch.Generator().manual_seed(args.seed)
    if args.latents:
        video = torch.load(args.latents, map_location="cpu").float()
        assert tuple(video.shape) == (1, F + NFB, 16, 60, 104), video.shape
    else:  # temporally correlated unit-variance latents (AR(1), rho=0.9) -- consecutive frames related like video
        video = torch.empty(1, F + NFB, 16, 60, 104)
        video[:, 0] = torch.randn(1, 16, 60, 104, generator=g)
        for f in range(1, F + NFB):
            video[:, f] = 0.9 * video[:, f - 1] + math.sqrt(1 - 0.81) * torch.randn(1, 16, 60, 104, generator=g)
    if args.prompt_embeds:
        prompt = torch.load(args.prompt_embeds, map_location="cpu").float()
        if prompt.dim() == 2:
            prompt = prompt[None]
        assert prompt.shape[-1] == 4096, prompt.shape
    else:  # T5-like: 64 real tokens, zero padding to 512 (WanTextEncoder zeros the pad)
        prompt = torch.zeros(1, 512, 4096)
        prompt[:, :64] = 0.2 * torch.randn(1, 64, 4096, generator=g)
    # commands: tanh-PCA-like dims [0,1] in [-0.5, 0.5], constant per 3-frame chunk, multiples of 1/64 so the bf16
    # copies both trainers make are exact; 8 chunks cover the 24-frame span.
    n_chunks = (F + NFB) // NFB
    zc = torch.round((torch.rand(1, n_chunks, 2, generator=g) - 0.5) * 64) / 64
    z = zc.repeat_interleave(NFB, dim=1)                                       # [1, 24, 2]
    # paper-1 window (trainer.py:2429-2433): clean = frames [0,21), noisy target = [3,24); commands likewise
    clean = video[:, :F]
    target = video[:, NFB:]
    z_clean, z_noisy = z[:, :F], z[:, NFB:]
    noise = torch.randn(target.shape, generator=g)
    grid = scheduler.timesteps.float().cpu()
    sets = []
    for t_req in [float(s) for s in args.t.split(",")]:
        t_val = grid[torch.argmin((grid - t_req).abs())].item()
        t = torch.full((1, F), t_val, dtype=torch.float32)
        # trainer.py:2442-2445 (same scheduler.add_noise call)
        noisy = scheduler.add_noise(target.flatten(0, 1), noise.flatten(0, 1), t.flatten(0, 1)).view_as(target)
        sets.append({"t_req": t_req, "t": t_val, "t_tensor": t.to(device),
                     "noisy": noisy.to(torch.bfloat16).to(device)})
    return {
        "clean": clean.to(torch.bfloat16).to(device),      # bf16-rounded once; A gets .float() of the same values
        "prompt": prompt.to(torch.bfloat16).to(device),
        "z_clean": z_clean.to(torch.bfloat16).to(device),
        "z_noisy": z_noisy.to(torch.bfloat16).to(device),
        "sets": sets,
    }


# ----------------------------------------------------------------------------- forwards
@torch.no_grad()
def run_a(trainer, wrapper, cond, noisy, t, clean):
    # trainer.py:2477-2481: autocast(bf16), forward_model(noisy, conditional, timesteps, clean_x=, aug_t=None)
    with torch.autocast(device_type="cuda", dtype=trainer.autocast_dtype, enabled=trainer.use_mixed_precision):
        out = wrapper(noisy.float(), cond, t, clean_x=clean.float(), aug_t=None)
    return out[0].float(), out[1].float()


@torch.no_grad()
def run_b(rs, cond, noisy, t, clean):
    # dmd_action_forcing.py:16717 aug_t = zeros long [B, N]; :8601-8606 call signature; no autocast on this path
    aug_t = torch.zeros((clean.shape[0], F), device=clean.device, dtype=torch.long)
    out = rs(noisy_image_or_video=noisy, conditional_dict=cond, timestep=t, clean_x=clean, aug_t=aug_t)
    return out[0].float(), out[1].float()


class full_bidir_attention:
    """Context manager: replace the Dec-10 TF mask with the OLD full-bidirectional flash_attention query
    (the pre-Dec-10 body of forward_with_action: flash_attention(q, k, v, k_lens=seq_lens) over all tokens)."""

    def __enter__(self):
        import model.action_model_patch as amp_mod
        from wan.modules.attention import flash_attention
        self.mod, self.orig = amp_mod, amp_mod._tf_causal_flex_attention

        def _full(self_attn, rq, rk, v, *, f_clean, f_noisy, frame_seq):
            return flash_attention(q=rq.type_as(v), k=rk.type_as(v), v=v, window_size=self_attn.window_size)

        amp_mod._tf_causal_flex_attention = _full
        return self

    def __exit__(self, *exc):
        self.mod._tf_causal_flex_attention = self.orig
        return False


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device(args.device)
    if device.index is not None:
        os.environ["LOCAL_RANK"] = str(device.index)
    else:
        os.environ.setdefault("LOCAL_RANK", "0")
        device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
    torch.cuda.set_device(device)
    os.environ["ARRWM_ROPE_DEBUG"] = "1"  # B's self-attn prints its clean/noisy RoPE ranges (first 4 calls)

    wan_root = Path(args.wan_root)
    wan_name = wan_root.name
    import utils.wan_wrapper as ww
    ww._default_wan_model_path = str(wan_root.parent) + "/"   # same override as utils/play_world_model.py:207
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.ckpt).resolve().parent.parent / f"v1_teacher_equivalence_{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"[v1] ckpt={args.ckpt}\n[v1] wan={wan_root}\n[v1] out={out_dir}", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    ck = {k: ck[k] for k in ("lora", "action_projection", "action_token_projection")}

    # ---- build both models
    trainer, wa = build_model_a(args, wan_name, device, out_dir)
    load_ok = verify_a_loaded(trainer, ck)
    rs, stub = build_model_b(args, wan_name, device)
    proj_ok = all(
        all(torch.equal(sd[k].detach().float().cpu(), v.float().to(sd[k].dtype).float().cpu()) for k, v in ck[key].items())
        for key, sd in (("action_projection", stub._teacher_proj[0].state_dict()),
                        ("action_token_projection", stub._teacher_proj[1].state_dict())))
    print(f"[B] teacher projections == checkpoint (in bf16): {proj_ok}   [t+{time.time() - t0:.0f}s]", flush=True)
    del ck

    inp = build_inputs(args, trainer.scheduler, device)
    clean, prompt = inp["clean"], inp["prompt"]

    # ---- conditionals: A via trainer._build_conditional (trainer.py:1581-1589, called outside autocast as at
    # trainer.py:2436); B via ActionForcingDMD._build_scorer_conditional (bf16 projections)
    with torch.no_grad():
        cond_a = trainer._build_conditional(prompt, inp["z_noisy"], inp["z_clean"], F)
        cond_b = build_b_conditional(stub, prompt, inp["z_noisy"], inp["z_clean"])
    results = {"t_levels": [], "cond": {}, "load_ok": load_ok, "proj_ok": proj_ok}
    print("\n== conditional tensors, A (paper-1 fp32 projections) vs B (paper-2 bf16 copies) ==")
    for k in ("_action_modulation", "_action_modulation_clean", "_action_tokens", "_action_tokens_clean"):
        m = compare(cond_a[k], cond_b[k])
        results["cond"][k] = m
        print(f"  {k:26s} {fmt(m)}")
    cond_a_for_b = {k: (v.to(torch.bfloat16) if torch.is_tensor(v) else v) for k, v in cond_a.items()}

    # ---- forwards per noise level
    outs = {}
    for s in inp["sets"]:
        t, noisy = s["t_tensor"], s["noisy"]
        ts = time.time()
        fa, xa = run_a(trainer, wa, cond_a, noisy, t, clean)
        fb, xb = run_b(rs, cond_b, noisy, t, clean)
        fb2, xb2 = run_b(rs, cond_a_for_b, noisy, t, clean)
        with full_bidir_attention():
            fbu, xbu = run_b(rs, cond_b, noisy, t, clean)
        outs[s["t"]] = {"fa": fa.cpu(), "xa": xa.cpu(), "fb": fb.cpu()}
        r = {"t_req": s["t_req"], "t": s["t"],
             "flow_A_vs_B": compare(fa, fb), "x0_A_vs_B": compare(xa, xb),
             "flow_A_vs_B_condA": compare(fa, fb2),
             "flow_A_vs_Bunmasked": compare(fa, fbu), "x0_A_vs_Bunmasked": compare(xa, xbu),
             "chunks_A_vs_B": per_chunk_rel(fa, fb), "chunks_A_vs_Bunmasked": per_chunk_rel(fa, fbu),
             "B_vs_Bunmasked": compare(fb, fbu)}
        results["t_levels"].append(r)
        print(f"\n== t={s['t']:.2f} (requested {s['t_req']:g}) [{time.time() - ts:.0f}s] ==")
        print(f"  flow  A vs B            {fmt(r['flow_A_vs_B'])}")
        print(f"  x0    A vs B            {fmt(r['x0_A_vs_B'])}")
        print(f"  flow  A vs B(cond A)    {fmt(r['flow_A_vs_B_condA'])}   <- backbone only")
        print(f"  flow  A vs B-unmasked   {fmt(r['flow_A_vs_Bunmasked'])}   <- pre-Dec-10 query")
        print(f"  x0    A vs B-unmasked   {fmt(r['x0_A_vs_Bunmasked'])}")
        print(f"  per-chunk rel A vs B          {fmt_chunks(r['chunks_A_vs_B'])}")
        print(f"  per-chunk rel A vs B-unmasked {fmt_chunks(r['chunks_A_vs_Bunmasked'])}")
        del fa, xa, fb, xb, fb2, xb2, fbu, xbu
        torch.cuda.empty_cache()

    # ---- numerics floor: A with its weights cast to bf16 (same query, same autocast)
    wa.model.to(torch.bfloat16)
    print("\n== numerics floor: A(fp32 weights) vs A(bf16 weights) ==")
    for s, r in zip(inp["sets"], results["t_levels"]):
        fa16, _ = run_a(trainer, wa, cond_a, s["noisy"], s["t_tensor"], clean)
        r["flow_floor_A32_vs_A16"] = compare(outs[s["t"]]["fa"].to(device), fa16)
        print(f"  t={s['t']:.2f} flow {fmt(r['flow_floor_A32_vs_A16'])}")
        del fa16

    # ---- free A
    del trainer, wa, cond_a, cond_a_for_b
    gc.collect()
    torch.cuda.empty_cache()

    # ---- causality / no-future-leakage on B (first noise level)
    k = int(args.perturb_chunk)
    assert 1 <= k < F // NFB, "--perturb-chunk must be in 1..6"
    s0 = inp["sets"][0]
    t, noisy = s0["t_tensor"], s0["noisy"]
    g = torch.Generator().manual_seed(args.seed + 1)
    clean_p = clean.clone()
    clean_p[:, NFB * k:NFB * (k + 1)] += torch.randn(clean_p[:, NFB * k:NFB * (k + 1)].shape, generator=g).to(
        device=device, dtype=clean.dtype)
    noisy_p = noisy.clone()
    noisy_p[:, NFB * k:NFB * (k + 1)] = torch.randn(noisy_p[:, NFB * k:NFB * (k + 1)].shape, generator=g).to(
        device=device, dtype=noisy.dtype)
    caus = {}
    for variant in ("masked", "unmasked"):
        ctx = full_bidir_attention() if variant == "unmasked" else None
        if ctx:
            ctx.__enter__()
        try:
            ref, _ = run_b(rs, cond_b, noisy, t, clean)
            pc, _ = run_b(rs, cond_b, noisy, t, clean_p)
            pn, _ = run_b(rs, cond_b, noisy_p, t, clean)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        if variant == "masked":
            rep = compare(outs[s0["t"]]["fb"].to(device), ref)
            caus["masked_rerun_repro"] = rep
        for name, pert in (("clean", pc), ("noisy", pn)):
            ch = per_chunk_rel(ref, pert)
            prot = ref[:, :NFB * k].double()
            d = (pert[:, :NFB * k].double() - prot)
            caus[f"{variant}_{name}"] = {
                "chunks_rel": ch,
                "protected_max_abs": d.abs().max().item(),
                "protected_rel": (d.norm() / prot.norm()).item(),
                "perturbed_chunk_rel": ch[k],
                "later_noisy_chunks_rel": ch[k + 1:],
            }
        del ref, pc, pn
        torch.cuda.empty_cache()
    results["causality"] = caus
    print(f"\n== no-future-leakage on B (t={s0['t']:.2f}, perturb chunk k={k}; protected = noisy chunks 0..{k - 1}) ==")
    print(f"  B re-run reproducibility: {fmt(caus['masked_rerun_repro'])}")
    for variant in ("masked", "unmasked"):
        for name in ("clean", "noisy"):
            c = caus[f"{variant}_{name}"]
            print(f"  [{variant:8s}] perturb {name:5s} chunk {k}: protected max_abs={c['protected_max_abs']:.3e} "
                  f"rel={c['protected_rel']:.3e} | chunk-{k} rel={c['perturbed_chunk_rel']:.3e} | "
                  f"per-chunk {fmt_chunks(c['chunks_rel'])}")

    # ---- verdict
    checks = []
    checks.append(("A checkpoint loaded exactly (LoRA + projections)", load_ok))
    checks.append(("B teacher projections == checkpoint", proj_ok))
    for r in results["t_levels"]:
        for key in ("flow_A_vs_B", "x0_A_vs_B"):
            m = r[key]
            checks.append((f"t={r['t']:.1f} {key}: rel {m['rel']:.3e} < {REL_TOL} and cos {m['cos']:.6f} > {COS_TOL}",
                           m["rel"] < REL_TOL and m["cos"] > COS_TOL))
    for name in ("clean", "noisy"):
        c = caus[f"masked_{name}"]
        checks.append((f"B no leakage: perturb {name} chunk {k} -> noisy chunks <{k} rel {c['protected_rel']:.2e} "
                       f"< {CAUSAL_TOL} (max_abs {c['protected_max_abs']:.2e})", c["protected_rel"] < CAUSAL_TOL))
        checks.append((f"B leakage test not vacuous: chunk {k} moved rel {c['perturbed_chunk_rel']:.2e} > {EFFECT_MIN}",
                       c["perturbed_chunk_rel"] > EFFECT_MIN))
    ok = all(v for _, v in checks)
    results["checks"] = [{"check": c, "pass": bool(v)} for c, v in checks]
    results["PASS"] = ok

    print("\n================ V1 TEACHER EQUIVALENCE SUMMARY ================")
    for c, v in checks:
        print(f"  [{'PASS' if v else 'FAIL'}] {c}")
    print("  informational:")
    for r in results["t_levels"]:
        print(f"    t={r['t']:.1f}: old unmasked query vs A rel={r['flow_A_vs_Bunmasked']['rel']:.3e} "
              f"cos={r['flow_A_vs_Bunmasked']['cos']:.5f} | backbone-only (A's cond) rel="
              f"{r['flow_A_vs_B_condA']['rel']:.3e} | bf16-weight floor rel={r['flow_floor_A32_vs_A16']['rel']:.3e}")
    for name in ("clean", "noisy"):
        c = caus[f"unmasked_{name}"]
        print(f"    old unmasked query, perturb {name} chunk {k}: earlier chunks moved rel={c['protected_rel']:.3e} "
              f"({'LEAKS future' if c['protected_rel'] >= CAUSAL_TOL else 'no leak'})")
    c = caus["masked_noisy"]
    print(f"    masked, perturb noisy chunk {k}: later noisy chunks rel {fmt_chunks(c['later_noisy_chunks_rel'])} "
          f"(v14e mask: noisy blocks never see other noisy blocks -> expected ~0)")
    print(f"  OVERALL: {'PASS' if ok else 'FAIL'}   (elapsed {time.time() - t0:.0f}s)")
    with open(out_dir / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"  results -> {out_dir / 'results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
