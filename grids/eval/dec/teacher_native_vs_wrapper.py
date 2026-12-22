#!/usr/bin/env python3
"""Arm B diagnosis: is the degradation of the 20-step teacher caused by the
generate_ar wrapper / the runner's cache scheme, or does the teacher's own
recorder sampler do the same on this panel input?

For one panel context and a few actions it produces, from the SAME weights
(LoRA-merged teacher), the SAME seed latents, actions, neutral prompt and the
SAME per-chunk initial noise (``torch.Generator(seed_base + chunk)``, fp32,
exactly what ``stream_causal_chain`` draws):

  native         utils/causal_chain_rollout.py::stream_causal_chain, untouched:
                 the recorder path of gen_lmdb_14e.py (absolute action-aware
                 cached RoPE, 27-frame buffer, 20 Euler steps)
  native_irope   the same function with the Infinity-RoPE patch installed
                 (isolates the positional scheme from generate_ar's bookkeeping)
  wrapper        ODEChainPipeline.generate_ar + TeacherEulerSampler, i.e. Arm B
                 (21-frame buffer, Infinity-RoPE), noise overridden to match
  native_<N>     optional: recorder path at N steps (e.g. 48), for information

and reports per generated chunk the latent std of each variant and the relative
L2 difference to ``native``, decodes every variant to an mp4 and writes a
side-by-side.  Before the 21-frame buffer rolls (generated chunks 1-4) the three
20-step variants must agree to rounding if the wrapper is faithful; from chunk
5 on ``wrapper`` slides its window and may legitimately differ.

Verdict line:
  DIAG_RESULT wrapper_matches_native=<True|False> ...
    True  -> whatever the videos show is the teacher's own recorder behaviour
             on this input (context / prompt / seed actions), not the wrapper;
    False -> the first differing chunk and variant localise the fault
             (native_irope differs: positional scheme; only wrapper differs:
             generate_ar cache handling or the sampler hook).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import teacher_panel32_runner as tpr  # noqa: E402  (unchanged Arm B module, same directory)

base = tpr.base


class NoiseOverrideSampler(tpr.TeacherEulerSampler):
    """TeacherEulerSampler whose chunk c starts from a supplied fp32 noise tensor."""

    def __init__(self, *args, noises, **kwargs):
        super().__init__(*args, **kwargs)
        self._noises = noises

    def _forward(self, *args, **kwargs):
        t0 = float(kwargs["timestep"].reshape(-1)[0])
        if t0 != self.ctx_t and self._index_of(t0) == 0:
            kwargs = dict(kwargs)
            kwargs["noisy_image_or_video"] = self._noises[len(self.chunks)].to(torch.float32)
        return super()._forward(*args, **kwargs)


def chunk_noises(seed_base: int, chunks: int, device) -> list[torch.Tensor]:
    """The initial noises stream_causal_chain draws for blocks 0..chunks-1."""
    result = []
    for b in range(chunks):
        g = torch.Generator(device=device).manual_seed(seed_base + b)
        result.append(torch.randn([1, 3, 16, 60, 104], dtype=torch.float32, device=device, generator=g))
    return result


@torch.no_grad()
def decode(vae, latents: torch.Tensor) -> np.ndarray:
    vae.model.clear_cache()
    frames = []
    try:
        for start in range(0, latents.shape[1], 3):
            pixels = vae.decode_to_pixel(latents[:, start:start + 3].float(), use_cache=True)
            video = (0.5 * (pixels[0].float() + 1.0)).clamp(0, 1)
            frames.append((video.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8))
    finally:
        vae.model.clear_cache()
    return np.concatenate(frames, axis=0)


def write_mp4(path: Path, frames: np.ndarray, fps: float = 16.0) -> None:
    h, w = frames.shape[1], frames.shape[2]
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
         "-crf", "18", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    _, err = proc.communicate(np.ascontiguousarray(frames).tobytes())
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {err.decode(errors='replace')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--bundle-index", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--wan-model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", default="frodobots-u31")
    parser.add_argument("--actions", default="F")
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--extra-native-steps", type=int, default=48, help="0 = skip")
    parser.add_argument("--match-tolerance", type=float, default=0.15,
                        help="relative L2 difference allowed on generated chunks 1-4")
    args = parser.parse_args()
    actions = [a for a in args.actions.split(",") if a]
    assert set(actions) <= set(base.ACTION_ORDER) and 1 <= args.chunks <= 12
    base.check_inference_environment()

    from grids.eval.panel32_manifest import load_panel_manifest
    panel = load_panel_manifest(args.panel_manifest, verify_sources=False)
    _, source_rows = base.load_source_rows(args.source_provenance, panel)
    _, bundle_rows, prompt_embeds, _ = base.load_bundle_index(args.bundle_index, panel)
    context = {c.context_id: c for c in panel.contexts}[args.context]
    bundle, _ = base.load_context_bundle(
        context, bundle_rows[context.context_id], source_rows[context.context_id], panel)
    args.output.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ["ODE_EVAL_BUILD"] = "1"
    import utils.eval_causal_AR as eval_ar
    from utils.causal_chain_rollout import stream_causal_chain
    from utils.infinity_rope import infinity_rope_active, is_active
    from utils.scheduler import FlowMatchScheduler

    pipeline = eval_ar.ODEChainPipeline("cuda")
    pipeline.build(config_path=str(args.config), teacher_checkpoint=str(args.teacher_checkpoint),
                   wan_model_root=str(args.wan_model_root), build_evaluators=False)
    pipeline.ode_model.to(pipeline.device).eval()
    device, dtype = torch.device(pipeline.device), pipeline.dtype
    base_dit = pipeline.wrapper.model
    if hasattr(base_dit, "get_base_model"):
        base_dit = base_dit.get_base_model()
    seed_frames = base.SEED_LATENT_FRAMES
    total = seed_frames + 3 * args.chunks
    seed_base = base.sampling_seed(context.context_id)
    report = {"context": context.context_id, "chunks": args.chunks, "steps": args.steps,
              "seed_base": seed_base, "actions": {}, "buffer_rolls_from_generated_chunk": 5}
    overall_match = True

    for action in actions:
        seed = bundle["seed"].float().unsqueeze(0).to(device)
        z = base.build_action_tensor(bundle["seed_actions"], action, device=device)[:, :total]
        z = z.to(dtype)
        prompt = prompt_embeds.to(device=device, dtype=dtype)
        noises = chunk_noises(seed_base, args.chunks, device)
        variants: dict[str, torch.Tensor] = {}
        timings: dict[str, float] = {}

        def native(steps: int) -> torch.Tensor:
            return stream_causal_chain(
                pipeline.wrapper, pipeline.action_projection, pipeline.action_token_projection,
                prompt, seed.clone(), z, gen_chunks=args.chunks, eval_steps=steps,
                dtype=dtype, device=device, nfb=3, seed_base=seed_base).float()

        assert not is_active(), "Infinity-RoPE must not be installed for the native variant"
        t0 = time.time(); variants["native"] = native(args.steps); timings["native"] = time.time() - t0
        with infinity_rope_active(True, base_dit):
            assert is_active()
            t0 = time.time(); variants["native_irope"] = native(args.steps); timings["native_irope"] = time.time() - t0

        sampler = NoiseOverrideSampler(
            pipeline.wrapper, FlowMatchScheduler, steps=args.steps, device=device,
            commit_dtype=dtype, context_noise_timestep=0.0, match_student_noise=False, noises=noises)
        sampler.check_against_wrapper_schedule()
        rungs = sampler.timesteps.to(device=device, dtype=torch.float32)
        pipeline.denoising_step_list = rungs
        pipeline.ode_model.denoising_step_list = rungs.clone()
        t0 = time.time()
        with infinity_rope_active(True, base_dit):
            with sampler:
                variants["wrapper"] = pipeline.generate_ar(
                    prompt_embeds=prompt_embeds, noisy_fa_full=z.float(), initial_latents=seed,
                    num_gen_chunks=args.chunks, cache_chunks=base.CACHE_CHUNKS, chunks_per_step=1,
                    context_noise_timestep=0.0, ar_cache=False, cache_refresh="append",
                    carn_seam_affine_lambda=0.0).float()
        timings["wrapper"] = time.time() - t0
        if args.extra_native_steps:
            t0 = time.time()
            variants[f"native_{args.extra_native_steps}"] = native(args.extra_native_steps)
            timings[f"native_{args.extra_native_steps}"] = time.time() - t0

        ref = variants["native"]
        rows = []
        for c in range(args.chunks):
            lo = seed_frames + 3 * c
            row = {"chunk": c + 1}
            for name, lat in variants.items():
                block = lat[:, lo:lo + 3]
                row[f"std_{name}"] = float(block.std())
                if name != "native":
                    row[f"rel_{name}"] = float((block - ref[:, lo:lo + 3]).norm() / ref[:, lo:lo + 3].norm())
            rows.append(row)
        pre_roll = rows[:4]
        worst_wrapper = max(r["rel_wrapper"] for r in pre_roll)
        worst_irope = max(r["rel_native_irope"] for r in pre_roll)
        match = worst_wrapper <= args.match_tolerance
        overall_match &= match
        first_bad = next((r["chunk"] for r in rows[:4] if r["rel_wrapper"] > args.match_tolerance), None)
        report["actions"][action] = {
            "rows": rows, "seconds": timings, "seed_std": float(seed.std()),
            "wrapper_matches_native_chunks_1to4": match,
            "max_rel_wrapper_chunks_1to4": worst_wrapper,
            "max_rel_native_irope_chunks_1to4": worst_irope,
            "first_mismatching_chunk": first_bad,
            "sampler_x0_consistency_max": max(ch["x0_consistency_max_abs"] for ch in sampler.chunks),
        }
        names = list(variants)
        print(f"[diag] {context.context_id} {action}  seed std {float(seed.std()):.3f}  "
              f"(rel = ||variant - native|| / ||native|| per generated chunk)")
        print("  chunk  " + "  ".join(f"std_{n:>13s}" for n in names)
              + "  " + "  ".join(f"rel_{n:>13s}" for n in names if n != "native"))
        for r in rows:
            print(f"  {r['chunk']:5d}  " + "  ".join(f"{r['std_' + n]:17.4f}" for n in names)
                  + "  " + "  ".join(f"{r['rel_' + n]:17.4f}" for n in names if n != "native"))
        decoded = {name: decode(pipeline.vae, lat) for name, lat in variants.items()}
        for name, frames in decoded.items():
            write_mp4(args.output / f"{context.context_id}_{action}_{name}.mp4", frames)
        write_mp4(args.output / f"{context.context_id}_{action}_SIDE_BY_SIDE_{'_'.join(names)}.mp4",
                  np.concatenate([decoded[n][:, ::2, ::2] for n in names], axis=2))
        print(f"[diag] {action}: wrapper_matches_native(chunks 1-4)={match} "
              f"max_rel_wrapper={worst_wrapper:.4f} max_rel_native_irope={worst_irope:.4f} "
              f"seconds={ {k: round(v, 1) for k, v in timings.items()} }", flush=True)

    report["wrapper_matches_native"] = bool(overall_match)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"DIAG_RESULT wrapper_matches_native={overall_match} tolerance={args.match_tolerance} "
          f"output={args.output}")
    print("  True : the videos show the teacher's own recorder behaviour on this panel input "
          "(not a wrapper fault). False: see first_mismatching_chunk / rel_native_irope in report.json.")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
