#!/usr/bin/env python3
"""Arm B: the many-step teacher on the locked panel, through the student's eval path.

What this module does
---------------------
It runs the *teacher* weights (the LoRA-merged Action Forcing DiT that
``ODERegression`` builds from ``causal_lora_step0005000.pt``; no student
checkpoint is overlaid) for 40 chunks on every panel context/action, using

* the UNCHANGED panel I/O of ``grids/eval/ode_panel32_runner.py`` (same
  manifests, 9-latent seed bundles, three-real-chunk clean fill, action tensor,
  neutral prompt embedding, seed rule, causal chunk decode, H.264 packaging,
  sidecar contract), all imported from that module, and
* the UNCHANGED ``ODEChainPipeline.generate_ar`` rollout of
  ``utils/eval_causal_AR.py`` (same KV buffer, 21-frame attention span,
  Infinity-RoPE, append commit at t=0) -- i.e. exactly the context window and
  positional scheme the four-step students were evaluated with,

and replaces ONLY the per-chunk sampler: instead of the student's four-rung
x0-restart, each chunk is integrated with the teacher's own deterministic
Euler sampler -- ``FlowMatchScheduler(shift=5.0, sigma_min=0.0,
extra_one_step=True).set_timesteps(N)`` followed by ``scheduler.step`` on the
raw flow prediction, in fp32 -- which is line for line what
``utils/causal_chain_rollout.py::stream_causal_chain`` does and therefore what
``gen_lmdb_14e.py`` used (N=20) to record the distillation data.

How (no existing file is edited)
--------------------------------
``generate_ar`` calls ``self.wrapper(...)`` once per rung and then re-noises the
returned x0 with ``scheduler.add_noise``.  :class:`TeacherEulerSampler` wraps
``wrapper.forward`` for the duration of one rollout:

* a denoise call at schedule index ``k`` is fed the sampler's own fp32 state
  ``x_k`` (the tensor ``generate_ar`` passes is ignored for ``k > 0``; for
  ``k == 0`` it is the chunk's initial noise and is adopted), the real forward
  runs, and ``x_{k+1} = scheduler.step(flow, t_k, x_k)`` is returned in the
  ``pred_x0`` slot.  After the last index that value *is* the Euler endpoint
  (sigma -> 0), so ``generate_ar`` emits and commits exactly the teacher's
  sample;
* the commit forward (t = 0 after a finished chunk) is passed through with the
  latent cast to the autocast dtype, as ``stream_causal_chain`` does, and the
  per-chunk statistics are recorded there.

Noise matching.  ``generate_ar`` draws 1 initial + (rungs-1) re-noise tensors
per chunk from the global CUDA generator.  With 20 rungs it would draw 19
(unused) re-noise tensors, so chunk c>0 would start from different noise than
the four-step rows.  The sampler snapshots the generator state after the third
re-noise draw and restores it at commit, so every chunk starts from the SAME
initial noise as the published four-step KL/MSE rows and Arm A (same seed
rule, same stream position).  ``--no-match-student-noise`` disables this.

Alternative (not implemented here, documented in the README): call
``stream_causal_chain`` directly.  That is the recording code path itself, but
it uses absolute cached RoPE with a 27-frame buffer that never rolled during
recording (9 seed + 18 generated frames); over 129 frames its cache rolls with
stale rotations and unbounded positions, so a long rollout would differ from
the student evaluation in the positional scheme as well as in the sampler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Optional

import numpy as np
import torch


HERE = Path(__file__).resolve()
CODE_ROOT = Path(os.environ.get("ARRWM_CODE_ROOT") or HERE.parents[3]).resolve()
if not (CODE_ROOT / "grids" / "eval" / "ode_panel32_runner.py").is_file():
    raise SystemExit(
        f"ARRWM_CODE_ROOT={CODE_ROOT} does not contain grids/eval/ode_panel32_runner.py"
    )
for _path in (CODE_ROOT / "action-forcing", CODE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from grids.eval import ode_panel32_runner as base  # noqa: E402  (unchanged runner)
from grids.eval.panel32_manifest import load_panel_manifest, sha256_file  # noqa: E402


SCHEMA_VERSION = 1
SAMPLER_ID = "teacher_flowmatch_euler_shift5_extra_one_step_fp32_via_generate_ar_v1"
WEIGHTS_ID = "teacher_lora_merged_by_ODERegression_no_student_overlay"
STUDENT_RUNGS = len(base.DENOISING_RUNGS)        # 4: draws/chunk of the 4-step rows
LOG = logging.getLogger("dec.teacher_panel32")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise base.ContractError(message)


def _rng_get(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.get_rng_state()


def _rng_set(state, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor_fingerprint(value: torch.Tensor) -> str:
    """Short content hash of a tensor (fp32 bytes); used to compare noise."""
    data = value.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


class TeacherEulerSampler:
    """Run the teacher's Euler sampler inside ``generate_ar`` (see module doc)."""

    def __init__(
        self,
        wrapper,
        scheduler_cls,
        *,
        steps: int,
        device: torch.device,
        commit_dtype: torch.dtype,
        shift: float = 5.0,
        context_noise_timestep: float = 0.0,
        match_student_noise: bool = True,
        student_rungs: int = STUDENT_RUNGS,
    ) -> None:
        _require(steps >= 2, "teacher sampler needs at least two steps")
        self.wrapper = wrapper
        self.device = torch.device(device)
        self.commit_dtype = commit_dtype
        self.steps = int(steps)
        self.ctx_t = float(context_noise_timestep)
        # Exactly the scheduler stream_causal_chain builds.
        self.sched = scheduler_cls(shift=shift, sigma_min=0.0, extra_one_step=True)
        self.sched.set_timesteps(num_inference_steps=self.steps, denoising_strength=1.0)
        self.timesteps = self.sched.timesteps.detach().clone().to(torch.float32).cpu()
        self.sigmas = self.sched.sigmas.detach().clone().to(torch.float64).cpu()
        _require(int(self.timesteps.shape[0]) == self.steps, "schedule length mismatch")
        self.match_student_noise = bool(match_student_noise) and self.steps >= student_rungs
        self.student_rungs = int(student_rungs)
        self._orig: Optional[Callable] = None
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        self._lat: Optional[torch.Tensor] = None
        self._k = -1
        self._pending_commit = False
        self._rng_state = None
        self._chunk_t0 = 0.0
        self._chunk_dev = 0.0
        self._chunk_noise_fp = ""
        self.prefill_calls = 0
        self.chunks: list[dict[str, Any]] = []

    def install(self) -> None:
        _require(self._orig is None, "teacher sampler already installed")
        self._orig = self.wrapper.forward
        self.wrapper.forward = self._forward

    def uninstall(self) -> None:
        if self._orig is not None:
            try:
                del self.wrapper.forward          # drop the instance override
            except AttributeError:
                self.wrapper.forward = self._orig
            self._orig = None

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.uninstall()

    def check_against_wrapper_schedule(self) -> dict[str, float]:
        """Every teacher timestep must sit exactly on the wrapper's sigma table.

        The wrapper converts flow to x0 by nearest-timestep lookup in its own
        (1000-step) table.  The sampler itself never uses that x0, but the
        per-step consistency telemetry does, and an off-grid schedule would
        mean this is not the schedule the model was trained on.
        """
        scheduler = getattr(self.wrapper, "scheduler", None)
        if scheduler is None or not hasattr(scheduler, "timesteps"):
            return {"checked": 0.0}
        table_t = scheduler.timesteps.detach().to(torch.float64).cpu()
        table_s = scheduler.sigmas.detach().to(torch.float64).cpu()
        worst_t = worst_s = 0.0
        for k in range(self.steps):
            t = float(self.timesteps[k])
            j = int(torch.argmin((table_t - t).abs()))
            worst_t = max(worst_t, abs(float(table_t[j]) - t))
            worst_s = max(worst_s, abs(float(table_s[j]) - float(self.sigmas[k])))
        _require(worst_t < 1e-2 and worst_s < 1e-5,
                 f"teacher schedule is off the wrapper sigma table: dt={worst_t} dsigma={worst_s}")
        return {"checked": float(self.steps), "max_abs_dt": worst_t, "max_abs_dsigma": worst_s}

    # -- the wrapped forward ----------------------------------------------
    def _index_of(self, t0: float) -> int:
        diffs = (self.timesteps - t0).abs()
        k = int(torch.argmin(diffs))
        _require(float(diffs[k]) < 1e-3,
                 f"generate_ar asked for timestep {t0}, which is not in the teacher schedule")
        return k

    def _forward(self, *args, **kwargs):
        _require(not args, "teacher sampler expects keyword-only wrapper calls")
        _require(self._orig is not None, "teacher sampler is not installed")
        x = kwargs["noisy_image_or_video"]
        t = kwargs["timestep"]
        t_flat = t.reshape(-1).to(torch.float32)
        t0 = float(t_flat[0])
        _require(bool((t_flat == t_flat[0]).all()), "non-uniform block timestep")

        if t0 == self.ctx_t:
            if not self._pending_commit:
                _require(self._k == -1, "cache-refresh forward in the middle of a chunk")
                self.prefill_calls += 1
                return self._orig(**kwargs)
            # Commit of the finished chunk (stream_causal_chain: fwd(lat.to(dtype), ..., t=0)).
            _require(self._lat is not None, "commit without a sampled chunk")
            _require(x.shape == self._lat.shape, "commit tensor shape changed")
            if self._rng_state is not None:
                _rng_set(self._rng_state, self.device)
                self._rng_state = None
            kwargs = dict(kwargs)
            kwargs["noisy_image_or_video"] = x.to(self.commit_dtype)
            out = self._orig(**kwargs)
            _sync(self.device)
            committed = x.detach().to(torch.float32)
            self.chunks.append({
                "chunk": len(self.chunks),
                "mean": float(committed.mean()),
                "std": float(committed.std()),
                "absmax": float(committed.abs().max()),
                "seconds": time.perf_counter() - self._chunk_t0,
                "x0_consistency_max_abs": self._chunk_dev,
                "initial_noise_fingerprint": self._chunk_noise_fp,
            })
            self._lat = None
            self._k = -1
            self._pending_commit = False
            return out

        k = self._index_of(t0)
        if k == 0:
            _require(self._k == -1 and not self._pending_commit,
                     "a new chunk started before the previous one was committed")
            _sync(self.device)
            self._chunk_t0 = time.perf_counter()
            self._chunk_dev = 0.0
            self._lat = x.detach().to(torch.float32).clone()
            self._chunk_noise_fp = tensor_fingerprint(self._lat)
        else:
            _require(self._k == k - 1 and self._lat is not None,
                     f"out-of-order denoise call: index {k} after {self._k}")
        if self.match_student_noise and k == self.student_rungs - 1:
            # generate_ar has drawn 1 initial + (student_rungs-1) re-noise tensors:
            # the stream position at which a four-step chunk ends.
            self._rng_state = _rng_get(self.device)

        lat_in = self._lat
        kwargs = dict(kwargs)
        kwargs["noisy_image_or_video"] = lat_in
        out = self._orig(**kwargs)
        flow = out[0]
        _require(flow.shape == lat_in.shape, "flow prediction shape mismatch")
        with torch.autocast(device_type=self.device.type, enabled=False):
            new = self.sched.step(
                flow.flatten(0, 1), t.flatten(0, 1).to(torch.float32), lat_in.flatten(0, 1)
            ).unflatten(dim=0, sizes=flow.shape[:2]).to(torch.float32)
            # Telemetry only: the wrapper's own x0 must equal x_k - sigma_k * flow.
            if len(out) > 1 and torch.is_tensor(out[1]) and out[1].shape == lat_in.shape:
                mine = lat_in.double() - float(self.sigmas[k]) * flow.double()
                deviation = float((out[1].double() - mine).abs().max())
                self._chunk_dev = max(self._chunk_dev, deviation)
        self._lat = new
        self._k = k
        if k == self.steps - 1:
            self._pending_commit = True
        return (out[0], new) + tuple(out[2:])


def expected_student_noise_fingerprints(
    seed: int, *, device: torch.device, dtype: torch.dtype, chunks: int,
    shape=(1, 3, 16, 60, 104), rungs: int = STUDENT_RUNGS,
) -> list[str]:
    """Initial-noise fingerprints a four-rung generate_ar rollout produces.

    Replays generate_ar's draw pattern (1 initial ``randn`` + ``rungs-1``
    ``randn_like`` per chunk) from the same seeding the runner performs.
    Leaves the global generator re-seeded; callers reseed before generating.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    result = []
    for _ in range(chunks):
        noise = torch.randn(list(shape), dtype=torch.float32, device=device)
        result.append(tensor_fingerprint(noise.to(dtype).to(torch.float32)))
        flat = noise.flatten(0, 1)
        for _ in range(rungs - 1):
            torch.randn_like(flat)
    return result


@torch.no_grad()
def verify_step0_equals_teacher(pipeline, step0_path: Path) -> dict[str, Any]:
    """Compare a step-0 student checkpoint with the merged teacher in memory.

    Tensors are compared in the dtype the pipeline actually runs (the
    checkpoint value is cast exactly as ``load_state_dict`` would cast it), so
    PASS means "overlaying this checkpoint changes nothing the model computes".
    Tiers: EXACT (bitwise), ROUNDING (every element within one bf16 ulp),
    DIFFERENT.
    """
    raw = torch.load(str(step0_path), map_location="cpu", weights_only=False)
    _require(isinstance(raw, dict) and "generator" in raw,
             f"{step0_path}: not a trainer snapshot with a 'generator' key")
    device = pipeline.device
    report: dict[str, Any] = {
        "checkpoint": str(step0_path),
        "embedded_step": int(raw.get("step", -1)),
        "groups": {},
    }
    groups = {"generator": pipeline.ode_model.generator.model}
    if pipeline.ode_model.action_projection is not None and "action_projection" in raw:
        groups["action_projection"] = pipeline.ode_model.action_projection
    if (pipeline.ode_model.action_token_projection is not None
            and "action_token_projection" in raw):
        groups["action_token_projection"] = pipeline.ode_model.action_token_projection
    worst_tier = "EXACT"
    for name, module in groups.items():
        current = module.state_dict()
        saved = raw[name]
        missing = sorted(set(current) - set(saved))
        unexpected = sorted(set(saved) - set(current))
        exact = rounding = different = 0
        max_abs = 0.0
        max_rel = 0.0
        sum_abs = 0.0
        elements = 0
        worst_key = ""
        dtypes: dict[str, int] = {}
        for key in sorted(set(current) & set(saved)):
            a = current[key]
            b = saved[key]
            if tuple(a.shape) != tuple(b.shape):
                different += 1
                worst_key = worst_key or f"{key} (shape {tuple(a.shape)} vs {tuple(b.shape)})"
                continue
            dtypes[str(a.dtype)] = dtypes.get(str(a.dtype), 0) + 1
            if not a.is_floating_point():
                same = bool(torch.equal(a.cpu(), b.to(a.dtype)))
                exact += int(same)
                different += int(not same)
                continue
            af = a.to(device=device, dtype=torch.float32)
            bf = b.to(device=device).to(a.dtype).to(torch.float32)
            diff = (af - bf).abs()
            this_max = float(diff.max()) if diff.numel() else 0.0
            if this_max == 0.0:
                exact += 1
            else:
                scale = torch.maximum(af.abs(), bf.abs())
                within = bool((diff <= scale * (2.0 ** -7) + 1e-6).all())
                rounding += int(within)
                different += int(not within)
                rel = float((diff / (scale + 1e-12)).max())
                max_rel = max(max_rel, rel)
                if this_max > max_abs:
                    max_abs, worst_key = this_max, key
            sum_abs += float(diff.sum())
            elements += int(diff.numel())
        tier = "EXACT"
        if rounding:
            tier = "ROUNDING"
        if different or missing or unexpected:
            tier = "DIFFERENT"
        report["groups"][name] = {
            "tensors": len(set(current) & set(saved)),
            "exact": exact, "within_one_bf16_ulp": rounding, "different": different,
            "missing_in_checkpoint": missing[:8], "unexpected_in_checkpoint": unexpected[:8],
            "max_abs_diff": max_abs, "max_rel_diff": max_rel,
            "mean_abs_diff": (sum_abs / elements) if elements else 0.0,
            "worst_key": worst_key, "model_dtypes": dtypes, "tier": tier,
        }
        order = ("EXACT", "ROUNDING", "DIFFERENT")
        worst_tier = order[max(order.index(worst_tier), order.index(tier))]
    report["tier"] = worst_tier
    report["status"] = "pass" if worst_tier in ("EXACT", "ROUNDING") else "fail"
    del raw
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--bundle-index", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--wan-model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default="teacher_20step")
    parser.add_argument("--objective", default="teacher_euler")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--actions", default="all",
                        help="comma-separated subset of F,FR,R,BR,B,BL,L,FL,N (default all)")
    parser.add_argument("--contexts", default="",
                        help="optional comma-separated context IDs (applied before sharding)")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--no-match-student-noise", action="store_true")
    parser.add_argument("--deadline-epoch", type=float, default=0.0,
                        help="do not START a new video after this unix time")
    parser.add_argument("--estimated-video-seconds", type=float, default=0.0,
                        help="with --deadline-epoch: also require this much time left")
    parser.add_argument("--verify-step0", type=Path,
                        help="compare this step-0 student checkpoint with the merged teacher")
    parser.add_argument("--check-only", action="store_true",
                        help="run --verify-step0 and exit without generating")
    parser.add_argument("--verify-noise", action="store_true",
                        help="check the first video's per-chunk initial noise against the "
                             "four-rung draw pattern")
    parser.add_argument("--report", type=Path, help="write a JSON run report here")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _move_orphans(output: Path, sidecar: Path) -> None:
    """A video without its sidecar is an interrupted write; park it, never trust it."""
    if output.exists() and not sidecar.exists():
        orphan_dir = output.parent / "_orphans"
        orphan_dir.mkdir(parents=True, exist_ok=True)
        target = orphan_dir / f"{output.name}.{int(time.time())}"
        output.replace(target)
        print(f"[teacher-panel32] parked orphan video {output.name} -> {target}", flush=True)
    if sidecar.exists() and not output.exists():
        orphan_dir = output.parent / "_orphans"
        orphan_dir.mkdir(parents=True, exist_ok=True)
        sidecar.replace(orphan_dir / f"{sidecar.name}.{int(time.time())}")


def _record_noise_check(report: dict, expected: list, chunks: list, name: str) -> bool:
    """Compare the first chunks' initial-noise fingerprints with the four-rung pattern."""
    observed = [chunk["initial_noise_fingerprint"] for chunk in chunks[:len(expected)]]
    ok = observed == expected
    report["noise_check"] = {
        "status": "pass" if ok else "fail",
        "expected_first3": expected, "observed_first3": observed, "video": name,
    }
    print("[teacher-panel32] NOISE_CHECK " + json.dumps(report["noise_check"], sort_keys=True),
          flush=True)
    return ok


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _require(tuple(base.PANEL_ACTIONS) == base.ACTION_ORDER, "panel action order changed")
    _require(base.MODEL_ID_RE.fullmatch(args.model_id) is not None,
             f"unsafe model ID {args.model_id!r}")
    _require(base.MODEL_ID_RE.fullmatch(args.objective) is not None,
             f"unsafe objective {args.objective!r}")
    _require(args.base_seed >= 0, "base seed must be non-negative")
    _require(args.shard_count > 0 and 0 <= args.shard_index < args.shard_count,
             "invalid shard index/count")
    actions = list(base.ACTION_ORDER) if args.actions == "all" else [
        value for value in args.actions.split(",") if value]
    _require(bool(actions) and set(actions) <= set(base.ACTION_ORDER)
             and len(set(actions)) == len(actions), f"bad --actions {args.actions!r}")
    base.check_inference_environment()

    panel = load_panel_manifest(args.panel_manifest, verify_sources=False)
    _, source_rows = base.load_source_rows(args.source_provenance, panel)
    bundle_payload, bundle_rows, prompt_embeds, prompt_path = base.load_bundle_index(
        args.bundle_index, panel)
    source_provenance_hash = sha256_file(args.source_provenance)
    _require(bundle_payload.get("source_provenance_sha256") == source_provenance_hash,
             "bundle/source-provenance SHA mismatch")
    for path, label in ((args.teacher_checkpoint, "teacher checkpoint"),
                        (args.config, "config")):
        _require(path.is_file(), f"missing {label}: {path}")
    _require((args.wan_model_root / "Wan2.1-T2V-1.3B").is_dir(),
             f"Wan model directory missing under {args.wan_model_root}")

    contexts = list(panel.contexts)
    if args.contexts:
        wanted = [value for value in args.contexts.split(",") if value]
        known = {context.context_id for context in contexts}
        _require(set(wanted) <= known, f"unknown contexts: {sorted(set(wanted) - known)}")
        contexts = [context for context in contexts if context.context_id in set(wanted)]
    selected = contexts[args.shard_index::args.shard_count]
    work = [(context, action) for context in selected for action in actions]
    if args.dry_run:
        print(json.dumps({
            "status": "dry-run-pass", "model_id": args.model_id, "steps": args.steps,
            "contexts": [context.context_id for context in selected],
            "actions": actions, "videos": len(work),
            "generated_chunks": base.GENERATED_CHUNKS,
            "code_root": str(CODE_ROOT),
            "base_runner_sha256": sha256_file(Path(base.__file__)),
        }, indent=2, sort_keys=True))
        return 0
    _require(bool(selected) or args.check_only, "empty context shard")

    teacher_hash = sha256_file(args.teacher_checkpoint)
    config_hash = sha256_file(args.config)
    bundle_index_hash = sha256_file(args.bundle_index)
    runner_hash = sha256_file(Path(base.__file__))
    wrapper_hash = sha256_file(HERE)
    args.output.mkdir(parents=True, exist_ok=True)
    stats_dir = args.output / "chunk_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ["ODE_EVAL_BUILD"] = "1"
    os.environ.pop("AF_SNAPSHOT_STEPS", None)
    os.environ.pop("AF_EVAL_STEPS", None)

    import utils.eval_causal_AR as eval_ar
    from utils.infinity_rope import infinity_rope_active, is_active
    from utils.scheduler import FlowMatchScheduler

    eval_ar_hash = sha256_file(Path(eval_ar.__file__))
    build_start = time.time()
    pipeline = eval_ar.ODEChainPipeline("cuda")
    pipeline.build(
        config_path=str(args.config),
        teacher_checkpoint=str(args.teacher_checkpoint),
        wan_model_root=str(args.wan_model_root),
        build_evaluators=False,
    )
    # No student overlay: the base ODERegression built IS the merged teacher.
    pipeline.ode_model.to(pipeline.device).eval()
    _require(int(getattr(pipeline.ode_model, "num_frame_per_block", -1))
             == base.LATENTS_PER_CHUNK, "model chunk size is not three latent frames")
    _require(int(getattr(pipeline.ode_model, "raw_action_dim", -1)) == 2,
             "model action dimension is not two")
    _require(getattr(pipeline.ode_model, "vrfm", None) is None,
             "VRFM conditioning is active; not a plain teacher")
    device = torch.device(pipeline.device)
    print(f"[teacher-panel32] teacher-merged pipeline ready in "
          f"{time.time() - build_start:.1f}s dtype={pipeline.dtype}", flush=True)

    report: dict[str, Any] = {
        "model_id": args.model_id, "steps": args.steps, "sampler": SAMPLER_ID,
        "weights": WEIGHTS_ID, "teacher_checkpoint_sha256": teacher_hash,
        "shard": [args.shard_index, args.shard_count], "videos": [],
    }
    exit_code = 0
    if args.verify_step0:
        check = verify_step0_equals_teacher(pipeline, args.verify_step0)
        report["step0_check"] = check
        print("[teacher-panel32] STEP0_CHECK " + json.dumps(check, sort_keys=True), flush=True)
        if check["status"] != "pass":
            exit_code = 4
    if args.check_only:
        if args.report:
            base.atomic_json(args.report, report)
        return exit_code

    sampler = TeacherEulerSampler(
        pipeline.wrapper, FlowMatchScheduler, steps=args.steps, device=device,
        commit_dtype=pipeline.dtype, context_noise_timestep=0.0,
        match_student_noise=not args.no_match_student_noise,
    )
    schedule_check = sampler.check_against_wrapper_schedule()
    report["schedule_check"] = schedule_check
    timesteps = [float(value) for value in sampler.timesteps.tolist()]
    report["denoising_timesteps"] = timesteps
    print(f"[teacher-panel32] schedule ({args.steps} steps): "
          f"{[round(value, 3) for value in timesteps]} check={schedule_check}", flush=True)
    rungs = sampler.timesteps.to(device=device, dtype=torch.float32)
    pipeline.denoising_step_list = rungs
    pipeline.ode_model.denoising_step_list = rungs.clone()
    base_dit = pipeline.wrapper.model
    if hasattr(base_dit, "get_base_model"):
        base_dit = base_dit.get_base_model()

    complete = skipped_deadline = 0
    noise_checked = False
    bundle_cache: dict[str, Any] = {}
    try:
        for context, action in work:
            source_row = source_rows[context.context_id]
            index_row = bundle_rows[context.context_id]
            if context.context_id not in bundle_cache:
                bundle_cache.clear()
                bundle_cache[context.context_id] = base.load_context_bundle(
                    context, index_row, source_row, panel)
            bundle, stream = bundle_cache[context.context_id]
            output = base.stable_path(args.output, args.model_id, context.context_id, action)
            sidecar = Path(str(output) + ".json")
            seed_value = base.sampling_seed(context.context_id, args.base_seed)
            identity = {
                "schema_version": SCHEMA_VERSION,
                "model_id": args.model_id,
                "objective": args.objective,
                "context_id": context.context_id,
                "dataset": context.dataset,
                "action": action,
                "panel_manifest_sha256": panel.sha256,
                "source_provenance_sha256": source_provenance_hash,
                "bundle_index_sha256": bundle_index_hash,
                "bundle_sha256": index_row["bundle_sha256"],
                "prompt_embedding_sha256": bundle_payload["neutral_prompt_embedding_sha256"],
                "checkpoint_sha256": teacher_hash,
                "teacher_checkpoint_sha256": teacher_hash,
                "weights": WEIGHTS_ID,
                "config_sha256": config_hash,
                "sampling_seed": seed_value,
                "sampler": SAMPLER_ID,
                "num_inference_steps": args.steps,
                "denoising_rungs": timesteps,
                "match_student_noise": bool(sampler.match_student_noise),
                "runner_sha256": runner_hash,
                "teacher_wrapper_sha256": wrapper_hash,
                "eval_causal_ar_sha256": eval_ar_hash,
                "prompt_sha256": base.prompt_sha256(),
                "action_vector": {
                    "throttle": base.ACTION_VECTORS[action][0],
                    "steer": base.ACTION_VECTORS[action][1],
                },
                "cache_fill": "three-real-chunk-clean-fill",
                "cache_chunks": base.CACHE_CHUNKS,
                "generated_chunks": base.GENERATED_CHUNKS,
                "output_fps": base.OUTPUT_FPS,
            }
            fingerprint = base.contract_fingerprint(identity)
            _move_orphans(output, sidecar)
            if base.existing_output_is_current(output, sidecar, fingerprint):
                print(f"[teacher-panel32] retain {output.name}", flush=True)
                complete += 1
                prior = json.loads(sidecar.read_text(encoding="utf-8"))
                entry = {"video": output.name, "status": "retained"}
                for key in ("sampling_seconds", "generation_seconds", "seconds_per_chunk_median",
                            "first_chunk_latent_std", "last_chunk_latent_std",
                            "x0_consistency_max_abs"):
                    entry[key] = prior.get(key)
                prior_stats = stats_dir / f"{output.stem}.json"
                if prior_stats.is_file():
                    prior_chunks = json.loads(prior_stats.read_text(encoding="utf-8"))["chunks"]
                    entry["min_chunk_latent_std"] = float(min(c["std"] for c in prior_chunks))
                    entry["max_chunk_absmax"] = float(max(c["absmax"] for c in prior_chunks))
                    if args.verify_noise and not noise_checked and sampler.match_student_noise:
                        expected_prior = expected_student_noise_fingerprints(
                            seed_value, device=device, dtype=pipeline.dtype, chunks=3)
                        if not _record_noise_check(report, expected_prior, prior_chunks,
                                                   output.name):
                            exit_code = exit_code or 5
                        noise_checked = True
                report["videos"].append(entry)
                continue
            if args.deadline_epoch and (
                    time.time() + max(0.0, args.estimated_video_seconds) > args.deadline_epoch):
                skipped_deadline += 1
                continue

            canonical_frames = base.decode_canonical(stream)
            canonical_hash = hashlib.sha256(
                np.ascontiguousarray(canonical_frames).tobytes()).hexdigest()
            _require(canonical_hash == source_row["canonical"]["decoded_rgb24_sha256"],
                     f"{context.context_id}: canonical decoded RGB SHA mismatch")
            seed_latents = bundle["seed"].float().unsqueeze(0).to("cuda")
            action_tensor = base.build_action_tensor(
                bundle["seed_actions"], action, device="cuda")

            expected_noise: list[str] = []
            if args.verify_noise and not noise_checked and sampler.match_student_noise:
                expected_noise = expected_student_noise_fingerprints(
                    seed_value, device=device, dtype=pipeline.dtype, chunks=3)

            torch.manual_seed(seed_value)
            torch.cuda.manual_seed_all(seed_value)
            start = time.time()
            sampler.reset()
            with infinity_rope_active(True, base_dit):
                _require(is_active(), "Infinity-RoPE did not install")
                with sampler:
                    full_latents = pipeline.generate_ar(
                        prompt_embeds=prompt_embeds,
                        noisy_fa_full=action_tensor,
                        initial_latents=seed_latents,
                        num_gen_chunks=base.GENERATED_CHUNKS,
                        cache_chunks=base.CACHE_CHUNKS,
                        chunks_per_step=1,
                        context_noise_timestep=0.0,
                        ar_cache=False,
                        cache_refresh="append",
                        carn_seam_affine_lambda=0.0,
                    )
            sampling_seconds = time.time() - start
            chunks = list(sampler.chunks)
            _require(len(chunks) == base.GENERATED_CHUNKS,
                     f"sampler committed {len(chunks)} chunks, expected {base.GENERATED_CHUNKS}")
            _require(sampler.prefill_calls == base.SEED_LATENT_FRAMES // base.LATENTS_PER_CHUNK,
                     f"unexpected number of clean-fill forwards: {sampler.prefill_calls}")
            _require(tuple(full_latents.shape) == (1, 129, 16, 60, 104),
                     f"{context.context_id}: generated latent shape {full_latents.shape}")
            _require(bool(torch.isfinite(full_latents).all()),
                     f"{context.context_id}: non-finite teacher latents")
            _require(bool(torch.equal(
                full_latents[:, :9].cpu(),
                seed_latents.to(dtype=pipeline.dtype).float().cpu())),
                f"{context.context_id}: generate_ar changed the canonical latent seed")
            worst_dev = max(chunk["x0_consistency_max_abs"] for chunk in chunks)
            _require(worst_dev < 0.25,
                     f"{context.context_id}: Euler state and wrapper x0 disagree by {worst_dev}")
            if expected_noise:
                if not _record_noise_check(report, expected_noise, chunks, output.name):
                    exit_code = exit_code or 5
                noise_checked = True

            pixel_hashes = base.encode_video(
                output, canonical_frames, base.iter_decoded_chunks(pipeline.vae, full_latents))
            probe = base.probe_video(output)
            _require((probe["frames"], probe["width"], probe["height"], probe["fps"])
                     == (base.TOTAL_PIXEL_FRAMES, 832, 480, base.OUTPUT_FPS),
                     f"{context.context_id}: output contract failed: {probe}")
            chunk_seconds = [chunk["seconds"] for chunk in chunks]
            stats_path = stats_dir / f"{output.stem}.json"
            base.atomic_json(stats_path, {
                "video": output.name, "model_id": args.model_id,
                "context_id": context.context_id, "action": action,
                "sampling_seed": seed_value, "steps": args.steps,
                "seed_latent_stats": {
                    "mean": float(full_latents[:, :9].mean()),
                    "std": float(full_latents[:, :9].std()),
                },
                "chunks": chunks,
            })
            source = source_row.get("source", {})
            boundary = source_row["boundary"]
            sidecar_payload = {
                **identity,
                "contract_fingerprint": fingerprint,
                "model": f"ARRWM teacher (merged LoRA, no student overlay), {args.steps}-step Euler",
                "checkpoint": str(args.teacher_checkpoint.resolve()),
                "student_checkpoint": None,
                "student_checkpoint_embedded_step": None,
                "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
                "config": str(args.config.resolve()),
                "panel_id": panel.panel_id,
                "panel_manifest": str(panel.path),
                "source_provenance": str(args.source_provenance.resolve()),
                "source_id": context.source_id,
                "source_video_sha256": source.get("sha256"),
                "source_stream": str(stream),
                "source_stream_sha256": source_row["canonical"]["stream_sha256"],
                "source_decoded_rgb24_sha256": canonical_hash,
                "source_boundary_original_rgb24_sha256": boundary.get("original_rgb24_sha256"),
                "source_boundary_normalized_rgb24_sha256": boundary.get(
                    "normalized_rgb24_sha256"),
                "bundle": str(Path(index_row["bundle"]).resolve()),
                "neutral_prompt_bundle": str(prompt_path),
                "prompt": base.PROMPT,
                "seed_match_group": context.context_id,
                "sampling_seed_algorithm":
                    "sha256(arrwm-panel32-ode-v1,NUL,base,NUL,full-context-id)",
                "sampling_seed_action_invariant": True,
                "sampling_seed_model_invariant": True,
                "physical_noop": action == "N",
                "physical_noop_vector": {
                    "throttle": base.PHYSICAL_NULL_THROTTLE,
                    "steer": base.PHYSICAL_NULL_STEER,
                },
                "seed_source_frames_inclusive": [0, 32],
                "seed_pixel_frames": base.SEED_PIXEL_FRAMES,
                "seed_latent_frames": base.SEED_LATENT_FRAMES,
                "seed_action_spans_half_open": [list(x) for x in base.SEED_SPANS],
                "seed_actions": [[float(v) for v in row]
                                 for row in bundle["seed_actions"].float().tolist()],
                "seed_actions_lineage": bundle.get("seed_actions_lineage"),
                "trained_attention_span_latent_frames": 21,
                "infinity_rope": True,
                "generated_latent_frames": base.GENERATED_LATENT_FRAMES,
                "generated_pixel_frames": base.GENERATED_PIXEL_FRAMES,
                "generation_boundary_canonical_frame": 32,
                "first_generated_output_frame": 33,
                "total_pixel_frames": base.TOTAL_PIXEL_FRAMES,
                "fps": base.OUTPUT_FPS,
                "output_context_pixels": "exact canonical RGB frames 0-32 before H.264 encoding",
                **pixel_hashes,
                "sampling_seconds": sampling_seconds,
                "seconds_per_chunk_median": float(np.median(chunk_seconds)),
                "seconds_per_chunk_max": float(np.max(chunk_seconds)),
                "first_chunk_latent_std": chunks[0]["std"],
                "last_chunk_latent_std": chunks[-1]["std"],
                "first_chunk_latent_mean": chunks[0]["mean"],
                "last_chunk_latent_mean": chunks[-1]["mean"],
                "x0_consistency_max_abs": worst_dev,
                "chunk_stats": str(stats_path),
                "generation_seconds": time.time() - start,
                "output_sha256": sha256_file(output),
            }
            base.atomic_json(sidecar, sidecar_payload)
            for chunk in chunks:
                print(f"[teacher-panel32][chunk] {context.context_id} {action} "
                      f"chunk={chunk['chunk']:02d} mean={chunk['mean']:+.5f} "
                      f"std={chunk['std']:.5f} absmax={chunk['absmax']:.3f} "
                      f"sec={chunk['seconds']:.2f}", flush=True)
            print(f"[teacher-panel32] saved {output.name} seed={seed_value} "
                  f"sampling={sampling_seconds:.1f}s total={sidecar_payload['generation_seconds']:.1f}s "
                  f"sec/chunk median={sidecar_payload['seconds_per_chunk_median']:.2f}",
                  flush=True)
            report["videos"].append({
                "video": output.name, "status": "generated",
                "sampling_seconds": sampling_seconds,
                "generation_seconds": sidecar_payload["generation_seconds"],
                "seconds_per_chunk_median": sidecar_payload["seconds_per_chunk_median"],
                "first_chunk_latent_std": chunks[0]["std"],
                "last_chunk_latent_std": chunks[-1]["std"],
                "min_chunk_latent_std": float(min(chunk["std"] for chunk in chunks)),
                "max_chunk_absmax": float(max(chunk["absmax"] for chunk in chunks)),
                "x0_consistency_max_abs": worst_dev,
            })
            complete += 1
            del full_latents, seed_latents, action_tensor
            torch.cuda.empty_cache()
    finally:
        sampler.uninstall()
        del pipeline
        torch.cuda.empty_cache()

    report.update({"complete": complete, "required": len(work),
                   "skipped_for_deadline": skipped_deadline})
    if args.report:
        base.atomic_json(args.report, report)
    if complete != len(work):
        print(f"TEACHER_PANEL32_INCOMPLETE model={args.model_id} "
              f"shard={args.shard_index}/{args.shard_count} complete={complete}/{len(work)} "
              f"deadline_skips={skipped_deadline}", flush=True)
        return exit_code or 3
    print(f"TEACHER_PANEL32_COMPLETE model={args.model_id} steps={args.steps} "
          f"shard={args.shard_index}/{args.shard_count} videos={complete}", flush=True)
    return exit_code


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
