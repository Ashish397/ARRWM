"""Generate one action over the locked mixed panel with the ARRWM checkpoint.

Each process loads the model once and owns a deterministic disjoint context
shard.  The model receives exactly nine Wan latents encoded from canonical
source frames 0--32 and three causal seed actions estimated only from those
same frames.  Every action branch resets the engine, so branches share the
same stochastic path.  No-op uses the fitted action-space coordinate of zero
optical flow, not numeric ``(0, 0)``.
"""
from __future__ import annotations
# ---------------------------------------------------------------------------
# ANCHOR VARIANT (2026-12-07). Byte-for-byte copy of interactive/external_models/ours_panel32.py
# (sha256 783d3ce26ce51890448213e0090ab1234b80b41eeb86fdcf0dbaa6a0e23699ae) plus ONLY:
#   --seam-affine LAMBDA      inference-time statistics anchor (engine extra carn_seam_affine_lambda; 0 = published)
#   --seam-match-mean 0|1     1: pull per-channel mean AND std toward the real seed (engine default);
#                             0: std only (contrast), the chunk keeps its own mean
# Both values are recorded in every sidecar, and the retain check requires them to match.
# With --seam-affine 0 the generation is identical to the published runner.
# ---------------------------------------------------------------------------

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(os.environ["ENGINE_ROOT"]).resolve()  # anchor copy lives outside the tree: take the pinned engine tree from the environment
sys.path.insert(0, str(ROOT))

from grids.eval.panel32_manifest import load_panel_manifest, sha256_file  # noqa: E402
from interactive.engine import EngineConfig, WorldModelEngine, Action  # noqa: E402
from interactive.engine_api import (  # noqa: E402
    PHYSICAL_NULL_STEER,
    PHYSICAL_NULL_THROTTLE,
)
from utils.play_world_model import FrameSink  # noqa: E402


PROMPT = "A first-person view of an outdoor environment."
M = 0.5
D = M / 2 ** 0.5
ACTIONS = {
    "F": (M, 0.0), "FR": (D, D), "R": (0.0, M),
    "BR": (-D, D), "B": (-M, 0.0), "BL": (-D, -D),
    "L": (0.0, -M), "FL": (D, -D),
    "N": (PHYSICAL_NULL_THROTTLE, PHYSICAL_NULL_STEER),
}


class ContractError(RuntimeError):
    pass


def prompt_sha256() -> str:
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def context_seed(context_id: str, base_seed: int = 0) -> int:
    """Action-invariant stochastic seed for one canonical context."""
    digest = hashlib.sha256(context_id.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "big")) % (2**31 - 1)


def load_bundle_index(path: Path, panel) -> tuple[dict[str, dict], torch.Tensor]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read bundle index {path}: {exc}") from exc
    if payload.get("status") != "pass" or payload.get("contexts") != 32:
        raise ContractError("seed bundle index is not a complete pass")
    if payload.get("panel_manifest_sha256") != panel.sha256:
        raise ContractError("seed bundle panel-manifest SHA mismatch")
    if payload.get("neutral_prompt") != PROMPT:
        raise ContractError("seed bundle neutral prompt mismatch")
    prompt_path = Path(str(payload.get("neutral_prompt_embedding", "")))
    if (
        not prompt_path.is_file()
        or sha256_file(prompt_path) != payload.get("neutral_prompt_embedding_sha256")
    ):
        raise ContractError("neutral prompt embedding is missing or changed")
    prompt_record = torch.load(prompt_path, map_location="cpu", weights_only=False)
    if prompt_record.get("prompt") != PROMPT:
        raise ContractError("neutral prompt embedding text mismatch")
    prompt_embedding = prompt_record.get("prompt_embeds")
    if not isinstance(prompt_embedding, torch.Tensor) or tuple(prompt_embedding.shape) != (1, 512, 4096):
        raise ContractError("neutral prompt embedding shape mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != 32:
        raise ContractError("seed bundle index needs exactly 32 rows")
    by_id = {row.get("context_id"): row for row in rows if isinstance(row, dict)}
    if set(by_id) != {context.context_id for context in panel.contexts}:
        raise ContractError("seed bundle context IDs differ from panel manifest")
    return by_id, prompt_embedding.float()


def load_source_rows(path: Path, panel) -> dict[str, dict]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read source provenance {path}: {exc}") from exc
    if payload.get("status") != "pass" or payload.get("complete_panel") is not True:
        raise ContractError("source provenance is not a complete pass")
    if payload.get("manifest_sha256") != panel.sha256:
        raise ContractError("source provenance panel-manifest SHA mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != 32:
        raise ContractError("source provenance needs exactly 32 rows")
    by_id = {row.get("context_id"): row for row in rows if isinstance(row, dict)}
    if set(by_id) != {context.context_id for context in panel.contexts}:
        raise ContractError("source provenance context IDs differ from panel manifest")
    return by_id


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--panel-manifest", type=Path, required=True)
    result.add_argument("--source-provenance", type=Path, required=True)
    result.add_argument("--bundle-index", type=Path, required=True)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--tag", default="ours",
                        help="Filename/model-arm tag; must not contain '_'.")
    result.add_argument("--model-label", default="ARRWM four-step DMD")
    result.add_argument("--action", choices=tuple(ACTIONS), required=True)
    result.add_argument("--shard-index", type=int, default=0)
    result.add_argument("--shard-count", type=int, default=1)
    result.add_argument("--config", type=Path,
                        default=ROOT / "configs/action_forcing_phase3_dmd.yaml")
    result.add_argument("--wan-model-root", type=Path,
                        default=Path("/home/ashish/Wan2.1"))
    result.add_argument("--denoising-steps", type=int, default=4)
    result.add_argument("--horizons", type=int, default=8)
    result.add_argument("--horizon-chunks", type=int, default=5)
    result.add_argument("--carn-commit", default="auto")
    result.add_argument("--seam-affine", type=float, default=0.0)
    result.add_argument("--seam-match-mean", type=int, choices=(0, 1), default=1)
    return result


def main() -> None:
    args = parser().parse_args()
    if not args.tag or "_" in args.tag or any(c in args.tag for c in "/\\"):
        raise ContractError("--tag must be a non-empty filename token without underscores")
    if not 0 <= args.shard_index < args.shard_count:
        raise ContractError("invalid shard index/count")
    panel = load_panel_manifest(args.panel_manifest, verify_sources=False)
    bundle_rows, prompt_embedding = load_bundle_index(args.bundle_index, panel)
    source_rows = load_source_rows(args.source_provenance, panel)
    selected = list(panel.contexts)[args.shard_index::args.shard_count]
    if not selected:
        raise ContractError("empty context shard")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.checkpoint.is_file():
        raise ContractError(f"checkpoint missing: {args.checkpoint}")
    checkpoint_hash = sha256_file(args.checkpoint)

    first_bundle = torch.load(
        bundle_rows[selected[0].context_id]["bundle"],
        map_location="cpu", weights_only=False,
    )
    config = EngineConfig(
        ckpt_path=str(args.checkpoint),
        config_path=str(args.config),
        wan_model_path=str(args.wan_model_root),
        seed_zarr="",
        use_ema=False,
        precision="bf16",
        denoising_steps=args.denoising_steps,
        kv_cache_chunks=7,
        horizon_chunks=args.horizon_chunks,
        block_chunks=1,
        seed_prefill_chunks=3,
        device="cuda:0",
        decoder="wan",
        compile_mode="off",
        seed=0,
        extra={
            "carn_commit": args.carn_commit,
            "decode_same_stream": False,
            "ladder_mode": "interp",
            "frame_locked_noise": False,
            "carn_seam_affine_lambda": float(args.seam_affine),
            "prompt": PROMPT,
        },
    )
    # Supplying a seed before construction keeps any eager setup out of the
    # random/OOD fallback while the first real bundle is installed below.
    config.seed_zarr = f"bundle:{selected[0].context_id}"
    if float(args.seam_affine) > 0.0 and not args.seam_match_mean:
        import utils.eval_causal_AR as _eca
        _orig_affine = _eca._apply_carn_seam_affine

        def _std_only_affine(chunk, target_mean, target_std, strength):
            # keep the chunk's own per-channel mean: blended_mean = mean
            own_mean = chunk.float().mean(dim=(0, 1, 3, 4))
            return _orig_affine(chunk, own_mean, target_std, strength)

        _eca._apply_carn_seam_affine = _std_only_affine
        print("[ours-panel32-anchor] seam affine: STD ONLY (mean kept)", flush=True)
    print(f"[ours-panel32-anchor] seam_affine={float(args.seam_affine)} match_mean={int(args.seam_match_mean)}",
          flush=True)
    start = time.time()
    engine = WorldModelEngine(config)
    print(
        f"[ours-panel32] model ready in {time.time()-start:.1f}s "
        f"shard={args.shard_index}/{args.shard_count}", flush=True,
    )
    # It is safe to reuse this one embedding: the prompt is locked verbatim
    # across every context and every text-conditioned model.
    engine._seed_latents = first_bundle["seed"].float().unsqueeze(0)
    engine._prompt_embeds = prompt_embedding

    throttle, steer = ACTIONS[args.action]
    complete = 0
    for context in selected:
        output = args.output / f"{args.tag}_{context.context_id}_{args.action}.mp4"
        sidecar = Path(str(output) + ".json")
        if output.is_file() and sidecar.is_file():
            prior = json.loads(sidecar.read_text())
            if (
                prior.get("panel_manifest_sha256") == panel.sha256
                and prior.get("checkpoint_sha256") == checkpoint_hash
                and prior.get("action") == args.action
                and prior.get("prompt_sha256") == prompt_sha256()
                and prior.get("seam_affine_lambda", 0.0) == float(args.seam_affine)
                and prior.get("seam_affine_match_mean", 1) == int(args.seam_match_mean)
            ):
                print(f"[ours-panel32] retain {output.name}", flush=True)
                complete += 1
                continue
            raise ContractError(f"stale conflicting output exists: {output}")

        index_row = bundle_rows[context.context_id]
        bundle_path = Path(index_row["bundle"])
        if sha256_file(bundle_path) != index_row["bundle_sha256"]:
            raise ContractError(f"seed bundle changed: {bundle_path}")
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        if tuple(bundle["seed"].shape) != (9, 16, 60, 104):
            raise ContractError(f"bad latent seed shape for {context.context_id}")
        if tuple(bundle["seed_actions"].shape) != (3, 2):
            raise ContractError(f"bad action seed shape for {context.context_id}")
        engine.cfg.seed_zarr = f"bundle:{context.context_id}"
        engine.cfg.extra["seed_actions"] = str(bundle_path)
        engine.cfg.extra["prompt"] = PROMPT
        engine.cfg.seed = context_seed(context.context_id)
        engine._seed_latents = bundle["seed"].float().unsqueeze(0)
        seed_frames = engine.reset()
        if int(seed_frames.shape[0]) != 33:
            raise ContractError(
                f"{context.context_id}: decoded seed has {seed_frames.shape[0]} frames"
            )

        sink = FrameSink(str(output), 16.0)
        sink.add(seed_frames)
        generated = 0
        generated_start = time.time()
        for _ in range(args.horizons):
            for chunk in engine.generate_horizon(
                Action(throttle=throttle, steer=steer)
            ):
                sink.add(chunk)
                generated += int(chunk.shape[0])
        if generated != 480:
            raise ContractError(
                f"{context.context_id}: generated {generated} frames, expected 480"
            )
        sink.write()
        source = source_rows[context.context_id]
        metadata = {
            "schema_version": 1,
            "model": args.model_label,
            "model_tag": args.tag,
            "context_id": context.context_id,
            "dataset": context.dataset,
            "action": args.action,
            "throttle": throttle,
            "steer": steer,
            "physical_noop": args.action == "N",
            "panel_id": panel.panel_id,
            "panel_manifest": str(panel.path),
            "panel_manifest_sha256": panel.sha256,
            "source_provenance": str(args.source_provenance.resolve()),
            "source_stream_sha256": source["canonical"]["stream_sha256"],
            "source_boundary_normalized_rgb24_sha256": source["boundary"][
                "normalized_rgb24_sha256"
            ],
            "bundle": str(bundle_path.resolve()),
            "bundle_sha256": index_row["bundle_sha256"],
            "seed_pixel_frames": 33,
            "seed_latent_frames": 9,
            "seed_action_spans_half_open": [[0, 9], [9, 21], [21, 33]],
            "generation_boundary_canonical_frame": 32,
            "first_generated_output_frame": 33,
            "generated_frames": generated,
            "total_frames": 33 + generated,
            "fps": 16,
            "prompt": PROMPT,
            "prompt_sha256": prompt_sha256(),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "sampling_seed": context_seed(context.context_id),
            "sampling_seed_rule": (
                "first32bits(sha256(context_id)), modulo 2^31-1"
            ),
            "denoising_steps": args.denoising_steps,
            "carn_commit": engine.reverse_noiser is not None,
            "generation_seconds": time.time() - generated_start,
            "seam_affine_lambda": float(args.seam_affine),
            "seam_affine_match_mean": int(args.seam_match_mean),
            "runner_variant": "ours_panel32_anchor",
            "runner_base_sha256": "783d3ce26ce51890448213e0090ab1234b80b41eeb86fdcf0dbaa6a0e23699ae",
        }
        atomic_json(sidecar, metadata)
        print(
            f"[ours-panel32] saved {output.name} seed=33 generated=480",
            flush=True,
        )
        complete += 1
    engine.close()
    if complete != len(selected):
        raise ContractError(f"completed {complete}/{len(selected)} selected contexts")
    print(
        f"OURS_PANEL32_COMPLETE action={args.action} "
        f"shard={args.shard_index}/{args.shard_count} contexts={complete}",
        flush=True,
    )


if __name__ == "__main__":
    main()
