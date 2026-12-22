#!/usr/bin/env python3
"""Build the portable resolver for the u6ye step-500 ODE evaluation.

The two candidates live in their own generation roots while the six frozen
family seats live in the transferred Panel32 fleet.  This utility assembles a
single resolver without copying or renaming media.  It deliberately retains
the established paper model IDs (``ours_kl4rung`` and ``ours_mse4rung``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

try:
    from .panel32_eval_config import build as build_base
except ImportError:
    from panel32_eval_config import build as build_base  # type: ignore


REFERENCE_MODELS = (
    "ours_no_gan",
    "lingbot",
    "dreamx",
    "matrixgame2",
    "minwm",
    "yume5b",
)
CANDIDATE_MODELS = ("ours_kl4rung", "ours_mse4rung")
ALL_MODELS = REFERENCE_MODELS + CANDIDATE_MODELS
EXPECTED_OBJECTIVES = {
    "ours_kl4rung": "local_kl",
    "ours_mse4rung": "pointwise_mse",
}
EXPECTED_DENOISING_RUNGS = [1000.0, 625.0, 357.142857, 208.333333]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build(
    manifest: Path,
    provenance: Path,
    fleet_root: Path,
    kl_root: Path,
    mse_root: Path,
) -> dict[str, Any]:
    payload = build_base(manifest, provenance, fleet_root)
    models = payload["models"]
    models["ours_kl4rung"] = {
        "family": "ours",
        "context_frames": 33,
        "source_frames_inclusive": [0, 32],
        "path_template": str(
            kl_root.resolve()
            / "ours_kl4rung_{context_id}_{action}.mp4"
        ),
    }
    models["ours_mse4rung"] = {
        "family": "ours",
        "context_frames": 33,
        "source_frames_inclusive": [0, 32],
        "path_template": str(
            mse_root.resolve()
            / "ours_mse4rung_{context_id}_{action}.mp4"
        ),
    }
    payload["models"] = {model: models[model] for model in ALL_MODELS}
    payload["evaluation_models"] = list(ALL_MODELS)
    payload["candidate_models"] = list(CANDIDATE_MODELS)
    payload["reference_models"] = list(REFERENCE_MODELS)
    payload["ode_models"] = list(CANDIDATE_MODELS)
    payload.pop("main_models", None)
    payload.pop("ablation_models", None)
    return payload


def verify_media(
    payload: dict[str, Any],
    *,
    checkpoints: dict[str, Path],
    runner: Path,
) -> dict[str, int]:
    contexts = payload["context_ids"]
    actions = ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N")
    checkpoint_hashes = {
        model: _sha256(path.resolve()) for model, path in checkpoints.items()
    }
    runner_hash = _sha256(runner.resolve())
    counts: dict[str, int] = {}
    missing: list[str] = []
    candidate_seeds: dict[tuple[str, str], set[int]] = {}
    for model, record in payload["models"].items():
        count = 0
        for context in contexts:
            for action in actions:
                disk_action = record.get("noop_disk_action", "N") if action == "N" else action
                path = Path(record["path_template"].format(
                    context_id=context, action=disk_action
                ))
                sidecar = Path(str(path) + ".json")
                if not path.is_file() or not sidecar.is_file():
                    missing.append(str(path))
                    continue
                if model in CANDIDATE_MODELS:
                    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                    expected = {
                        "model_id": model,
                        "objective": EXPECTED_OBJECTIVES[model],
                        "context_id": context,
                        "action": action,
                        "panel_manifest_sha256": payload["panel_manifest_sha256"],
                        "checkpoint_sha256": checkpoint_hashes[model],
                        "student_checkpoint_embedded_step": 500,
                        "runner_sha256": runner_hash,
                        "denoising_rungs": EXPECTED_DENOISING_RUNGS,
                        "cache_fill": "three-real-chunk-clean-fill",
                        "cache_chunks": 6,
                        "generated_chunks": 40,
                        "generated_pixel_frames": 480,
                        "total_pixel_frames": 513,
                        "first_generated_output_frame": 33,
                        "output_fps": 16.0,
                    }
                    for key, value in expected.items():
                        if metadata.get(key) != value:
                            raise ValueError(
                                f"{sidecar}: {key}={metadata.get(key)!r}, "
                                f"expected {value!r}"
                            )
                    if metadata.get("sampling_seed_action_invariant") is not True:
                        raise ValueError(f"{sidecar}: action-invariant seed flag is absent")
                    if metadata.get("sampling_seed_model_invariant") is not True:
                        raise ValueError(f"{sidecar}: model-invariant seed flag is absent")
                    observed_video_hash = _sha256(path)
                    if metadata.get("output_sha256") != observed_video_hash:
                        raise ValueError(f"{sidecar}: output video SHA mismatch")
                    candidate_seeds.setdefault((model, context), set()).add(
                        int(metadata["sampling_seed"])
                    )
                count += 1
        counts[model] = count
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)} video/sidecar pairs; sample={missing[:3]}"
        )
    for context in contexts:
        kl = candidate_seeds.get(("ours_kl4rung", context), set())
        mse = candidate_seeds.get(("ours_mse4rung", context), set())
        if len(kl) != 1 or kl != mse:
            raise ValueError(
                f"{context}: candidate seeds are not action/model invariant: "
                f"KL={sorted(kl)} MSE={sorted(mse)}"
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--fleet-root", type=Path, required=True)
    parser.add_argument("--kl-root", type=Path, required=True)
    parser.add_argument("--mse-root", type=Path, required=True)
    parser.add_argument("--kl-checkpoint", type=Path)
    parser.add_argument("--mse-checkpoint", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-media", action="store_true")
    args = parser.parse_args()
    payload = build(
        args.manifest.absolute(),
        args.source_provenance.absolute(),
        args.fleet_root.absolute(),
        args.kl_root.absolute(),
        args.mse_root.absolute(),
    )
    if args.verify_media and not (
        args.kl_checkpoint and args.mse_checkpoint and args.runner
    ):
        parser.error(
            "--verify-media requires --kl-checkpoint, --mse-checkpoint, and --runner"
        )
    counts = verify_media(
        payload,
        checkpoints={
            "ours_kl4rung": args.kl_checkpoint,
            "ours_mse4rung": args.mse_checkpoint,
        },
        runner=args.runner,
    ) if args.verify_media else {}
    _atomic_json(args.output.absolute(), payload)
    print(json.dumps({
        "output": str(args.output.absolute()),
        "contexts": len(payload["context_ids"]),
        "models": list(payload["models"]),
        "verified_video_sidecar_pairs": counts,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
