#!/usr/bin/env python3
"""Build the Panel32 resolver for ARBITRARY candidate fleets (generalised step-500 prepare).

Generalises ``grids/eval/prepare_ode_step500_eval.py`` without editing it: the
six frozen family seats (``ours_no_gan``, ``lingbot``, ``dreamx``,
``matrixgame2``, ``minwm``, ``yume5b``) come from the transferred reference
fleet exactly as before (``panel32_eval_config.build``), and any number of
candidates is added with ``--candidate MODEL_ID=FLEET_DIR``.  Every candidate
is registered like the step-500 ODE rows were: family ``ours``, 33 context
frames, source frames 0-32, file ``{MODEL_ID}_{context_id}_{action}.mp4``.

``--verify-media`` checks every reference video/sidecar exists and, for each
candidate video, that the sidecar matches the panel contract (IDs, panel
manifest, 40 chunks / 480 generated / 513 total frames at 16 fps, clean fill,
six cache chunks, output SHA) and that checkpoint, runner, rung list and
sampler are constant within a model and the sampling seed follows the locked
``arrwm-panel32-ode-v1`` rule (hence is action- and model-invariant).

``--contexts`` / ``--allow-missing`` give the SMOKE subset mode: only the named
contexts are verified and absent candidate videos are tolerated (reported).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

CODE_ROOT = Path(os.environ.get("ARRWM_CODE_ROOT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(CODE_ROOT / "grids" / "eval"))
from panel32_eval_config import build as build_base  # noqa: E402  (unchanged)

REFERENCE_MODELS = ("ours_no_gan", "lingbot", "dreamx", "matrixgame2", "minwm", "yume5b")
ACTIONS = ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N")
UNIFORM_KEYS = ("checkpoint_sha256", "teacher_checkpoint_sha256", "config_sha256",
                "runner_sha256", "denoising_rungs", "objective", "sampler",
                "teacher_wrapper_sha256", "student_checkpoint_embedded_step")
EXPECTED_FIXED = {
    "cache_fill": "three-real-chunk-clean-fill",
    "cache_chunks": 6,
    "generated_chunks": 40,
    "generated_pixel_frames": 480,
    "total_pixel_frames": 513,
    "first_generated_output_frame": 33,
    "output_fps": 16.0,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def locked_seed(context_id: str, base_seed: int = 1234) -> int:
    """Same rule as ode_panel32_runner.sampling_seed (kept torch-free here)."""
    digest = hashlib.sha256(
        b"arrwm-panel32-ode-v1\0" + str(base_seed).encode("ascii") + b"\0"
        + context_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build(manifest: Path, provenance: Path, fleet_root: Path,
          candidates: dict[str, Path]) -> dict[str, Any]:
    payload = build_base(manifest, provenance, fleet_root)
    models = payload["models"]
    overlap = set(candidates) & set(REFERENCE_MODELS)
    if overlap:
        raise ValueError(f"candidate IDs collide with frozen reference IDs: {sorted(overlap)}")
    for model, root in candidates.items():
        models[model] = {
            "family": "ours",
            "context_frames": 33,
            "source_frames_inclusive": [0, 32],
            "path_template": str(root.resolve() / (model + "_{context_id}_{action}.mp4")),
        }
    keep = list(REFERENCE_MODELS) + list(candidates)
    payload["models"] = {model: models[model] for model in keep}
    payload["evaluation_models"] = keep
    payload["candidate_models"] = list(candidates)
    payload["reference_models"] = list(REFERENCE_MODELS)
    payload["ode_models"] = list(candidates)
    payload.pop("main_models", None)
    payload.pop("ablation_models", None)
    if payload["family_seats"].get("ours") != "ours_no_gan":
        raise ValueError("family seat for 'ours' is no longer ours_no_gan")
    return payload


def verify_media(payload: dict[str, Any], contexts: list[str], allow_missing: bool,
                 hash_videos: bool) -> dict[str, Any]:
    candidates = list(payload["candidate_models"])
    counts: dict[str, int] = {}
    missing_refs: list[str] = []
    missing_candidates: list[str] = []
    contracts: dict[str, dict[str, Any]] = {}
    for model, record in payload["models"].items():
        count = 0
        uniform: dict[str, set[str]] = {key: set() for key in UNIFORM_KEYS}
        for context in contexts:
            for action in ACTIONS:
                disk_action = record.get("noop_disk_action", "N") if action == "N" else action
                path = Path(record["path_template"].format(context_id=context, action=disk_action))
                sidecar = Path(str(path) + ".json")
                if not path.is_file() or not sidecar.is_file():
                    (missing_candidates if model in candidates else missing_refs).append(str(path))
                    continue
                if model in candidates:
                    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                    expected = {
                        "model_id": model, "context_id": context, "action": action,
                        "panel_manifest_sha256": payload["panel_manifest_sha256"],
                        "sampling_seed": locked_seed(context), **EXPECTED_FIXED,
                    }
                    for key, value in expected.items():
                        if metadata.get(key) != value:
                            raise ValueError(
                                f"{sidecar}: {key}={metadata.get(key)!r}, expected {value!r}")
                    for flag in ("sampling_seed_action_invariant", "sampling_seed_model_invariant"):
                        if metadata.get(flag) is not True:
                            raise ValueError(f"{sidecar}: {flag} is not true")
                    if hash_videos and metadata.get("output_sha256") != sha256(path):
                        raise ValueError(f"{sidecar}: output video SHA mismatch")
                    for key in UNIFORM_KEYS:
                        uniform[key].add(json.dumps(metadata.get(key), sort_keys=True))
                count += 1
        counts[model] = count
        if model in candidates:
            varying = {key: sorted(values) for key, values in uniform.items() if len(values) > 1}
            if varying:
                raise ValueError(f"{model}: sidecar fields vary across videos: {list(varying)}")
            contracts[model] = {key: (json.loads(next(iter(values))) if values else None)
                                for key, values in uniform.items()}
    if missing_refs:
        raise FileNotFoundError(
            f"missing {len(missing_refs)} reference video/sidecar pairs; sample={missing_refs[:3]}")
    if missing_candidates and not allow_missing:
        raise FileNotFoundError(
            f"missing {len(missing_candidates)} candidate video/sidecar pairs; "
            f"sample={missing_candidates[:3]}")
    return {"verified_video_sidecar_pairs": counts,
            "missing_candidate_videos": len(missing_candidates),
            "candidate_contracts": contracts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--fleet-root", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[], metavar="MODEL_ID=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-media", action="store_true")
    parser.add_argument("--no-hash-videos", action="store_true")
    parser.add_argument("--contexts", default="")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    candidates: dict[str, Path] = {}
    for item in args.candidate:
        model, _, root = item.partition("=")
        if not model or not root or model in candidates:
            parser.error(f"bad --candidate {item!r}")
        candidates[model] = Path(root)
    if not candidates:
        parser.error("at least one --candidate is required")
    payload = build(args.manifest.absolute(), args.source_provenance.absolute(),
                    args.fleet_root.absolute(), candidates)
    contexts = [c for c in args.contexts.split(",") if c] or list(payload["context_ids"])
    unknown = set(contexts) - set(payload["context_ids"])
    if unknown:
        parser.error(f"unknown contexts {sorted(unknown)}")
    summary: dict[str, Any] = {}
    if args.verify_media:
        summary = verify_media(payload, contexts, args.allow_missing, not args.no_hash_videos)
        atomic_json(args.output.with_name(args.output.stem + "_candidate_contracts.json"), summary)
    atomic_json(args.output.absolute(), payload)
    print(json.dumps({"output": str(args.output.absolute()),
                      "contexts_verified": len(contexts), "models": list(payload["models"]),
                      **summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
