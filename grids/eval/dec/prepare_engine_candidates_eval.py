#!/usr/bin/env python3
"""Panel32 resolver for candidate fleets generated through the ENGINE path
(``interactive/external_models/ours_panel32.py``), i.e. new DMD checkpoints
evaluated like the published "Ours" row.

Same resolver as ``prepare_candidates_eval.py`` (six frozen family seats, seat
``ours`` = ``ours_no_gan``; candidate family ``ours``, 33 context frames, source
frames 0-32) but with the engine's file naming ``{TAG}_{context_id}_{action}.mp4``
and the engine's sidecar schema.  ``--candidate MODEL_ID=TAG=DIR``.

``--verify-media`` requires, for every candidate video, that its sidecar agrees
with the published ``ours_no_gan`` sidecar of the SAME context and action on
every sampling setting (bundle, source stream and boundary, panel manifest,
prompt, seed and seed rule, action vector, denoising steps, CARN commit flag,
frame layout) -- so the row differs from the published one only in the
checkpoint -- and that the checkpoint SHA is constant across the fleet and
different from the published one.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare_candidates_eval import (  # noqa: E402  (same directory, unchanged)
    ACTIONS, REFERENCE_MODELS, atomic_json, build_base, sha256,
)

SETTINGS_KEYS = (
    "schema_version", "context_id", "dataset", "action", "throttle", "steer", "physical_noop",
    "panel_id", "panel_manifest_sha256", "source_stream_sha256",
    "source_boundary_normalized_rgb24_sha256", "bundle_sha256",
    "seed_pixel_frames", "seed_latent_frames", "seed_action_spans_half_open",
    "generation_boundary_canonical_frame", "first_generated_output_frame",
    "generated_frames", "total_frames", "fps", "prompt", "prompt_sha256",
    "sampling_seed", "sampling_seed_rule", "denoising_steps", "carn_commit",
)
EXPECTED_FIXED = {"generated_frames": 480, "total_frames": 513, "fps": 16,
                  "seed_pixel_frames": 33, "seed_latent_frames": 9,
                  "first_generated_output_frame": 33, "denoising_steps": 4, "carn_commit": True}


def build(manifest: Path, provenance: Path, fleet_root: Path,
          candidates: dict[str, tuple[str, Path]]) -> dict[str, Any]:
    payload = build_base(manifest, provenance, fleet_root)
    models = payload["models"]
    overlap = set(candidates) & set(REFERENCE_MODELS)
    if overlap:
        raise ValueError(f"candidate IDs collide with frozen reference IDs: {sorted(overlap)}")
    for model, (tag, root) in candidates.items():
        if not tag or "_" in tag:
            raise ValueError(f"{model}: engine tag {tag!r} must be non-empty without underscores")
        models[model] = {
            "family": "ours",
            "context_frames": 33,
            "source_frames_inclusive": [0, 32],
            "path_template": str(root.resolve() / (tag + "_{context_id}_{action}.mp4")),
        }
    keep = list(REFERENCE_MODELS) + list(candidates)
    payload["models"] = {model: models[model] for model in keep}
    payload["evaluation_models"] = keep
    payload["candidate_models"] = list(candidates)
    payload["reference_models"] = list(REFERENCE_MODELS)
    payload.pop("main_models", None)
    payload.pop("ablation_models", None)
    payload.pop("ode_models", None)
    if payload["family_seats"].get("ours") != "ours_no_gan":
        raise ValueError("family seat for 'ours' is no longer ours_no_gan")
    return payload


def verify_media(payload: dict[str, Any], candidates: dict[str, tuple[str, Path]],
                 contexts: list[str], allow_missing: bool) -> dict[str, Any]:
    counts: dict[str, int] = {}
    missing_refs: list[str] = []
    missing_candidates: list[str] = []
    contracts: dict[str, Any] = {}
    seat = payload["models"]["ours_no_gan"]
    published_hashes: set[str] = set()
    for model, record in payload["models"].items():
        count = 0
        checkpoint_hashes: set[str] = set()
        for context in contexts:
            for action in ACTIONS:
                disk_action = record.get("noop_disk_action", "N") if action == "N" else action
                path = Path(record["path_template"].format(context_id=context, action=disk_action))
                sidecar = Path(str(path) + ".json")
                if not path.is_file() or not sidecar.is_file():
                    (missing_candidates if model in candidates else missing_refs).append(str(path))
                    continue
                if model == "ours_no_gan":
                    published_hashes.add(json.loads(sidecar.read_text()).get("checkpoint_sha256"))
                if model in candidates:
                    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                    reference_path = Path(str(Path(seat["path_template"].format(
                        context_id=context, action=action))) + ".json")
                    reference = json.loads(reference_path.read_text(encoding="utf-8"))
                    if metadata.get("model_tag") != candidates[model][0]:
                        raise ValueError(f"{sidecar}: model_tag={metadata.get('model_tag')!r}")
                    for key, value in EXPECTED_FIXED.items():
                        if metadata.get(key) != value:
                            raise ValueError(f"{sidecar}: {key}={metadata.get(key)!r}, expected {value!r}")
                    for key in SETTINGS_KEYS:
                        if key not in reference:
                            raise ValueError(f"{reference_path}: published sidecar lacks {key}")
                        if metadata.get(key) != reference[key]:
                            raise ValueError(
                                f"{sidecar}: {key}={metadata.get(key)!r} differs from the published "
                                f"ours_no_gan value {reference[key]!r}")
                    if path.stat().st_size < 100_000:
                        raise ValueError(f"{path}: implausibly small video")
                    checkpoint_hashes.add(str(metadata.get("checkpoint_sha256")))
                count += 1
        counts[model] = count
        if model in candidates:
            if len(checkpoint_hashes) > 1:
                raise ValueError(f"{model}: several checkpoint hashes in one fleet: {sorted(checkpoint_hashes)}")
            contracts[model] = {"checkpoint_sha256": next(iter(checkpoint_hashes), None),
                                "tag": candidates[model][0]}
    if missing_refs:
        raise FileNotFoundError(
            f"missing {len(missing_refs)} reference video/sidecar pairs; sample={missing_refs[:3]}")
    if missing_candidates and not allow_missing:
        raise FileNotFoundError(
            f"missing {len(missing_candidates)} candidate video/sidecar pairs; "
            f"sample={missing_candidates[:3]}")
    for model, contract in contracts.items():
        if contract["checkpoint_sha256"] in published_hashes and not os.environ.get(
                "DEC_ALLOW_PUBLISHED_CHECKPOINT"):
            raise ValueError(f"{model}: fleet was generated from the PUBLISHED ours_no_gan checkpoint")
    return {"verified_video_sidecar_pairs": counts,
            "missing_candidate_videos": len(missing_candidates),
            "candidate_contracts": contracts,
            "published_ours_no_gan_checkpoint_sha256": sorted(h for h in published_hashes if h)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--fleet-root", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[], metavar="MODEL_ID=TAG=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-media", action="store_true")
    parser.add_argument("--contexts", default="")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    candidates: dict[str, tuple[str, Path]] = {}
    for item in args.candidate:
        parts = item.split("=", 2)
        if len(parts) != 3 or not all(parts) or parts[0] in candidates:
            parser.error(f"bad --candidate {item!r} (MODEL_ID=TAG=DIR)")
        candidates[parts[0]] = (parts[1], Path(parts[2]))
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
        summary = verify_media(payload, candidates, contexts, args.allow_missing)
        atomic_json(args.output.with_name(args.output.stem + "_candidate_contracts.json"), summary)
    atomic_json(args.output.absolute(), payload)
    print(json.dumps({"output": str(args.output.absolute()), "contexts_verified": len(contexts),
                      "models": list(payload["models"]), **summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
