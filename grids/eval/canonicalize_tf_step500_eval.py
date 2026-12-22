#!/usr/bin/env python3
"""Expose TF step-500 rollouts under the established ODE evaluation IDs.

The generation queue uses distinct provenance-facing model IDs so that these
new teacher-forced checkpoints cannot be confused with the earlier rollout
checkpoints.  The detector stack, however, intentionally uses the stable paper
IDs ``ours_kl4rung`` and ``ours_mse4rung``.  This creates hard links for the
media and atomic, model-ID-adjusted copies of their JSON sidecars; source data
is left untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ARMS = (
    ("ours_tf_kl4rung", "ours_kl4rung"),
    ("ours_tf_mse4rung", "ours_mse4rung"),
)
ACTIONS = ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N")


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def link_arm(source: Path, destination: Path, source_id: str, target_id: str) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    sidecars = sorted(source.glob(f"{source_id}_*.mp4.json"))
    if len(sidecars) != 32 * len(ACTIONS):
        raise RuntimeError(f"{source_id}: expected 288 sidecars, found {len(sidecars)}")
    written = 0
    for sidecar in sidecars:
        media = Path(str(sidecar)[:-5])
        if not media.is_file() or media.stat().st_size == 0:
            raise RuntimeError(f"missing media for {sidecar}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("model_id") != source_id:
            raise RuntimeError(f"{sidecar}: unexpected model_id={metadata.get('model_id')!r}")
        target_media = destination / media.name.replace(source_id, target_id, 1)
        target_sidecar = Path(str(target_media) + ".json")
        if target_media.exists():
            if not os.path.samefile(media, target_media):
                raise RuntimeError(f"non-identical destination already exists: {target_media}")
        else:
            os.link(media, target_media)
        metadata["model_id"] = target_id
        atomic_json(target_sidecar, metadata)
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kl-source", type=Path, required=True)
    parser.add_argument("--mse-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        "ours_tf_kl4rung": args.kl_source,
        "ours_tf_mse4rung": args.mse_source,
    }
    counts = {}
    for source_id, target_id in ARMS:
        counts[target_id] = link_arm(
            sources[source_id].resolve(),
            (args.output_root / target_id).resolve(),
            source_id,
            target_id,
        )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
