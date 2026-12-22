#!/usr/bin/env python3
"""Create path-portable panel-v3 ODE inputs inside the u6ye project tree.

The source and seed-bundle manifests are content manifests, but the originals
also record the absolute staging paths used when they were constructed.  This
utility rewrites only those location fields, verifies every referenced payload,
and updates the source-manifest digest embedded by the bundle index.  It does
not modify the locked panel or any tensor/video payload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def require_file(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256(path)
    if observed != expected:
        raise ValueError(
            f"{label} SHA mismatch: {path}: expected {expected}, got {observed}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Preserve the user-facing /projects/u6ye namespace.  Path.resolve()
    # canonicalises that mount to its storage-backend name on Isambard, which
    # would re-introduce machine-specific paths into the portable manifests.
    panel = args.panel.absolute()
    stage = args.stage.absolute()
    output = args.output.absolute()
    panel_hash = sha256(panel)

    source_in = stage / "sources" / "panel32_source_provenance.json"
    bundle_in = stage / "ours_seed_bundles" / "panel32_seed_bundles.json"
    source = load(source_in)
    bundles = load(bundle_in)
    if source.get("manifest_sha256") != panel_hash:
        raise ValueError("source provenance does not match the locked panel")
    if bundles.get("panel_manifest_sha256") != panel_hash:
        raise ValueError("bundle index does not match the locked panel")
    if source.get("panel_id") != bundles.get("panel_id"):
        raise ValueError("source/bundle panel IDs differ")

    source["manifest"] = str(panel)
    source["output_root"] = str(stage / "sources")
    for row in source.get("rows", []):
        row["panel_manifest"] = str(panel)
        canonical = row["canonical"]
        stream = stage / "sources" / "streams" / Path(canonical["stream"]).name
        boundary = (
            stage / "sources" / "boundaries" / Path(canonical["boundary_png"]).name
        )
        require_file(stream, canonical["stream_sha256"], "canonical source stream")
        require_file(boundary, canonical["boundary_png_sha256"], "boundary image")
        canonical["stream"] = str(stream)
        canonical["boundary_png"] = str(boundary)

    source_out = output / "panel32_source_provenance.json"
    write(source_out, source)
    source_hash = sha256(source_out)

    prompt = stage / "ours_seed_bundles" / Path(
        bundles["neutral_prompt_embedding"]
    ).name
    require_file(prompt, bundles["neutral_prompt_embedding_sha256"], "prompt embedding")
    bundles["panel_manifest"] = str(panel)
    bundles["source_provenance"] = str(source_out)
    bundles["source_provenance_sha256"] = source_hash
    bundles["neutral_prompt_embedding"] = str(prompt)
    for row in bundles.get("rows", []):
        bundle = stage / "ours_seed_bundles" / Path(row["bundle"]).name
        require_file(bundle, row["bundle_sha256"], "latent seed bundle")
        row["bundle"] = str(bundle)

    bundle_out = output / "panel32_seed_bundles.json"
    write(bundle_out, bundles)

    record = {
        "schema_version": 1,
        "operation": "absolute-path relocation only; payloads unchanged",
        "panel": str(panel),
        "panel_sha256": panel_hash,
        "input_source_provenance": str(source_in),
        "input_source_provenance_sha256": sha256(source_in),
        "portable_source_provenance": str(source_out),
        "portable_source_provenance_sha256": source_hash,
        "input_bundle_index": str(bundle_in),
        "input_bundle_index_sha256": sha256(bundle_in),
        "portable_bundle_index": str(bundle_out),
        "portable_bundle_index_sha256": sha256(bundle_out),
        "contexts": len(bundles.get("rows", [])),
    }
    write(output / "portable_input_provenance.json", record)
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
