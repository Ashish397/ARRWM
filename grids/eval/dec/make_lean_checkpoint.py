#!/usr/bin/env python3
"""Make and verify the bf16 inference-only ("lean") copy of a full DMD checkpoint.

The published "Ours" rows were generated from
``ckpts/<arm>/phase1_step0001000.pt.lean.pt``.  Those files were written by
``interactive/engine.py::save_lean_checkpoint`` (also reachable as
``python interactive/engine.py --ckpt X --save_lean_ckpt``): keep the keys
``generator, action_projection, action_token_projection, reverse_noiser,
forward_noiser, step, config_name`` and cast floating tensors to bf16.  This
wrapper calls that SAME function from the engine tree (nothing is
re-implemented) with an explicit output path, then verifies the result against
the published lean checkpoint:

* same top-level keys; same tensor names, shapes and dtypes in every state dict;
* ``reverse_noiser`` present (so ``--carn-commit auto`` switches the commit ON,
  as for the published row) and the embedded ``step`` equal to the reference;
* every tensor finite, and the generator not identical to the reference.

CPU only.  With mmap the full 17.5 GB file is not read into memory: about
6 GB (fp32 generator + heads) is paged in and 2.9 GB written; expect <= 12 GB
RSS and 1-3 minutes, dominated by filesystem reads.  An existing output that
names the same source is verified, not rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state(value):
    if isinstance(value, dict) and "state_dict" in value and isinstance(value["state_dict"], dict):
        return value["state_dict"]
    return value


def describe(checkpoint: dict) -> dict:
    """{group: {tensor name: (shape, dtype)}} for the state-dict groups."""
    result = {}
    for key, value in checkpoint.items():
        value = _state(value)
        if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
            result[key] = {name: (tuple(t.shape), str(t.dtype)) for name, t in value.items()}
    return result


def verify(lean: dict, reference: dict, *, allow_step_mismatch: bool) -> dict:
    problems: list[str] = []      # fatal: the engine would behave differently or fail
    warnings: list[str] = []      # recorded, not fatal
    required = ("generator", "action_projection", "action_token_projection", "reverse_noiser")
    plain = lambda d: sorted(k for k in d if not k.startswith("_lean"))  # noqa: E731
    if plain(lean) != plain(reference):
        warnings.append(f"top-level keys differ: {plain(lean)} vs reference {plain(reference)}")
    mine, ref = describe(lean), describe(reference)
    for group in sorted(set(mine) | set(ref)):
        sink = problems if group in required else warnings
        a, b = mine.get(group), ref.get(group)
        if a is None or b is None:
            sink.append(f"state dict '{group}' present only in "
                        f"{'reference' if a is None else 'new checkpoint'}")
            continue
        if a != b:
            names = sorted(set(a) ^ set(b))
            changed = [n for n in sorted(set(a) & set(b)) if a[n] != b[n]]
            sink.append(f"'{group}': {len(names)} tensor names differ {names[:4]}, "
                        f"{len(changed)} shapes/dtypes differ {changed[:4]}")
    for group in required:
        if group not in mine and not any(f"'{group}'" in p for p in problems):
            problems.append(f"required state dict '{group}' is missing")
    if "reverse_noiser" in mine and "out_proj.weight" not in mine["reverse_noiser"]:
        problems.append("reverse_noiser has no out_proj.weight (engine would switch the commit OFF)")
    step, ref_step = lean.get("step"), reference.get("step")
    if step != ref_step:
        message = f"embedded step {step!r} != reference step {ref_step!r}"
        (warnings if allow_step_mismatch or step is None or ref_step is None else problems).append(message)
    nonfinite = 0
    identical = total = 0
    for group in mine:
        tensors = _state(lean[group])
        ref_tensors = _state(reference[group]) if group in ref else {}
        for name, tensor in tensors.items():
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor.float()).all()):
                nonfinite += 1
            if group == "generator" and name in ref_tensors and tensor.is_floating_point():
                total += 1
                other = ref_tensors[name]
                if other.shape == tensor.shape and bool(torch.equal(tensor, other)):
                    identical += 1
    if nonfinite:
        problems.append(f"{nonfinite} tensors contain non-finite values")
    if total and identical == total:
        problems.append("generator is bit-identical to the reference checkpoint (wrong file?)")
    return {
        "status": "pass" if not problems else "fail",
        "problems": problems, "warnings": warnings,
        "step": step, "reference_step": ref_step,
        "config_name": lean.get("config_name"), "reference_config_name": reference.get("config_name"),
        "groups": {g: len(v) for g, v in mine.items()},
        "generator_tensors_identical_to_reference": f"{identical}/{total}",
        "lean_from": lean.get("_lean_from"), "lean_dtype": lean.get("_lean_dtype"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True,
                        help="ARRWM tree whose interactive/engine.py wrote the published lean files")
    parser.add_argument("--full", type=Path, required=True, help="full phase1_step*.pt")
    parser.add_argument("--out", type=Path, required=True, help="lean checkpoint to write")
    parser.add_argument("--reference-lean", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--allow-step-mismatch", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(args.engine_root.resolve()))
    import interactive.engine as engine  # the published implementation

    if tuple(engine.LEAN_CKPT_KEYS) != ("generator", "action_projection", "action_token_projection",
                                        "reverse_noiser", "forward_noiser", "step", "config_name"):
        raise SystemExit(f"unexpected LEAN_CKPT_KEYS in {engine.__file__}: {engine.LEAN_CKPT_KEYS}")
    for path in (args.full, args.reference_lean):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    start = time.time()
    wrote = False
    existing = None
    if args.out.is_file():
        existing = engine._torch_load(str(args.out))
        if not isinstance(existing, dict) or existing.get("_lean_from") != str(args.full):
            raise SystemExit(
                f"{args.out} exists but was made from {existing.get('_lean_from') if isinstance(existing, dict) else '?'}; "
                f"refusing to overwrite (expected source {args.full})")
        print(f"[make-lean] existing lean checkpoint names the same source; verifying only", flush=True)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        engine.save_lean_checkpoint(str(args.full), str(args.out))
        wrote = True
    lean = existing if existing is not None else engine._torch_load(str(args.out))
    reference = engine._torch_load(str(args.reference_lean))
    result = verify(lean, reference, allow_step_mismatch=args.allow_step_mismatch)
    result.update({
        "full_checkpoint": str(args.full), "full_bytes": args.full.stat().st_size,
        "lean_checkpoint": str(args.out), "lean_bytes": args.out.stat().st_size,
        "lean_sha256": sha256_file(args.out),
        "reference_lean": str(args.reference_lean),
        "engine_file": str(Path(engine.__file__).resolve()),
        "engine_sha256": sha256_file(Path(engine.__file__)),
        "written_now": wrote, "seconds": round(time.time() - start, 1),
    })
    text = json.dumps(result, indent=2, sort_keys=True, default=str)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_name(f".{args.report.name}.tmp.{os.getpid()}")
        temporary.write_text(text + "\n")
        temporary.replace(args.report)
    print(text, flush=True)
    raise SystemExit(0 if result["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
