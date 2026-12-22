#!/usr/bin/env python3
"""Merge/validation steps of the generalised Panel32 candidate scoring pipeline.

These are the inline Python blocks of ``sbatch/u6ye/ode_step500_eval_setup.sbatch``
and ``ode_step500_eval_phase1.sbatch`` with the two hard-wired step-500 model
IDs and row counts replaced by the candidate list.  The measurement code itself
(the scorers in ``grids/eval``) is imported/called unchanged; the frozen
reference rows (six family seats, family seat ``ours`` = ``ours_no_gan``) are
reused exactly as phase 1 did.

Subset mode (``--uids`` and/or ``--allow-missing``) is for the smoke test only:
frozen reference rows are restricted to the named contexts and candidate
coverage is taken from the candidate manifest instead of 32 x 9.

Run with ``PYTHONPATH=$CODE/grids/eval:$CODE/code_release``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REFS = ["ours_no_gan", "lingbot", "dreamx", "matrixgame2", "minwm", "yume5b"]
WINDOWS6 = [0, 6, 9, 12, 18, 24]
PAPER_WINDOWS = [0, 6, 12, 18, 24]


def models_arg(value: str) -> list[str]:
    models = [item for item in value.split(",") if item]
    if not models or len(set(models)) != len(models) or set(models) & set(REFS):
        raise SystemExit(f"bad candidate list {value!r}")
    return models


def uids_arg(value: str | None) -> list[str]:
    return [item for item in (value or "").split(",") if item]


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def candidate_videos(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "candidate_video_manifest.csv")


def combine_manifest(args) -> None:
    models = models_arg(args.models)
    uids = uids_arg(args.uids)
    references = pd.read_csv(args.references)
    candidates = pd.read_csv(args.candidates)
    assert set(references.model) == set(REFS), sorted(set(references.model))
    assert len(references) == len(REFS) * 32 * 9
    assert set(candidates.model) == set(models), sorted(set(candidates.model))
    if uids:
        references = references[references.uid.isin(uids)].copy()
        candidates = candidates[candidates.uid.isin(uids)].copy()
    if args.allow_missing:
        dropped = int((~candidates.local_video.astype(bool)).sum())
        candidates = candidates[candidates.local_video.astype(bool)].copy()
        print({"subset_mode_dropped_missing_candidates": dropped})
    else:
        contexts = len(uids) if uids else 32
        assert len(candidates) == len(models) * contexts * 9, len(candidates)
    assert len(candidates) > 0, "no candidate videos"
    assert candidates.local_video.all() and candidates.decoded_frames.notna().all()
    assert (candidates.decoded_frames == candidates.container_frames).all()
    assert (candidates.decoded_frames == 513).all(), "candidate videos must have 513 frames"
    assert (candidates.context_frames == 33).all()
    combined = pd.concat([references, candidates], ignore_index=True, sort=False)
    assert not combined.duplicated(["scene", "model"]).any()
    assert (combined[combined.model.isin(REFS)].groupby("model").size()
            == (len(uids) if uids else 32) * 9).all()
    missing = [path for path in combined.path if not Path(str(path)).is_file()]
    assert not missing, missing[:3]
    out = args.out
    atomic_csv(candidates, out / "candidate_video_manifest.csv")
    atomic_csv(combined, out / "video_manifest.csv")
    print({"candidate_rows": len(candidates), "combined_rows": len(combined),
           "per_model": candidates.groupby("model").size().to_dict()})


def combine_cpu(args) -> None:
    """Fresh candidate CPU rows + frozen family-seat rows (phase-1 block 1)."""
    out, old = args.out, args.old
    models = models_arg(args.models)
    uids = uids_arg(args.uids)
    videos = candidate_videos(out)
    n_videos = len(videos)
    raw = out / "raw_shards" / "cpu"
    raw.mkdir(parents=True, exist_ok=True)
    for stem, per_video in (("cpu_endpoints", 3), ("cpu_windows", 6)):
        paths = sorted(out.glob(f"{stem}_shard*.csv"))
        if not paths:
            paths = sorted(raw.glob(f"{stem}_shard*.csv"))   # re-run after a completed combine
        assert len(paths) == args.shards, (stem, len(paths), args.shards)
        fresh = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        frozen = pd.read_csv(old / f"{stem}.csv")
        frozen = frozen[frozen.model.isin(REFS)].copy()
        assert len(frozen) == len(REFS) * 32 * 9 * per_video, len(frozen)
        if uids:
            frozen = frozen[frozen.scene.str.rsplit("_", n=1).str[0].isin(uids)].copy()
        assert set(fresh.model) == set(models), sorted(set(fresh.model))
        assert len(fresh) == n_videos * per_video, (stem, len(fresh), n_videos * per_video)
        key = ["scene", "model", "horizon_s" if stem == "cpu_endpoints" else "window_start_s"]
        combined = pd.concat([frozen, fresh], ignore_index=True, sort=False)
        assert not combined.duplicated(key).any()
        atomic_csv(combined, out / f"{stem}.csv")
        for path in paths:
            if path.parent != raw:
                path.replace(raw / path.name)
    print({"cpu_models": len(REFS) + len(models), "candidate_videos": n_videos})


def merge_gpu(args) -> None:
    """Merge style/control/geometry producers (phase-1 block 2)."""
    import final_v3_quality_summary as quality
    out = args.out
    n_videos = len(candidate_videos(out))
    style = quality.shards(out, "style_windows")
    control = quality.shards(out, "control_windows")
    geometry = quality.json_windows(out, "geometry")
    expected = n_videos * len(WINDOWS6)
    assert len(style) == expected, ("style", len(style), expected)
    assert len(control) == expected, ("control", len(control), expected)
    assert len(geometry) == expected, ("geometry", len(geometry), expected)
    for name, frame, column in (("style", style, "drift_from_real"),
                                ("control", control, "magnitude"),
                                ("geometry", geometry, "p_uncanny_raw")):
        values = pd.to_numeric(frame[column], errors="coerce")
        assert values.notna().all() and np.isfinite(values).all(), f"{name}: non-finite {column}"
    print({"style_rows": len(style), "control_rows": len(control),
           "geometry_rows": len(geometry)})


def vector_control(args) -> None:
    """Final 45-degree / magnitude vector rule on the saved g vectors."""
    if not args.allow_partial:
        import panel32_score_vector_control as scorer
        result = scorer.score(args.raw_control.resolve())
    else:
        from panel32_control_rule import apply_vector_control_rule
        frame = pd.read_csv(args.raw_control)
        assert not frame.duplicated(["scene", "model", "window_start_s"]).any()
        result = apply_vector_control_rule(frame)
        result["uid"] = result.scene.astype(str).str.rsplit("_", n=1).str[0]
        result = result.sort_values(["model", "scene", "window_start_s"]).reset_index(drop=True)
    atomic_csv(result, args.output)
    print({"output": str(args.output), "models": sorted(result.model.unique()),
           "rows": len(result), "failures": int(result.control_failure.sum()),
           "control_rule_id": str(result.control_rule_id.iloc[0])})


def merge_conjuration_audit(args) -> None:
    """Validate and merge the RT-DETR temporal audit queue (phase-1 block 5)."""
    root = args.dir
    n_videos = len(candidate_videos(args.out))
    frames = []
    processed = 0
    for shard in range(args.shards):
        tag = f"shard{shard:03d}-of-{args.shards:03d}"
        summary = json.loads((root / f"summary_{tag}.json").read_text())
        assert summary["status"] == "pass" and not summary["errors"], tag
        processed += int(summary["processed_videos"])
        frames.append(pd.read_csv(root / f"candidates_{tag}.csv"))
    assert processed == n_videos, (processed, n_videos)
    rows = pd.concat(frames, ignore_index=True)
    if len(rows):
        assert not rows.duplicated(
            ["scene", "model", "window_start_s", "candidate_index"]).any()
    atomic_csv(rows, root / "all_candidates.csv")
    print({"processed_videos": processed, "candidates": len(rows)})


def count_abrupt(args) -> None:
    try:
        frame = pd.read_csv(args.dense)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        print(0)
        return
    print(int(pd.to_numeric(frame.abrupt_cut, errors="coerce").eq(1).sum()) if len(frame) else 0)


def count_rows(args) -> None:
    try:
        print(len(pd.read_csv(args.csv)))
    except (pd.errors.EmptyDataError, FileNotFoundError):
        print(0)


def expected_counts(args) -> None:
    videos = candidate_videos(args.out)
    print(json.dumps({"videos": len(videos), "scenes": int(videos.scene.nunique()),
                      "models": int(videos.model.nunique())}))


def write_aggregate_config(args) -> None:
    models = models_arg(args.models)
    labels = dict(item.split("=", 1) for item in (args.labels or "").split(";") if "=" in item)
    payload = {
        "schema_version": 1,
        "evaluation_id": args.evaluation_id,
        "actions": ["F", "FR", "R", "BR", "B", "BL", "L", "FL", "N"],
        "window_metrics": ["control", "style", "geometry", "hf"],
        "onset_metrics": ["conjuration", "relocation"],
        "window_starts_s": PAPER_WINDOWS,
        "window_duration_s": 6,
        "family_seat_count": 6,
        "models": [{"model_id": model, "label": labels.get(model, model),
                    "family": "ours", "role": "ours"} for model in models],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "models": models}))


def provisional(args) -> None:
    """Automatic-axis failure table straight from the raw producer outputs.

    Uses the paper rules with no human input: control (vector rule), style
    (drift_from_real > 0.72), geometry (p_uncanny > 0.5), HF (six-family panel,
    reference median - d_blur > 150; the exact function of
    panel32_normalize_metrics), and the direct 6 s relocation flag.  Conjuration
    and temporal relocation need human adjudication and are reported only as
    proposal counts.  This is a preview: the finaliser remains authoritative.
    """
    from panel32_normalize_metrics import hf_flags
    out = args.out
    models = models_arg(args.models)
    resolver = json.loads(args.eval_config.read_text())
    manifest = pd.read_csv(out / "video_manifest.csv")
    videos = candidate_videos(out)
    rows = []

    def add(metric, frame, flag, value_columns):
        frame = frame[frame.model.isin(models) & frame.window_start_s.isin(PAPER_WINDOWS)]
        for record in frame.to_dict("records"):
            rows.append({"scene": record["scene"], "model": record["model"],
                         "metric": metric, "window_start_s": int(record["window_start_s"]),
                         "failed": int(record[flag]),
                         "evidence": json.dumps({c: record.get(c) for c in value_columns},
                                                default=str)})

    control = pd.read_csv(out / "control_window_scored.csv")
    add("control", control, "control_failure",
        ["direction", "g0", "g1", "magnitude", "cosine", "angle_failure",
         "weak_magnitude_failure", "noop_magnitude_failure"])
    style = pd.read_csv(out / "style_windows.csv")
    style["style_failure"] = (style.drift_from_real > 0.72).astype(int)
    add("style", style, "style_failure", ["drift_from_real", "local_adjacent_drift"])
    geometry = pd.read_csv(out / "geometry_windows.csv")
    add("geometry", geometry, "geometry_flag", ["p_uncanny_raw"])
    hf = hf_flags(out, manifest, resolver, models)
    cpu = pd.read_csv(out / "cpu_windows.csv")[
        ["scene", "model", "window_start_s", "d_blur_from_early_base"]]
    hf = hf.merge(cpu, on=["scene", "model", "window_start_s"], how="left")
    add("hf", hf, "hf_failure", ["d_blur_from_early_base"])
    reloc_path = out / "relocation_panel_rows.csv"
    if reloc_path.is_file():
        reloc = pd.read_csv(reloc_path)
        reloc = reloc[(reloc.horizon_s == 6) & reloc.model.isin(models)].copy()
        reloc["window_start_s"] = 0
        add("relocation_direct_6s", reloc, "relocation_flag_6s_exploratory",
            ["panel_inliers", "best_peer", "panel_size"])
    table = pd.DataFrame(rows)
    atomic_csv(table, args.output)
    table["action"] = table.scene.str.rsplit("_", n=1).str[1]
    summary = (table.groupby(["model", "metric", "window_start_s"])
               .agg(videos=("failed", "size"), failures=("failed", "sum")).reset_index())
    summary["failure_percent"] = (100 * summary.failures / summary.videos).round(2)
    directional = (table[(table.metric == "control") & (table.action != "N")]
                   .groupby(["model", "window_start_s"])
                   .agg(videos=("failed", "size"), failures=("failed", "sum")).reset_index())
    directional["metric"] = "control_directional"
    directional["failure_percent"] = (100 * directional.failures / directional.videos).round(2)
    summary = pd.concat([summary, directional], ignore_index=True, sort=False)
    atomic_csv(summary, args.output.with_name(args.output.stem + "_summary.csv"))
    pending = {}
    audit = out / "conjuration_v2_audit" / "all_candidates.csv"
    if audit.is_file():
        try:
            pending["conjuration_detector_proposals"] = len(pd.read_csv(audit))
        except pd.errors.EmptyDataError:
            pending["conjuration_detector_proposals"] = 0
    events = out / "long_relocation" / "long_relocation_events.csv"
    if events.is_file():
        try:
            pending["temporal_relocation_proposals"] = len(pd.read_csv(events))
        except pd.errors.EmptyDataError:
            pending["temporal_relocation_proposals"] = 0
    print(json.dumps({"output": str(args.output), "candidate_videos": len(videos),
                      "rows": len(table), "needs_human_adjudication": pending}, indent=2))
    with pd.option_context("display.max_rows", 400, "display.width", 200):
        print(summary.sort_values(["metric", "model", "window_start_s"]).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("combine-manifest")
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--uids")
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(func=combine_manifest)

    p = sub.add_parser("combine-cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--uids")
    p.set_defaults(func=combine_cpu)

    p = sub.add_parser("merge-gpu")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=merge_gpu)

    p = sub.add_parser("vector-control")
    p.add_argument("--raw-control", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-partial", action="store_true")
    p.set_defaults(func=vector_control)

    p = sub.add_parser("merge-conjuration-audit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.set_defaults(func=merge_conjuration_audit)

    p = sub.add_parser("count-abrupt")
    p.add_argument("--dense", type=Path, required=True)
    p.set_defaults(func=count_abrupt)

    p = sub.add_parser("count-rows")
    p.add_argument("--csv", type=Path, required=True)
    p.set_defaults(func=count_rows)

    p = sub.add_parser("expected-counts")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=expected_counts)

    p = sub.add_parser("write-aggregate-config")
    p.add_argument("--models", required=True)
    p.add_argument("--labels")
    p.add_argument("--evaluation-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=write_aggregate_config)

    p = sub.add_parser("provisional")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--eval-config", type=Path, required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=provisional)

    args = parser.parse_args()
    if hasattr(args, "out") and args.out is not None:
        args.out = args.out.resolve()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
