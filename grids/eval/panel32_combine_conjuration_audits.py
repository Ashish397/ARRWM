#!/usr/bin/env python3
"""Union finalized RT-DETR and full-window Qwen conjuration audits.

Both upstream paths remain independent and human-adjudicated.  This combiner
fails closed unless both finalizer summaries report success, validates their
exact five-window grids against the candidate manifest, ORs window labels, and
emits at most one accepted event per (scene, model) at the earliest accepted
onset across both audits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


WINDOWS = (0, 6, 12, 18, 24)


class CombineError(RuntimeError):
    """One or both finalized audits violate the union contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def load_pass_summary(path: Path, expected_profile: str | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CombineError(f"cannot read finalizer summary {path}: {exc}") from exc
    if payload.get("status") != "pass":
        raise CombineError(f"finalizer summary is not complete/pass: {path}")
    if expected_profile is not None and payload.get("profile") != expected_profile:
        raise CombineError(f"unexpected finalized audit profile: {path}")
    return payload


def manifest_keys(path: Path) -> set[tuple[str, str]]:
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"scene", "model"}
    if missing := required - set(frame.columns):
        raise CombineError(f"manifest missing columns: {sorted(missing)}")
    if frame.duplicated(["scene", "model"]).any():
        raise CombineError("manifest contains duplicate (scene, model) keys")
    return set(zip(frame.scene.astype(str), frame.model.astype(str)))


def load_windows(path: Path, keys: set[tuple[str, str]], *, source: str) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    required = {
        "scene", "model", "window_start_s", "window_end_s",
        "conjuration_flag", "video_sha256",
    }
    if missing := required - set(frame.columns):
        raise CombineError(f"{source} windows missing columns: {sorted(missing)}")
    if frame.duplicated(["scene", "model", "window_start_s"]).any():
        raise CombineError(f"{source} windows contain duplicate keys")
    actual_keys = set(zip(frame.scene.astype(str), frame.model.astype(str)))
    if actual_keys != keys or len(frame) != len(keys) * len(WINDOWS):
        raise CombineError(f"{source} windows are not the exact manifest grid")
    starts = pd.to_numeric(frame.window_start_s, errors="coerce")
    ends = pd.to_numeric(frame.window_end_s, errors="coerce")
    if (set(starts.astype(int)) != set(WINDOWS) or
            not np.equal(starts, starts.astype(int)).all() or
            not np.equal(ends, starts + 6).all()):
        raise CombineError(f"{source} windows use invalid endpoints")
    flags = pd.to_numeric(frame.conjuration_flag, errors="coerce")
    if flags.isna().any() or not flags.isin([0, 1]).all():
        raise CombineError(f"{source} windows contain invalid labels")
    digests = frame.video_sha256.astype(str)
    if (~digests.str.fullmatch(r"[0-9a-f]{64}")).any():
        raise CombineError(f"{source} windows contain invalid video hashes")
    output = frame.copy()
    output["window_start_s"] = starts.astype(int)
    output["window_end_s"] = ends.astype(int)
    output["conjuration_flag"] = flags.astype(int)
    return output


def load_positive_events(path: Path, keys: set[tuple[str, str]], *, source: str) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"scene", "model", "time_s", "conjuration_flag"}
    if missing := required - set(frame.columns):
        raise CombineError(f"{source} events missing columns: {sorted(missing)}")
    flags = pd.to_numeric(frame.conjuration_flag, errors="coerce")
    times = pd.to_numeric(frame.time_s, errors="coerce")
    if (flags.isna().any() or not flags.isin([0, 1]).all() or times.isna().any()
            or not np.isfinite(times).all() or ((times < 0) | (times >= 30)).any()):
        raise CombineError(f"{source} events contain invalid labels/times")
    event_keys = set(zip(frame.scene.astype(str), frame.model.astype(str)))
    if not event_keys <= keys:
        raise CombineError(f"{source} events contain keys outside the manifest")
    output = frame.loc[flags.eq(1), ["scene", "model"]].copy()
    output["time_s"] = times[flags.eq(1)].astype(float)
    output["source"] = source
    return output


def validate_events_against_windows(
        events: pd.DataFrame, windows: pd.DataFrame, *, source: str) -> None:
    indexed = windows.set_index(["scene", "model", "window_start_s"])
    for row in events.itertuples(index=False):
        start = next((value for value in WINDOWS
                      if value <= float(row.time_s) < value + 6), None)
        key = (str(row.scene), str(row.model), start)
        if start is None or key not in indexed.index or int(
                indexed.loc[key, "conjuration_flag"]) != 1:
            raise CombineError(
                f"{source} accepted event has no positive source window: "
                f"{row.scene}/{row.model}/{row.time_s}"
            )


def combine(args: argparse.Namespace) -> None:
    detector_summary = load_pass_summary(args.detector_summary)
    full_summary = load_pass_summary(
        args.full_window_summary,
        "panel32-conjuration-v2-qwen-full-window-human-review",
    )
    keys = manifest_keys(args.manifest)
    detector = load_windows(args.detector_windows, keys, source="rtdetr")
    full = load_windows(args.full_window_windows, keys, source="qwen_full_window")
    index = ["scene", "model", "window_start_s"]
    detector_indexed = detector.set_index(index, verify_integrity=True)
    full_indexed = full.set_index(index, verify_integrity=True)
    if not detector_indexed.index.equals(full_indexed.index):
        # Both grids are exact but may have different stable row ordering.
        full_indexed = full_indexed.reindex(detector_indexed.index)
    if not detector_indexed.video_sha256.astype(str).equals(
            full_indexed.video_sha256.astype(str)):
        raise CombineError("RT-DETR and Qwen window grids refer to different videos")

    windows = detector_indexed.reset_index().copy()
    windows["rtdetr_conjuration_flag"] = detector_indexed.conjuration_flag.to_numpy()
    windows["qwen_full_window_conjuration_flag"] = full_indexed.conjuration_flag.to_numpy()
    if "human_or_hand_involved" not in full_indexed.columns:
        raise CombineError("Qwen finalized windows lack human_or_hand_involved")
    involvement = pd.to_numeric(
        full_indexed.human_or_hand_involved, errors="coerce")
    if (involvement.isna().any() or not involvement.isin([0, 1]).all() or
            (involvement > full_indexed.conjuration_flag).any()):
        raise CombineError("Qwen human/hand labels are invalid or not accepted events")
    windows["human_or_hand_involved"] = involvement.astype(int).to_numpy()
    windows["conjuration_flag"] = np.maximum(
        windows.rtdetr_conjuration_flag, windows.qwen_full_window_conjuration_flag,
    ).astype(int)
    windows["conjuration_onset_flag"] = windows.conjuration_flag
    windows["instrument_profile"] = "panel32-conjuration-v2-dual-audit-human-adjudicated"

    detector_events = load_positive_events(
        args.detector_events, keys, source="rtdetr")
    full_events = load_positive_events(
        args.full_window_events, keys, source="qwen_full_window")
    validate_events_against_windows(detector_events, detector, source="rtdetr")
    validate_events_against_windows(full_events, full, source="qwen_full_window")
    event_union = pd.concat([detector_events, full_events], ignore_index=True)
    event_rows = []
    for (scene, model), group in event_union.groupby(["scene", "model"], sort=True):
        earliest = float(group.time_s.min())
        sources = sorted(set(group.source.astype(str)))
        event_rows.append({
            "scene": str(scene), "model": str(model), "time_s": earliest,
            "conjuration_flag": 1,
            "accepted_sources": json.dumps(sources, separators=(",", ":")),
        })
    events = pd.DataFrame(event_rows, columns=[
        "scene", "model", "time_s", "conjuration_flag", "accepted_sources",
    ])
    if events.duplicated(["scene", "model"]).any():
        raise CombineError("combined events did not collapse to one onset per video")

    atomic_csv(windows, args.output_windows)
    atomic_csv(events, args.output_events)
    provenance = {
        "schema_version": 1, "status": "pass",
        "profile": "panel32-conjuration-v2-dual-audit-human-adjudicated",
        "manifest_sha256": sha256_file(args.manifest.resolve()),
        "manifest_video_keys": len(keys), "window_rows": len(windows),
        "accepted_videos": len(events),
        "detector_summary_sha256": sha256_file(args.detector_summary),
        "full_window_summary_sha256": sha256_file(args.full_window_summary),
        "detector_finalizer": detector_summary,
        "full_window_finalizer": full_summary,
        "output_windows_sha256": sha256_file(args.output_windows),
        "output_events_sha256": sha256_file(args.output_events),
    }
    atomic_text(args.provenance,
                json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"windows": len(windows), "accepted_videos": len(events)},
                     indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--detector-windows", type=Path, required=True)
    parser.add_argument("--detector-events", type=Path, required=True)
    parser.add_argument("--detector-summary", type=Path, required=True)
    parser.add_argument("--full-window-windows", type=Path, required=True)
    parser.add_argument("--full-window-events", type=Path, required=True)
    parser.add_argument("--full-window-summary", type=Path, required=True)
    parser.add_argument("--output-windows", type=Path, required=True)
    parser.add_argument("--output-events", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    combine(parser.parse_args())


if __name__ == "__main__":
    main()
