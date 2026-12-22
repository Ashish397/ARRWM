import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from grids.eval.panel32_combine_conjuration_audits import CombineError, combine
from grids.eval.panel32_conjuration_v2_full_window_triage import PROFILE


def _inputs(tmp_path: Path) -> argparse.Namespace:
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([
        {"scene": "a_F", "model": "m"},
        {"scene": "b_F", "model": "m"},
    ]).to_csv(manifest, index=False)
    keys = [("a_F", "m"), ("b_F", "m")]
    digest = "b" * 64
    detector_rows = []
    full_rows = []
    for scene, model in keys:
        for start in (0, 6, 12, 18, 24):
            detector_rows.append({
                "scene": scene, "model": model, "window_start_s": start,
                "window_end_s": start + 6,
                "conjuration_flag": int(scene == "a_F" and start in {0, 6}),
                "video_sha256": digest,
            })
            full_rows.append({
                "scene": scene, "model": model, "window_start_s": start,
                "window_end_s": start + 6,
                "conjuration_flag": int((scene, start) in {("a_F", 0), ("b_F", 6)}),
                "human_or_hand_involved": int(scene == "b_F" and start == 6),
                "video_sha256": digest,
            })
    detector_windows = tmp_path / "detector_windows.csv"
    full_windows = tmp_path / "full_windows.csv"
    pd.DataFrame(detector_rows).to_csv(detector_windows, index=False)
    pd.DataFrame(full_rows).to_csv(full_windows, index=False)
    detector_events = tmp_path / "detector_events.csv"
    full_events = tmp_path / "full_events.csv"
    pd.DataFrame([
        {"scene": "a_F", "model": "m", "time_s": 4.0, "conjuration_flag": 1},
        {"scene": "a_F", "model": "m", "time_s": 8.0, "conjuration_flag": 1},
    ]).to_csv(detector_events, index=False)
    pd.DataFrame([
        {"scene": "a_F", "model": "m", "time_s": 3.0, "conjuration_flag": 1},
        {"scene": "b_F", "model": "m", "time_s": 8.25, "conjuration_flag": 1},
    ]).to_csv(full_events, index=False)
    detector_summary = tmp_path / "detector_summary.json"
    full_summary = tmp_path / "full_summary.json"
    detector_summary.write_text(json.dumps({"status": "pass"}))
    full_summary.write_text(json.dumps({"status": "pass", "profile": PROFILE}))
    return argparse.Namespace(
        manifest=manifest, detector_windows=detector_windows,
        detector_events=detector_events, detector_summary=detector_summary,
        full_window_windows=full_windows, full_window_events=full_events,
        full_window_summary=full_summary,
        output_windows=tmp_path / "combined_windows.csv",
        output_events=tmp_path / "combined_events.csv",
        provenance=tmp_path / "provenance.json",
    )


def test_finalized_audit_union_deduplicates_to_earliest_video_onset(
        tmp_path: Path) -> None:
    arguments = _inputs(tmp_path)
    combine(arguments)
    events = pd.read_csv(arguments.output_events)
    assert list(events[["scene", "time_s"]].itertuples(index=False, name=None)) == [
        ("a_F", 3.0), ("b_F", 8.25),
    ]
    assert not events.duplicated(["scene", "model"]).any()
    windows = pd.read_csv(arguments.output_windows)
    assert windows.conjuration_flag.sum() == 3
    assert windows.human_or_hand_involved.sum() == 1


def test_union_fails_closed_until_both_finalizers_pass(tmp_path: Path) -> None:
    arguments = _inputs(tmp_path)
    arguments.full_window_summary.write_text(json.dumps({
        "status": "pending", "profile": PROFILE,
    }))
    with pytest.raises(CombineError, match="not complete/pass"):
        combine(arguments)
