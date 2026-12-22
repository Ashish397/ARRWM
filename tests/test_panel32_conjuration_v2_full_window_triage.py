import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from grids.eval.panel32_conjuration_v2_audit import (
    AuditError,
    RTDETR_COCO_LABELS,
    validate_rtdetr_id2label,
)
from grids.eval.panel32_conjuration_v2_full_window_triage import (
    MODEL_ID,
    PROFILE,
    PROMPT,
    REVIEW_COLUMNS,
    SCORE_COLUMNS,
    TriageError,
    expected_windows,
    finalize,
    merge,
    sha256_file,
)


def test_rtdetr_recall_uses_exact_complete_80_label_mapping() -> None:
    assert len(RTDETR_COCO_LABELS) == len(set(RTDETR_COCO_LABELS)) == 80
    assert RTDETR_COCO_LABELS[3:5] == ("motorbike", "aeroplane")
    assert "motorcycle" not in RTDETR_COCO_LABELS
    assert "airplane" not in RTDETR_COCO_LABELS
    assert "hand" not in RTDETR_COCO_LABELS
    validate_rtdetr_id2label({str(index): label for index, label in
                             enumerate(RTDETR_COCO_LABELS)})


def test_full_window_prompt_queues_bottom_boundary_hands_for_review() -> None:
    normalized = " ".join(PROMPT.split())
    assert "including an arm, limb, or hand" in normalized
    assert "even if it first appears at the bottom or another image boundary" in normalized
    assert "Human review, not this triage" in normalized
    assert "including an egocentric hand entering from the bottom" not in normalized


def test_rtdetr_label_validation_fails_on_alias_or_missing_class() -> None:
    mapping = {index: label for index, label in enumerate(RTDETR_COCO_LABELS)}
    mapping[3] = "motorcycle"
    with pytest.raises(AuditError, match="differs from the locked 80-class"):
        validate_rtdetr_id2label(mapping)


def test_two_model_panel32_has_exact_2880_full_window_scores() -> None:
    manifest = pd.DataFrame([
        {"scene": f"ctx{context:02d}_{action}", "model": model}
        for model in ("ours_kl4rung", "ours_mse4rung")
        for context in range(32)
        for action in ("F", "B", "L", "R", "FL", "FR", "BL", "BR", "N")
    ])
    windows = expected_windows(manifest)
    assert len(manifest) == 2 * 32 * 9
    assert len(windows) == 2 * 32 * 9 * 5 == 2880
    assert windows.window_id.is_unique
    mapping = {index: label for index, label in enumerate(RTDETR_COCO_LABELS[:-1])}
    with pytest.raises(AuditError, match="expected 0..79"):
        validate_rtdetr_id2label(mapping)


def _manifest(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.csv"
    pd.DataFrame([{
        "scene": "ctx_F", "model": "model-a",
        "path": str(tmp_path / "video.mp4"), "fps": 16.0,
        "context_frames": 33, "decoded_frames": 513,
    }]).to_csv(path, index=False)
    return path


def _score_grid(tmp_path: Path, manifest_path: Path) -> Path:
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    rows = expected_windows(manifest)
    evidence = tmp_path / "queued.jpg"
    evidence.write_bytes(b"review evidence")
    prompt_sha = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    rows["p_conjuration_vlm"] = [0.05, 0.25, 0.01, 0.02, 0.03]
    rows["queue_threshold"] = 0.10
    rows["queue_flag"] = [0, 1, 0, 0, 0]
    rows["model_id"] = MODEL_ID
    rows["prompt_sha256"] = prompt_sha
    rows["video_path"] = str(tmp_path / "video.mp4")
    rows["video_sha256"] = "a" * 64
    rows["evidence_path"] = ["", str(evidence), "", "", ""]
    rows["evidence_sha256"] = ["", sha256_file(evidence), "", "", ""]
    rows["profile"] = PROFILE
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    rows[list(SCORE_COLUMNS)].to_csv(shard_dir / "shard000.csv", index=False)
    return shard_dir


def test_full_window_finalize_requires_only_queued_human_verdicts(
        tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    shards = _score_grid(tmp_path, manifest)
    merged = tmp_path / "merged"
    merge(argparse.Namespace(manifest=manifest, shards=shards, output=merged))

    scores = pd.read_csv(merged / "full_window_scores.csv", keep_default_na=False)
    queue = pd.read_csv(merged / "human_hand_adjudication.csv",
                        keep_default_na=False)
    assert len(scores) == 5
    assert len(queue) == 1
    assert int(queue.iloc[0].window_start_s) == 6
    with pytest.raises(TriageError, match="every queued window needs"):
        finalize(argparse.Namespace(
            manifest=manifest, scores=merged / "full_window_scores.csv",
            adjudication=merged / "human_hand_adjudication.csv",
            sidecar=merged / "merge.json", output=tmp_path / "final",
        ))

    queue.loc[0, "adjudication"] = 0
    queue.loc[0, "human_or_hand_involved"] = 0
    queue.loc[0, "reason"] = "No abrupt persistent birth on manual review."
    queue[list(REVIEW_COLUMNS)].to_csv(
        merged / "human_hand_adjudication.csv", index=False)
    finalize(argparse.Namespace(
        manifest=manifest, scores=merged / "full_window_scores.csv",
        adjudication=merged / "human_hand_adjudication.csv",
        sidecar=merged / "merge.json", output=tmp_path / "final",
    ))
    final_windows = pd.read_csv(tmp_path / "final/human_hand_windows.csv")
    assert len(final_windows) == 5
    assert final_windows.conjuration_flag.sum() == 0
    assert pd.read_csv(tmp_path / "final/human_hand_events_adjudicated.csv").empty


def test_accepted_human_hand_window_requires_exact_onset(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    shards = _score_grid(tmp_path, manifest)
    merged = tmp_path / "merged"
    merge(argparse.Namespace(manifest=manifest, shards=shards, output=merged))
    queue = pd.read_csv(merged / "human_hand_adjudication.csv",
                        keep_default_na=False)
    queue.loc[0, "adjudication"] = 1
    queue.loc[0, "human_or_hand_involved"] = 1
    queue.loc[0, "reason"] = "A hand materializes in the interior and persists."
    queue[list(REVIEW_COLUMNS)].to_csv(
        merged / "human_hand_adjudication.csv", index=False)
    arguments = argparse.Namespace(
        manifest=manifest, scores=merged / "full_window_scores.csv",
        adjudication=merged / "human_hand_adjudication.csv",
        sidecar=merged / "merge.json", output=tmp_path / "final",
    )
    with pytest.raises(TriageError, match="in-window birth_time_s"):
        finalize(arguments)
    queue.loc[0, "birth_time_s"] = 8.25
    queue[list(REVIEW_COLUMNS)].to_csv(
        merged / "human_hand_adjudication.csv", index=False)
    finalize(arguments)
    events = pd.read_csv(tmp_path / "final/human_hand_events_adjudicated.csv")
    assert events[["time_s", "conjuration_flag",
                   "human_or_hand_involved"]].iloc[0].tolist() == [8.25, 1, 1]

