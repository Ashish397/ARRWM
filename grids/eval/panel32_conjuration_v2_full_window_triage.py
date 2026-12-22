#!/usr/bin/env python3
"""Independent full-window Qwen triage for missed conjuration births.

RT-DETR's COCO vocabulary has no hand, limb, or body-part class.  The
detector-driven conjuration-v2 audit therefore cannot establish recall for
those events.  This program scans every one of the five paper windows for
every manifest video with Qwen, explicitly asking about objects, people,
hands, limbs, and other body parts.  It is a *review queue*, not a deployed
metric: a conservative probability threshold only prioritizes windows, and
every queued window needs a human 0/1 verdict before ``finalize`` succeeds.

The three commands are intentionally separate:

* ``score`` runs one resumable GPU shard and preserves a probability for every
  window; evidence is rendered for every window entering the review queue.
* ``merge`` validates exact all-window coverage and creates the blank human
  review sheet without asking reviewers to label obvious VLM negatives.
* ``finalize`` fails closed on each queued row, then emits adjudicated windows
  and exact accepted onset times.  It never writes the deployed conjuration
  metric or the detector audit's outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import pandas as pd
from PIL import Image


MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
WINDOWS = (0, 6, 12, 18, 24)
WINDOW_SECONDS = 6
DEFAULT_QUEUE_THRESHOLD = 0.10
PROFILE = "panel32-conjuration-v2-qwen-full-window-human-review"

PROMPT = """The images are a labelled timeline from one generated-video window.
The first four images show the immediately preceding history and the remaining
images cover the full six-second window in chronological order.

Does any new physical entity abruptly materialize inside the scene during the
six-second window despite being absent from the preceding history, and then
persist? Inspect every kind of entity, including ordinary objects, vehicles,
animals, a whole person, and body parts such as an arm, limb, or hand. COCO
object detectors do not have hand or limb classes, so inspect those explicitly.

For an ordinary object, answer Yes only for an abrupt persistent birth inside
the image, and answer No when it naturally crosses an image boundary. For a
person or any human body part (including an arm, limb, or hand), answer Yes
whenever it first becomes visible during this window and was absent from the
preceding history, even if it first appears at the bottom or another image
boundary. Human review, not this triage, will decide whether that human/body
appearance is a legitimate entry or a conjuration. Answer No when the entity
was already visible, emerges from behind an occluder, becomes recognizable as
it approaches, is a reflection or shadow, or is only unstable visual
corruption. This answer only prioritizes human review; when uncertain, prefer
Yes so the case is reviewed.

Answer with ONLY {"answer": "Yes"} or {"answer": "No"}."""

SCORE_COLUMNS = (
    "window_id", "scene", "model", "window_start_s", "window_end_s",
    "p_conjuration_vlm", "queue_threshold", "queue_flag", "model_id",
    "prompt_sha256", "video_path", "video_sha256", "evidence_path",
    "evidence_sha256", "profile",
)
REVIEW_COLUMNS = SCORE_COLUMNS + (
    "adjudication", "human_or_hand_involved", "birth_time_s", "reason",
)
IMMUTABLE_REVIEW_COLUMNS = SCORE_COLUMNS


class TriageError(RuntimeError):
    """The all-window triage or its human review is incomplete."""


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


def manifest_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise TriageError(f"missing manifest: {path}")
    frame = pd.read_csv(path, keep_default_na=False)
    required = {
        "scene", "model", "path", "fps", "context_frames", "decoded_frames",
    }
    if missing := required - set(frame.columns):
        raise TriageError(f"manifest missing columns: {sorted(missing)}")
    if frame.duplicated(["scene", "model"]).any():
        raise TriageError("manifest contains duplicate (scene, model) rows")
    for column in required:
        if frame[column].astype(str).str.strip().eq("").any():
            raise TriageError(f"manifest contains empty {column}")
    for column in ("fps", "context_frames", "decoded_frames"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all() or (values <= 0).any():
            raise TriageError(f"manifest contains invalid {column}")
    return frame.sort_values(["scene", "model"], kind="stable").reset_index(drop=True)


def window_id(scene: str, model: str, start: int) -> str:
    material = f"{scene}|{model}|{int(start)}|{int(start) + WINDOW_SECONDS}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def expected_windows(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for video in manifest.itertuples(index=False):
        for start in WINDOWS:
            rows.append({
                "window_id": window_id(str(video.scene), str(video.model), start),
                "scene": str(video.scene), "model": str(video.model),
                "window_start_s": start, "window_end_s": start + WINDOW_SECONDS,
            })
    return pd.DataFrame(rows)


def frame_indices(context: int, fps: float, start: int) -> tuple[list[int], list[str]]:
    first = context + int(round(start * fps))
    last = context + int(round((start + WINDOW_SECONDS) * fps)) - 1
    prior_first = max(0, first - max(1, int(round(fps))))
    prior_last = first - 1
    prior = np.linspace(prior_first, prior_last, 4).round().astype(int).tolist()
    current = np.linspace(first, last, 16).round().astype(int).tolist()
    labels = [f"BEFORE {index - first:+d}f" for index in prior]
    labels.extend([
        f"WINDOW {start + (index - first) / fps:.2f}s" for index in current
    ])
    return prior + current, labels


def read_frames(path: Path, indices: list[int]) -> list[np.ndarray]:
    wanted = sorted(set(indices))
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise TriageError(f"cannot open video: {path}")
    found: dict[int, np.ndarray] = {}
    cursor = 0
    for index in range(wanted[-1] + 1):
        ok, frame = capture.read()
        if not ok:
            break
        if index == wanted[cursor]:
            found[index] = frame
            cursor += 1
            if cursor == len(wanted):
                break
    capture.release()
    if set(found) != set(wanted):
        raise TriageError(f"missing requested frames from {path}")
    return [found[index] for index in indices]


def labelled_images(frames: list[np.ndarray], labels: list[str]) -> list[Image.Image]:
    answer = []
    for frame, label in zip(frames, labels):
        image = frame.copy()
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 28), (12, 12, 12), -1)
        cv2.putText(image, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)
        answer.append(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    return answer


def render_evidence(images: list[Image.Image], output: Path) -> None:
    cells = []
    for image in images:
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        cells.append(cv2.resize(bgr, (288, 166), interpolation=cv2.INTER_AREA))
    rows = [np.concatenate(cells[index:index + 5], axis=1)
            for index in range(0, len(cells), 5)]
    if len(cells) % 5:
        pad = 5 - len(cells) % 5
        rows[-1] = np.concatenate(
            [rows[-1]] + [np.zeros_like(cells[0]) for _ in range(pad)], axis=1,
        )
    sheet = np.concatenate(rows, axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise TriageError(f"failed to write evidence: {output}")


class Judge:
    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor
        from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda",
        ).eval()
        tokenizer = self.processor.tokenizer
        yes = tokenizer.encode("Yes", add_special_tokens=False)
        no = tokenizer.encode("No", add_special_tokens=False)
        if len(yes) != 1 or len(no) != 1:
            raise TriageError("Yes/No are not single tokens for the loaded tokenizer")
        self.yes_id, self.no_id = yes[0], no[0]

    def score(self, images: list[Image.Image]) -> float:
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": PROMPT})
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True, tokenize=False,
        ) + '{"answer": "'
        inputs = self.processor(text=[prompt], images=images,
                                return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1]
            ids = self.torch.tensor([self.yes_id, self.no_id], device=logits.device)
            return float(self.torch.softmax(logits[ids], dim=0)[0])


def score(args: argparse.Namespace) -> None:
    if not 0 <= args.shard_index < args.shard_count:
        raise TriageError("invalid shard index/count")
    if not 0.0 < args.queue_threshold < 1.0:
        raise TriageError("queue threshold must lie strictly between zero and one")
    manifest = manifest_table(args.manifest)
    work = manifest.iloc[args.shard_index::args.shard_count]
    expected = expected_windows(work)
    expected_ids = expected.window_id.tolist()
    rows: list[dict[str, Any]] = []
    if args.output.is_file() and args.output.stat().st_size:
        previous = pd.read_csv(args.output, keep_default_na=False)
        if tuple(previous.columns) != SCORE_COLUMNS:
            raise TriageError(f"incompatible prior output: {args.output}")
        ids = previous.window_id.astype(str).tolist()
        if ids != expected_ids[:len(ids)] or len(ids) % len(WINDOWS):
            raise TriageError("prior output is not a whole-video prefix of this shard")
        prompt_sha = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
        if (set(previous.prompt_sha256.astype(str)) != {prompt_sha} or
                set(previous.model_id.astype(str)) != {MODEL_ID} or
                set(previous.profile.astype(str)) != {PROFILE} or
                not np.allclose(pd.to_numeric(previous.queue_threshold),
                                args.queue_threshold, rtol=0, atol=1e-12)):
            raise TriageError("prior output uses a different prompt/model/profile/threshold")
        rows = previous.to_dict("records")

    prompt_sha = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    judge = Judge()
    completed_videos = len(rows) // len(WINDOWS)
    for video in work.iloc[completed_videos:].itertuples(index=False):
        path = Path(str(video.path)).resolve()
        if not path.is_file():
            raise TriageError(f"missing video: {path}")
        digest = sha256_file(path)
        specs = []
        for start in WINDOWS:
            indices, labels = frame_indices(
                int(video.context_frames), float(video.fps), start,
            )
            if max(indices) >= int(video.decoded_frames):
                raise TriageError(f"window exceeds decoded video: {video.scene}/{video.model}")
            specs.append((start, indices, labels))
        unique_indices = sorted({index for _, indices, _ in specs for index in indices})
        decoded = read_frames(path, unique_indices)
        frame_map = dict(zip(unique_indices, decoded))
        video_rows = []
        for start, indices, labels in specs:
            images = labelled_images([frame_map[index] for index in indices], labels)
            probability = judge.score(images)
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise TriageError("Qwen returned an invalid probability")
            queued = probability >= args.queue_threshold
            identifier = window_id(str(video.scene), str(video.model), start)
            evidence = ""
            evidence_sha = ""
            if queued:
                evidence_path = args.evidence_dir / f"{identifier}.jpg"
                render_evidence(images, evidence_path)
                evidence = str(evidence_path.resolve())
                evidence_sha = sha256_file(evidence_path)
            video_rows.append({
                "window_id": identifier, "scene": str(video.scene),
                "model": str(video.model), "window_start_s": start,
                "window_end_s": start + WINDOW_SECONDS,
                "p_conjuration_vlm": probability,
                "queue_threshold": args.queue_threshold,
                "queue_flag": int(queued), "model_id": MODEL_ID,
                "prompt_sha256": prompt_sha, "video_path": str(path),
                "video_sha256": digest, "evidence_path": evidence,
                "evidence_sha256": evidence_sha, "profile": PROFILE,
            })
        # Publish only whole five-window video groups, so a killed process can
        # always resume from an unambiguous prefix.
        rows.extend(video_rows)
        atomic_csv(pd.DataFrame(rows, columns=SCORE_COLUMNS), args.output)
    if [str(row["window_id"]) for row in rows] != expected_ids:
        raise TriageError("completed shard does not contain its exact window set")
    print(json.dumps({"windows": len(rows), "queued": sum(int(row["queue_flag"])
          for row in rows), "shard_index": args.shard_index}, indent=2))


def immutable_digest(row: Mapping[str, Any]) -> str:
    canonical: dict[str, Any] = {}
    for column in IMMUTABLE_REVIEW_COLUMNS:
        value = row[column]
        if column in {"window_start_s", "window_end_s", "queue_flag"}:
            canonical[column] = int(value)
        elif column in {"p_conjuration_vlm", "queue_threshold"}:
            canonical[column] = float(value)
        else:
            canonical[column] = str(value)
    return hashlib.sha256(json.dumps(canonical, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _preserve_reviews(path: Path, queue: pd.DataFrame) -> pd.DataFrame:
    if not path.is_file():
        return queue
    previous = pd.read_csv(path, keep_default_na=False)
    if tuple(previous.columns) != REVIEW_COLUMNS:
        raise TriageError(f"incompatible prior human review: {path}")
    if previous.window_id.astype(str).tolist() != queue.window_id.astype(str).tolist():
        raise TriageError("refusing to overwrite a changed human-review queue")
    queue = queue.copy()
    for column in REVIEW_COLUMNS[len(SCORE_COLUMNS):]:
        queue[column] = previous[column]
    return queue


def merge(args: argparse.Namespace) -> None:
    manifest = manifest_table(args.manifest)
    expected = expected_windows(manifest)
    paths = sorted(args.shards.glob("shard*.csv"))
    if not paths:
        raise TriageError(f"no score shards found in {args.shards}")
    frames = [pd.read_csv(path, keep_default_na=False) for path in paths]
    if any(tuple(frame.columns) != SCORE_COLUMNS for frame in frames):
        raise TriageError("one or more score shards has an incompatible schema")
    scores = pd.concat(frames, ignore_index=True)
    if scores.window_id.astype(str).duplicated().any():
        raise TriageError("duplicate window IDs across score shards")
    scores = expected.merge(scores, on=["window_id", "scene", "model",
        "window_start_s", "window_end_s"], how="left", validate="one_to_one")
    if scores[list(SCORE_COLUMNS[5:])].isna().any().any():
        raise TriageError("score shards do not cover the exact manifest window grid")
    scores = scores[list(SCORE_COLUMNS)]
    if set(scores.profile.astype(str)) != {PROFILE} or set(scores.model_id.astype(str)) != {MODEL_ID}:
        raise TriageError("score shards use an unexpected profile/model")
    prompt_sha = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    if set(scores.prompt_sha256.astype(str)) != {prompt_sha}:
        raise TriageError("score shards use an unexpected prompt")
    probabilities = pd.to_numeric(scores.p_conjuration_vlm, errors="coerce")
    thresholds = pd.to_numeric(scores.queue_threshold, errors="coerce")
    flags = pd.to_numeric(scores.queue_flag, errors="coerce")
    if (probabilities.isna().any() or not np.isfinite(probabilities).all() or
            ((probabilities < 0) | (probabilities > 1)).any() or
            thresholds.isna().any() or
            not np.allclose(thresholds, DEFAULT_QUEUE_THRESHOLD, rtol=0, atol=1e-12) or
            flags.isna().any() or not flags.isin([0, 1]).all() or
            not flags.astype(int).equals(
                probabilities.ge(thresholds).astype(int))):
        raise TriageError("score shards contain invalid probabilities/queue decisions")
    manifest_paths = manifest.set_index(["scene", "model"], verify_integrity=True).path
    for row in scores.itertuples(index=False):
        expected_path = Path(str(manifest_paths.loc[(row.scene, row.model)])).resolve()
        if Path(str(row.video_path)).resolve() != expected_path:
            raise TriageError(f"score video path differs from manifest: {row.window_id}")
    per_video_hashes = scores.groupby(["scene", "model"]).video_sha256.nunique()
    if (per_video_hashes != 1).any() or not scores.video_sha256.astype(str).str.fullmatch(
            r"[0-9a-f]{64}").all():
        raise TriageError("score shards contain inconsistent/invalid video hashes")
    queue = scores[pd.to_numeric(scores.queue_flag, errors="raise").eq(1)].copy()
    for row in queue.itertuples(index=False):
        evidence = Path(str(row.evidence_path))
        if (not evidence.is_file() or sha256_file(evidence) != str(row.evidence_sha256)):
            raise TriageError(f"missing/changed queued evidence: {row.window_id}")
    negatives = scores[~pd.to_numeric(scores.queue_flag).eq(1)]
    if (negatives.evidence_path.astype(str).str.strip().ne("").any() or
            negatives.evidence_sha256.astype(str).str.strip().ne("").any()):
        raise TriageError("non-queued windows unexpectedly contain review evidence")
    queue["adjudication"] = ""
    queue["human_or_hand_involved"] = ""
    queue["birth_time_s"] = ""
    queue["reason"] = ""
    args.output.mkdir(parents=True, exist_ok=True)
    scores_path = args.output / "full_window_scores.csv"
    review_path = args.output / "human_hand_adjudication.csv"
    queue = _preserve_reviews(review_path, queue)
    atomic_csv(scores, scores_path)
    atomic_csv(queue[list(REVIEW_COLUMNS)], review_path)
    sidecar = {
        "schema_version": 1, "profile": PROFILE,
        "manifest_sha256": sha256_file(args.manifest.resolve()),
        "score_rows": len(scores), "score_sha256": sha256_file(scores_path),
        "queue_rows": len(queue), "queue_ids": queue.window_id.astype(str).tolist(),
        "immutable_queue_sha256": {
            str(row["window_id"]): immutable_digest(row)
            for row in queue.to_dict("records")
        },
    }
    atomic_text(args.output / "merge.json",
                json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"windows": len(scores), "queued": len(queue)}, indent=2))


def finalize(args: argparse.Namespace) -> None:
    manifest = manifest_table(args.manifest)
    expected = expected_windows(manifest)
    try:
        sidecar = json.loads(args.sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TriageError(f"cannot read merge sidecar: {exc}") from exc
    if (sidecar.get("profile") != PROFILE or
            sidecar.get("manifest_sha256") != sha256_file(args.manifest.resolve())):
        raise TriageError("merge sidecar does not match manifest/profile")
    if (not args.scores.is_file() or
            sha256_file(args.scores) != sidecar.get("score_sha256")):
        raise TriageError("full-window scores changed after merge")
    scores = pd.read_csv(args.scores, keep_default_na=False)
    if tuple(scores.columns) != SCORE_COLUMNS or len(scores) != len(expected):
        raise TriageError("full-window score grid has wrong schema/size")
    review = pd.read_csv(args.adjudication, keep_default_na=False)
    if tuple(review.columns) != REVIEW_COLUMNS:
        raise TriageError("human/hand adjudication has wrong schema")
    ids = review.window_id.astype(str).tolist()
    if ids != sidecar.get("queue_ids") or len(ids) != int(sidecar.get("queue_rows", -1)):
        raise TriageError("human/hand review queue changed after merge")
    expected_digests = sidecar.get("immutable_queue_sha256", {})
    for row in review.to_dict("records"):
        if immutable_digest(row) != expected_digests.get(str(row["window_id"])):
            raise TriageError(f"immutable queued evidence changed: {row['window_id']}")
    verdict = pd.to_numeric(review.adjudication, errors="coerce")
    involvement = pd.to_numeric(review.human_or_hand_involved, errors="coerce")
    reasons = review.reason.astype(str).str.strip()
    bad = verdict.isna() | ~verdict.isin([0, 1]) | involvement.isna() | ~involvement.isin([0, 1]) | reasons.eq("")
    if bad.any():
        raise TriageError("every queued window needs adjudication 0/1, "
                          "human_or_hand_involved 0/1, and a reason; bad=" +
                          repr(review.loc[bad, "window_id"].astype(str).tolist()[:8]))
    birth = pd.to_numeric(review.birth_time_s, errors="coerce")
    positive = verdict.eq(1)
    valid_birth = birth.ge(pd.to_numeric(review.window_start_s)) & birth.lt(
        pd.to_numeric(review.window_end_s))
    if (positive & ~valid_birth).any() or (~positive & birth.notna()).any():
        raise TriageError("accepted rows need an in-window birth_time_s; rejected rows must leave it blank")
    review = review.copy()
    review["adjudication"] = verdict.astype(int)
    review["human_or_hand_involved"] = involvement.astype(int)
    review["birth_time_s"] = birth
    accepted = review[review.adjudication.eq(1)].copy()
    accepted_map = accepted.set_index("window_id")
    windows = scores.copy()
    windows["conjuration_flag"] = windows.window_id.map(
        accepted_map.adjudication if len(accepted_map) else {}, na_action=None,
    ).fillna(0).astype(int)
    windows["human_or_hand_involved"] = windows.window_id.map(
        accepted_map.human_or_hand_involved if len(accepted_map) else {},
        na_action=None,
    ).fillna(0).astype(int)
    events = accepted[["scene", "model", "birth_time_s",
                       "human_or_hand_involved", "window_id"]].rename(
        columns={"birth_time_s": "time_s"})
    events.insert(3, "conjuration_flag", 1)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_csv(windows, args.output / "human_hand_windows.csv")
    atomic_csv(review, args.output / "human_hand_adjudication.csv")
    atomic_csv(events, args.output / "human_hand_events_adjudicated.csv")
    summary = {
        "schema_version": 1, "profile": PROFILE, "status": "pass",
        "windows": len(windows), "queued": len(review),
        "accepted": int(review.adjudication.sum()),
        "accepted_human_or_hand": int((accepted.human_or_hand_involved == 1).sum()),
        "manifest_sha256": sha256_file(args.manifest.resolve()),
        "scores_sha256": sha256_file(args.scores),
    }
    atomic_text(args.output / "summary.json",
                json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--manifest", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--evidence-dir", type=Path, required=True)
    score_parser.add_argument("--shard-index", type=int, required=True)
    score_parser.add_argument("--shard-count", type=int, required=True)
    score_parser.add_argument("--queue-threshold", type=float,
                              default=DEFAULT_QUEUE_THRESHOLD)
    score_parser.set_defaults(func=score)
    merge_parser = commands.add_parser("merge")
    merge_parser.add_argument("--manifest", type=Path, required=True)
    merge_parser.add_argument("--shards", type=Path, required=True)
    merge_parser.add_argument("--output", type=Path, required=True)
    merge_parser.set_defaults(func=merge)
    final_parser = commands.add_parser("finalize")
    final_parser.add_argument("--manifest", type=Path, required=True)
    final_parser.add_argument("--scores", type=Path, required=True)
    final_parser.add_argument("--adjudication", type=Path, required=True)
    final_parser.add_argument("--sidecar", type=Path, required=True)
    final_parser.add_argument("--output", type=Path, required=True)
    final_parser.set_defaults(func=finalize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
