#!/usr/bin/env python3
"""Apply the final Panel32 vector-control rule to saved motion vectors."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

try:
    from .panel32_control_rule import ACTIONS, apply_vector_control_rule
except ImportError:
    from panel32_control_rule import ACTIONS, apply_vector_control_rule  # type: ignore


WINDOW_STARTS = (0, 6, 9, 12, 18, 24)


def score(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "scene", "model", "direction", "window_start_s", "window_end_s",
        "video_sha256", "g0", "g1", "magnitude", "cosine",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"raw control table is missing {sorted(missing)}")
    if frame.duplicated(["scene", "model", "window_start_s"]).any():
        raise ValueError("raw control table has duplicate scene/model/window rows")
    if set(frame.window_start_s) != set(WINDOW_STARTS):
        raise ValueError("raw control table does not contain the six producer windows")
    if not frame.direction.astype(str).isin(ACTIONS).all():
        raise ValueError("raw control table contains an unknown action")
    frame = apply_vector_control_rule(frame)
    frame["uid"] = frame.scene.astype(str).str.rsplit("_", n=1).str[0]
    expected = frame.model.nunique() * 32 * len(ACTIONS) * len(WINDOW_STARTS)
    if len(frame) != expected:
        raise ValueError(f"expected {expected} rows, found {len(frame)}")
    return frame.sort_values(
        ["model", "scene", "window_start_s"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.raw_control.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp.{os.getpid()}")
    result.to_csv(temporary, index=False)
    temporary.replace(args.output)
    print({
        "output": str(args.output.resolve()),
        "models": sorted(result.model.unique()),
        "rows": len(result),
        "failures": int(result.control_failure.sum()),
        "control_rule_id": str(result.control_rule_id.iloc[0]),
    })


if __name__ == "__main__":
    main()
