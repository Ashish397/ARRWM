#!/usr/bin/env python3
"""Extract the authoritative ODE quantities used by the paper.

The report contains windowed rates and clean fractions, while accepted events
after six seconds live in the adjudication tables.  This utility joins those
sources so prose updates do not accidentally reuse only the six-second onset
table when quoting a later stacked burden.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


MODELS = ("ours_kl4rung", "ours_mse4rung", "minwm_ode")
ENDPOINTS = (6, 12, 18, 24, 30)
WINDOW_METRICS = ("control", "style", "geometry", "hf")


class LedgerError(RuntimeError):
    """The final result bundle is incomplete or internally inconsistent."""


def _unique(items: list[dict[str, Any]], **criteria: Any) -> dict[str, Any]:
    selected = [item for item in items
                if all(item.get(key) == value for key, value in criteria.items())]
    if len(selected) != 1:
        raise LedgerError(f"expected one row for {criteria}, found {len(selected)}")
    return selected[0]


def _rate(report: dict[str, Any], model: str, metric: str,
          endpoint: int, population: str) -> float:
    row = _unique(report["rates"], group="ode", model_id=model, metric=metric,
                  endpoint_s=endpoint, population=population)
    return float(row["equal_dataset_weighted"]["rate_pct"])


def _clean(report: dict[str, Any], model: str, endpoint: int) -> float:
    row = _unique(report["cumulative_clean"], group="ode", model_id=model,
                  endpoint_s=endpoint, population="all_actions")
    return float(row["equal_dataset_weighted"]["rate_pct"])


def _event_keys(frame: pd.DataFrame, model: str, flag: str,
                endpoint: int, *, after_six_only: bool = False) -> set[str]:
    if frame.empty:
        return set()
    required = {"scene", "model", "time_s", flag}
    if not required.issubset(frame.columns):
        raise LedgerError(f"event table lacks columns {sorted(required - set(frame.columns))}")
    times = pd.to_numeric(frame.time_s, errors="coerce")
    flags = pd.to_numeric(frame[flag], errors="coerce")
    if times.isna().any() or flags.isna().any() or not flags.isin([0, 1]).all():
        raise LedgerError(f"invalid {flag} event rows")
    mask = frame.model.eq(model) & flags.eq(1) & times.le(endpoint)
    if after_six_only:
        mask &= times.gt(6)
    return set(frame.loc[mask, "scene"].astype(str))


def build_ledger(report_path: Path, observations_path: Path,
                 conjuration_path: Path, relocation_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "pass":
        raise LedgerError(f"final report status is {report.get('status')!r}, not 'pass'")
    observations = pd.read_csv(observations_path)
    conjunction = pd.read_csv(conjuration_path)
    relocation = pd.read_csv(relocation_path)
    expected = len(MODELS) * 32 * 9 * 22
    ode = observations[observations.model_id.isin(MODELS)].copy()
    if len(ode) != expected:
        raise LedgerError(f"expected {expected} ODE observations, found {len(ode)}")
    if ode.duplicated(["context_id", "action", "model_id", "metric",
                       "window_start_s"]).any():
        raise LedgerError("duplicate ODE observation keys")
    ode["scene"] = ode.context_id.astype(str) + "_" + ode.action.astype(str)

    output: dict[str, Any] = {
        "schema_version": 1,
        "report": str(report_path.resolve()),
        "models": {},
    }
    for model in MODELS:
        base = ode[(ode.model_id == model) & (ode.window_end_s == 6)]
        base_events = {
            metric: set(base[(base.metric == metric) &
                             pd.to_numeric(base.failed).eq(1)].scene.astype(str))
            for metric in ("conjuration", "relocation")
        }
        model_rows: dict[str, Any] = {"endpoints": {}}
        for endpoint in ENDPOINTS:
            conjured = base_events["conjuration"] | _event_keys(
                conjunction, model, "conjuration_flag", endpoint,
            )
            relocated = base_events["relocation"] | _event_keys(
                relocation, model, "relocation_flag", endpoint,
                after_six_only=True,
            )
            rates = {
                "control_directional": _rate(
                    report, model, "control", endpoint, "directional"
                ),
                "style": _rate(report, model, "style", endpoint, "all_actions"),
                "geometry": _rate(report, model, "geometry", endpoint, "all_actions"),
                "hf": _rate(report, model, "hf", endpoint, "all_actions"),
                "conjuration": 100.0 * len(conjured) / 288.0,
                "relocation": 100.0 * len(relocated) / 288.0,
            }
            model_rows["endpoints"][str(endpoint)] = {
                "rates_pct": rates,
                "stacked_burden_pct_points": sum(rates.values()),
                "cumulative_clean_pct": _clean(report, model, endpoint),
            }
        output["models"][model] = model_rows
    return output


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--conjuration-events", type=Path, required=True)
    parser.add_argument("--relocation-events", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = build_ledger(args.report, args.observations,
                           args.conjuration_events, args.relocation_events)
    if args.output:
        _write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
