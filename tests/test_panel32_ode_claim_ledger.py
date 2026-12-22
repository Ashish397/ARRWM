from __future__ import annotations

from pathlib import Path

import pytest

from grids.eval.panel32_ode_claim_ledger import build_ledger


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "analysis" / "panel32_v3" / "final"


def test_current_final_bundle_reproduces_paper_ode_claims() -> None:
    ledger = build_ledger(
        FINAL / "panel32_final_report.json",
        FINAL / "panel32_ode_observations.csv",
        FINAL / "conjuration_v2_final" / "conjuration_v2_events_adjudicated.csv",
        FINAL / "long_relocation_events_adjudicated.csv",
    )
    kl6 = ledger["models"]["ours_kl4rung"]["endpoints"]["6"]
    kl30 = ledger["models"]["ours_kl4rung"]["endpoints"]["30"]
    mse6 = ledger["models"]["ours_mse4rung"]["endpoints"]["6"]
    minwm30 = ledger["models"]["minwm_ode"]["endpoints"]["30"]
    assert kl6["rates_pct"]["control_directional"] == pytest.approx(5.859375)
    assert kl6["rates_pct"]["relocation"] == pytest.approx(16.6666667)
    assert kl6["cumulative_clean_pct"] == pytest.approx(54.8611111)
    assert mse6["rates_pct"]["style"] == pytest.approx(88.8888889)
    assert kl30["stacked_burden_pct_points"] == pytest.approx(235.1128472)
    # Two accepted 12-second events augment minWM's six six-second events.
    assert minwm30["rates_pct"]["conjuration"] == pytest.approx(8 / 288 * 100)
    assert minwm30["stacked_burden_pct_points"] == pytest.approx(357.9427083)
