from __future__ import annotations

import numpy as np

from treasury_risk.config import load_config
from treasury_risk.db import connect_warehouse
from treasury_risk.simulation.monte_carlo import apply_correlation_stress, ensure_psd_correlation


def test_psd_correlation_projection_fixes_indefinite_matrix() -> None:
    indefinite = np.array(
        [
            [1.0, 0.95, 0.95],
            [0.95, 1.0, -0.85],
            [0.95, -0.85, 1.0],
        ]
    )
    assert np.min(np.linalg.eigvalsh(indefinite)) < 0.0

    psd = ensure_psd_correlation(indefinite)
    assert np.allclose(psd, psd.T)
    assert np.allclose(np.diag(psd), 1.0)
    assert np.min(np.linalg.eigvalsh(psd)) > 0.0


def test_correlation_stress_remains_valid_psd() -> None:
    base = np.array([[1.0, 0.4, -0.2], [0.4, 1.0, 0.1], [-0.2, 0.1, 1.0]])
    stressed = apply_correlation_stress(base, corr_stress=0.40)
    assert np.allclose(np.diag(stressed), 1.0)
    assert np.min(np.linalg.eigvalsh(stressed)) > 0.0


def test_warehouse_mc_var_cvar_monotonicity() -> None:
    cfg = load_config()
    with connect_warehouse(cfg, read_only=True) as wh:
        mc = wh.query_df("SELECT * FROM quant.mc_risk_summary")

    assert len(mc) == 10
    assert (mc["n_paths"] == 10_000).all()

    # Coherent risk measure monotonicity: CVaR_99 >= VaR_99 >= VaR_95 and CVaR >= VaR at same alpha.
    assert (mc["var_99_shortfall_usd"] >= mc["var_95_shortfall_usd"]).all()
    assert (mc["cvar_95_shortfall_usd"] >= mc["var_95_shortfall_usd"]).all()
    assert (mc["cvar_99_shortfall_usd"] >= mc["var_99_shortfall_usd"]).all()
    assert (mc["cvar_99_shortfall_usd"] >= mc["cvar_95_shortfall_usd"]).all()

    for horizon in (30, 90):
        sub = mc[mc["horizon_days"] == horizon].set_index("scenario_id")
        base_cvar99 = float(sub.loc["BASE_CASE", "cvar_99_shortfall_usd"])
        for stressed_id in ("RATE_SHOCK_200BPS", "OIL_SHOCK_40PCT", "STAGFLATION_JOINT", "GCC_FX_TAIL"):
            assert float(sub.loc[stressed_id, "cvar_99_shortfall_usd"]) > base_cvar99
            assert float(sub.loc[stressed_id, "expected_cf_usd"]) < float(
                sub.loc["BASE_CASE", "expected_cf_usd"]
            )
