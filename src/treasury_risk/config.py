from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline.yaml"


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    scenario_name: str
    rate_shock_bps: float
    oil_shock_pct: float
    fx_shock_pct: float
    usd_aed_depeg_pct: float
    vol_multiplier: float
    corr_stress: float
    description: str


@dataclass(frozen=True)
class PipelineConfig:
    root_dir: Path
    reporting_currency: str
    local_currency: str
    seed: int
    default_backend: str
    duckdb_path: Path
    postgres_dsn_env: str
    market_start_date: str
    yfinance_tickers: dict[str, dict[str, str]]
    fred_series: dict[str, dict[str, str]]
    ledger_start_date: str
    revolving_facility_usd: float
    credit_spread_bps: float
    peg_usd_aed: float
    horizons_business_days: list[int]
    walk_forward_min_train: int
    walk_forward_step: int
    sarimax_order: tuple[int, int, int]
    sarimax_seasonal_order: tuple[int, int, int, int]
    garch_p: int
    garch_q: int
    garch_dist: str
    garch_risk_factors: list[str]
    mc_n_paths: int
    mc_antithetic: bool
    mc_confidence_levels: list[float]
    scenarios: list[ScenarioSpec]

    @property
    def raw_data_dir(self) -> Path:
        return self.root_dir / "data" / "raw"

    @property
    def outputs_dir(self) -> Path:
        return self.root_dir / "data" / "outputs"

    @property
    def dbt_dir(self) -> Path:
        return self.root_dir / "dbt"


def load_config(config_path: Path | None = None) -> PipelineConfig:
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    root = path.resolve().parents[1]
    proj = raw["project"]
    wh = raw["warehouse"]
    mkt = raw["market_data"]
    ledger = raw["corporate_ledger"]
    fc = raw["forecasting"]
    mc = raw["monte_carlo"]

    scenarios = [
        ScenarioSpec(
            scenario_id=s["scenario_id"],
            scenario_name=s["scenario_name"],
            rate_shock_bps=float(s["rate_shock_bps"]),
            oil_shock_pct=float(s["oil_shock_pct"]),
            fx_shock_pct=float(s["fx_shock_pct"]),
            usd_aed_depeg_pct=float(s["usd_aed_depeg_pct"]),
            vol_multiplier=float(s["vol_multiplier"]),
            corr_stress=float(s["corr_stress"]),
            description=s["description"],
        )
        for s in mc["scenarios"]
    ]

    return PipelineConfig(
        root_dir=root,
        reporting_currency=proj["reporting_currency"],
        local_currency=proj["local_currency"],
        seed=int(proj["seed"]),
        default_backend=wh["default_backend"],
        duckdb_path=(root / wh["duckdb_path"]).resolve(),
        postgres_dsn_env=wh["postgres_dsn_env"],
        market_start_date=str(mkt["start_date"]),
        yfinance_tickers=mkt["yfinance_tickers"],
        fred_series=mkt["fred_series"],
        ledger_start_date=str(ledger["ledger_start_date"]),
        revolving_facility_usd=float(ledger["revolving_facility_usd"]),
        credit_spread_bps=float(ledger["credit_spread_bps"]),
        peg_usd_aed=float(ledger["peg_usd_aed"]),
        horizons_business_days=[int(h) for h in fc["horizons_business_days"]],
        walk_forward_min_train=int(fc["walk_forward"]["min_train_days"]),
        walk_forward_step=int(fc["walk_forward"]["step_days"]),
        sarimax_order=tuple(int(x) for x in fc["sarimax"]["order"]),
        sarimax_seasonal_order=tuple(int(x) for x in fc["sarimax"]["seasonal_order"]),
        garch_p=int(fc["garch"]["p"]),
        garch_q=int(fc["garch"]["q"]),
        garch_dist=str(fc["garch"]["dist"]),
        garch_risk_factors=list(fc["garch"]["risk_factors"]),
        mc_n_paths=int(mc["n_paths"]),
        mc_antithetic=bool(mc["antithetic"]),
        mc_confidence_levels=[float(c) for c in mc["confidence_levels"]],
        scenarios=scenarios,
    )
