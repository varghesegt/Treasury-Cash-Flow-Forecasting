select
    {{ surrogate_key(['scenario_id']) }} as scenario_key,
    scenario_id,
    scenario_name,
    cast(rate_shock_bps as double precision) as rate_shock_bps,
    cast(oil_shock_pct as double precision) as oil_shock_pct,
    cast(fx_shock_pct as double precision) as fx_shock_pct,
    cast(usd_aed_depeg_pct as double precision) as usd_aed_depeg_pct,
    cast(vol_multiplier as double precision) as vol_multiplier,
    cast(corr_stress as double precision) as corr_stress,
    description
from {{ ref('dim_scenario_seed') }}
