select
    md5(scenario_id) as scenario_key,
    scenario_id,
    scenario_name,
    cast(rate_shock_bps as double precision) as rate_shock_bps,
    cast(oil_shock_pct as double precision) as oil_shock_pct,
    cast(fx_shock_pct as double precision) as fx_shock_pct,
    cast(aed_depeg_pct as double precision) as aed_depeg_pct,
    cast(vol_mult as double precision) as vol_mult,
    description
from {{ ref('scenarios') }}
