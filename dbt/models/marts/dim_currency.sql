select
    {{ surrogate_key(['currency_code']) }} as currency_key,
    currency_code,
    currency_name,
    fx_regime,
    quote_convention,
    cast(peg_to_usd as boolean) as peg_to_usd,
    cast(peg_rate as double precision) as peg_rate
from {{ ref('dim_currency_seed') }}
