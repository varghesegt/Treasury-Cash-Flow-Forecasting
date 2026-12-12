-- Fails if FX spot rates, Brent, or Gold violate strict positivity or USD/AED leaves peg band.
select
    full_date,
    usd_aed,
    eur_usd,
    gbp_usd,
    brent_oil,
    gold_usd
from {{ ref('fct_market_daily') }}
where
    usd_aed < 3.50
    or usd_aed > 3.85
    or eur_usd <= 0.0
    or gbp_usd <= 0.0
    or brent_oil <= 0.0
    or gold_usd <= 0.0
