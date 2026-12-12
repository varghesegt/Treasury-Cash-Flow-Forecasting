with bday_panel as (
    select
        date_key,
        full_date,
        usd_aed,
        eur_usd,
        gbp_usd,
        brent_oil,
        wti_oil,
        gold_usd,
        us_10y_yield,
        us_3m_yield,
        us_10y_breakeven,
        (us_10y_yield - us_3m_yield) as term_spread_10y_3m
    from {{ ref('int_market_daily_panel') }}
    where is_business_day
),

returns as (
    select
        *,
        ln(eur_usd / nullif(lag(eur_usd) over (order by full_date), 0.0)) as ret_eur_usd,
        ln(gbp_usd / nullif(lag(gbp_usd) over (order by full_date), 0.0)) as ret_gbp_usd,
        ln(usd_aed / nullif(lag(usd_aed) over (order by full_date), 0.0)) as ret_usd_aed,
        ln(brent_oil / nullif(lag(brent_oil) over (order by full_date), 0.0)) as ret_brent_oil,
        ln(gold_usd / nullif(lag(gold_usd) over (order by full_date), 0.0)) as ret_gold_usd,
        (us_10y_yield - lag(us_10y_yield) over (order by full_date)) * 100.0 as d_us_10y_bps,
        (us_3m_yield - lag(us_3m_yield) over (order by full_date)) * 100.0 as d_us_3m_bps
    from bday_panel
)

select
    {{ surrogate_key(['full_date']) }} as market_key,
    date_key,
    full_date,
    usd_aed,
    eur_usd,
    gbp_usd,
    brent_oil,
    wti_oil,
    gold_usd,
    us_10y_yield,
    us_3m_yield,
    us_10y_breakeven,
    term_spread_10y_3m,
    ret_eur_usd,
    ret_gbp_usd,
    ret_usd_aed,
    ret_brent_oil,
    ret_gold_usd,
    d_us_10y_bps,
    d_us_3m_bps,
    stddev_samp(ret_eur_usd) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as realized_vol_20d_eur_usd,
    stddev_samp(ret_gbp_usd) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as realized_vol_20d_gbp_usd,
    stddev_samp(ret_brent_oil) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as realized_vol_20d_brent_oil,
    stddev_samp(ret_gold_usd) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as realized_vol_20d_gold_usd
from returns
order by full_date
