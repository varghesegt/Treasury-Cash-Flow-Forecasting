with pivoted as (
    select
        obs_date,
        max(case when series_id = 'USD_AED' then close_value end) as raw_usd_aed,
        max(case when series_id = 'EUR_USD' then close_value end) as raw_eur_usd,
        max(case when series_id = 'GBP_USD' then close_value end) as raw_gbp_usd,
        max(case when series_id = 'BRENT_OIL' then close_value end) as raw_brent_oil,
        max(case when series_id = 'WTI_OIL' then close_value end) as raw_wti_oil,
        max(case when series_id = 'GOLD' then close_value end) as raw_gold_usd,
        coalesce(
            max(case when series_id = 'US_10Y_FRED' then close_value end),
            max(case when series_id = 'US_10Y_YF' then close_value end)
        ) as raw_us_10y,
        coalesce(
            max(case when series_id = 'US_3M_FRED' then close_value end),
            max(case when series_id = 'US_3M_YF' then close_value end)
        ) as raw_us_3m,
        max(case when series_id = 'US_10Y_BREAKEVEN' then close_value end) as raw_us_breakeven
    from {{ ref('stg_market_data') }}
    group by obs_date
),

-- Start from the first date where all core series have started trading (2020-01-02)
panel_start as (
    select max(first_dt) as start_date
    from (
        select series_id, min(obs_date) as first_dt
        from {{ ref('stg_market_data') }}
        where series_id in ('USD_AED', 'EUR_USD', 'GBP_USD', 'BRENT_OIL', 'GOLD', 'US_10Y_YF', 'US_3M_YF')
        group by series_id
    ) s
),

joined as (
    select
        d.date_key,
        d.full_date,
        p.raw_usd_aed,
        p.raw_eur_usd,
        p.raw_gbp_usd,
        p.raw_brent_oil,
        p.raw_wti_oil,
        p.raw_gold_usd,
        p.raw_us_10y,
        p.raw_us_3m,
        p.raw_us_breakeven
    from {{ ref('dim_date') }} d
    left join pivoted p
        on d.full_date = p.obs_date
    cross join panel_start ps
    where d.is_business_day
      and d.full_date >= ps.start_date
),

-- Carry the previous trading day's close across market holidays without looking ahead
filled as (
    select
        date_key,
        full_date,
        coalesce(raw_usd_aed, lag(raw_usd_aed, 1) over (order by full_date), lag(raw_usd_aed, 2) over (order by full_date), lag(raw_usd_aed, 3) over (order by full_date)) as usd_aed,
        coalesce(raw_eur_usd, lag(raw_eur_usd, 1) over (order by full_date), lag(raw_eur_usd, 2) over (order by full_date), lag(raw_eur_usd, 3) over (order by full_date)) as eur_usd,
        coalesce(raw_gbp_usd, lag(raw_gbp_usd, 1) over (order by full_date), lag(raw_gbp_usd, 2) over (order by full_date), lag(raw_gbp_usd, 3) over (order by full_date)) as gbp_usd,
        coalesce(raw_brent_oil, lag(raw_brent_oil, 1) over (order by full_date), lag(raw_brent_oil, 2) over (order by full_date), lag(raw_brent_oil, 3) over (order by full_date)) as brent_oil,
        coalesce(raw_wti_oil, lag(raw_wti_oil, 1) over (order by full_date), lag(raw_wti_oil, 2) over (order by full_date), lag(raw_wti_oil, 3) over (order by full_date)) as wti_oil,
        coalesce(raw_gold_usd, lag(raw_gold_usd, 1) over (order by full_date), lag(raw_gold_usd, 2) over (order by full_date), lag(raw_gold_usd, 3) over (order by full_date)) as gold_usd,
        coalesce(raw_us_10y, lag(raw_us_10y, 1) over (order by full_date), lag(raw_us_10y, 2) over (order by full_date), lag(raw_us_10y, 3) over (order by full_date)) as us_10y_yield,
        coalesce(raw_us_3m, lag(raw_us_3m, 1) over (order by full_date), lag(raw_us_3m, 2) over (order by full_date), lag(raw_us_3m, 3) over (order by full_date)) as us_3m_yield,
        coalesce(
            raw_us_breakeven,
            lag(raw_us_breakeven, 1) over (order by full_date),
            lag(raw_us_breakeven, 2) over (order by full_date),
            lag(raw_us_breakeven, 3) over (order by full_date),
            coalesce(raw_us_10y, lag(raw_us_10y, 1) over (order by full_date)) - 1.8
        ) as us_10y_breakeven
    from joined
),

returns as (
    select
        *,
        ln(eur_usd / nullif(lag(eur_usd) over (order by full_date), 0.0)) as ret_eur_usd,
        ln(gbp_usd / nullif(lag(gbp_usd) over (order by full_date), 0.0)) as ret_gbp_usd,
        ln(brent_oil / nullif(lag(brent_oil) over (order by full_date), 0.0)) as ret_brent_oil,
        ln(gold_usd / nullif(lag(gold_usd) over (order by full_date), 0.0)) as ret_gold_usd,
        (us_10y_yield - lag(us_10y_yield) over (order by full_date)) * 100.0 as d_us_10y_bps,
        (us_3m_yield - lag(us_3m_yield) over (order by full_date)) * 100.0 as d_us_3m_bps
    from filled
)

select
    md5(cast(full_date as varchar)) as market_key,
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
    (us_10y_yield - us_3m_yield) as term_spread_10y_3m,
    ret_eur_usd,
    ret_gbp_usd,
    ret_brent_oil,
    ret_gold_usd,
    d_us_10y_bps,
    d_us_3m_bps,
    stddev_samp(ret_eur_usd) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as vol_20d_eur_usd,
    stddev_samp(ret_gbp_usd) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as vol_20d_gbp_usd,
    stddev_samp(ret_brent_oil) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as vol_20d_brent_oil,
    stddev_samp(ret_gold_usd) over (order by full_date rows between 19 preceding and current row) * sqrt(252.0) as vol_20d_gold_usd
from returns
order by full_date
