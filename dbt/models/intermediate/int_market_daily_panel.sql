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
        ) as raw_us_10y_yield,
        coalesce(
            max(case when series_id = 'US_3M_FRED' then close_value end),
            max(case when series_id = 'US_3M_YF' then close_value end)
        ) as raw_us_3m_yield,
        max(case when series_id = 'US_10Y_BREAKEVEN' then close_value end) as raw_us_10y_breakeven
    from {{ ref('stg_market_series') }}
    group by obs_date
),

common_start as (
    select max(first_obs_date) as panel_start_date
    from (
        select series_id, min(obs_date) as first_obs_date
        from {{ ref('stg_market_series') }}
        where series_id in ('USD_AED', 'EUR_USD', 'GBP_USD', 'BRENT_OIL', 'GOLD', 'US_10Y_YF', 'US_3M_YF')
        group by series_id
    ) s
),

joined as (
    select
        c.date_key,
        c.full_date,
        c.is_business_day,
        p.raw_usd_aed,
        p.raw_eur_usd,
        p.raw_gbp_usd,
        p.raw_brent_oil,
        p.raw_wti_oil,
        p.raw_gold_usd,
        p.raw_us_10y_yield,
        p.raw_us_3m_yield,
        p.raw_us_10y_breakeven
    from {{ ref('int_calendar_spine') }} c
    left join pivoted p
        on c.full_date = p.obs_date
    cross join common_start cs
    where c.full_date >= cs.panel_start_date
),

-- Group monotonic non-null observation counts so FIRST_VALUE performs strictly causal LOCF
-- identically across both DuckDB and PostgreSQL without relying on vendor IGNORE NULLS syntax.
fill_groups as (
    select
        *,
        count(raw_usd_aed) over (order by full_date rows between unbounded preceding and current row) as g_usd_aed,
        count(raw_eur_usd) over (order by full_date rows between unbounded preceding and current row) as g_eur_usd,
        count(raw_gbp_usd) over (order by full_date rows between unbounded preceding and current row) as g_gbp_usd,
        count(raw_brent_oil) over (order by full_date rows between unbounded preceding and current row) as g_brent,
        count(raw_wti_oil) over (order by full_date rows between unbounded preceding and current row) as g_wti,
        count(raw_gold_usd) over (order by full_date rows between unbounded preceding and current row) as g_gold,
        count(raw_us_10y_yield) over (order by full_date rows between unbounded preceding and current row) as g_10y,
        count(raw_us_3m_yield) over (order by full_date rows between unbounded preceding and current row) as g_3m,
        count(raw_us_10y_breakeven) over (order by full_date rows between unbounded preceding and current row) as g_bei
    from joined
)

select
    date_key,
    full_date,
    is_business_day,
    first_value(raw_usd_aed) over (partition by g_usd_aed order by full_date) as usd_aed,
    first_value(raw_eur_usd) over (partition by g_eur_usd order by full_date) as eur_usd,
    first_value(raw_gbp_usd) over (partition by g_gbp_usd order by full_date) as gbp_usd,
    first_value(raw_brent_oil) over (partition by g_brent order by full_date) as brent_oil,
    first_value(raw_wti_oil) over (partition by g_wti order by full_date) as wti_oil,
    first_value(raw_gold_usd) over (partition by g_gold order by full_date) as gold_usd,
    first_value(raw_us_10y_yield) over (partition by g_10y order by full_date) as us_10y_yield,
    first_value(raw_us_3m_yield) over (partition by g_3m order by full_date) as us_3m_yield,
    coalesce(
        first_value(raw_us_10y_breakeven) over (partition by g_bei order by full_date),
        first_value(raw_us_10y_yield) over (partition by g_10y order by full_date) - 1.8
    ) as us_10y_breakeven
from fill_groups
order by full_date
