with ledger_bounds as (
    select
        min(settlement_date) as min_settle_date,
        max(settlement_date) as max_settle_date
    from {{ ref('fct_cashflow_transactions') }}
),

daily_cash as (
    select
        date_key,
        count(*) as txn_count,
        coalesce(sum(case when signed_amount_usd > 0 then signed_amount_usd else 0.0 end), 0.0) as inflow_usd,
        coalesce(sum(case when signed_amount_usd < 0 then -signed_amount_usd else 0.0 end), 0.0) as outflow_usd,
        coalesce(sum(signed_amount_usd), 0.0) as net_cashflow_usd,
        coalesce(sum(signed_amount_aed), 0.0) as net_cashflow_aed,
        coalesce(sum(case when currency_code = 'USD' then signed_amount_ccy else 0.0 end), 0.0) as usd_net_ccy,
        coalesce(sum(case when currency_code = 'AED' then signed_amount_ccy else 0.0 end), 0.0) as aed_net_ccy,
        coalesce(sum(case when currency_code = 'EUR' then signed_amount_ccy else 0.0 end), 0.0) as eur_net_ccy,
        coalesce(sum(case when currency_code = 'GBP' then signed_amount_ccy else 0.0 end), 0.0) as gbp_net_ccy,
        coalesce(sum(case when category = 'ENERGY_FREIGHT' then -signed_amount_usd else 0.0 end), 0.0) as energy_freight_usd,
        coalesce(sum(case when category = 'DEBT_SERVICE' then -signed_amount_usd else 0.0 end), 0.0) as debt_service_usd,
        coalesce(sum(case when category = 'PAYROLL' then -signed_amount_usd else 0.0 end), 0.0) as payroll_usd
    from {{ ref('fct_cashflow_transactions') }}
    group by date_key
)

select
    d.date_key,
    d.full_date,
    d.day_of_week,
    d.is_month_end_bday,
    d.is_quarter_end_bday,
    d.is_payroll_window,
    coalesce(dc.txn_count, 0) as txn_count,
    coalesce(dc.inflow_usd, 0.0) as inflow_usd,
    coalesce(dc.outflow_usd, 0.0) as outflow_usd,
    coalesce(dc.net_cashflow_usd, 0.0) as net_cashflow_usd,
    coalesce(dc.net_cashflow_aed, 0.0) as net_cashflow_aed,
    coalesce(dc.usd_net_ccy, 0.0) as usd_net_ccy,
    coalesce(dc.aed_net_ccy, 0.0) as aed_net_ccy,
    coalesce(dc.eur_net_ccy, 0.0) as eur_net_ccy,
    coalesce(dc.gbp_net_ccy, 0.0) as gbp_net_ccy,
    coalesce(dc.energy_freight_usd, 0.0) as energy_freight_usd,
    coalesce(dc.debt_service_usd, 0.0) as debt_service_usd,
    coalesce(dc.payroll_usd, 0.0) as payroll_usd,
    m.usd_aed,
    m.eur_usd,
    m.gbp_usd,
    m.brent_oil,
    m.gold_usd,
    m.us_10y_yield,
    m.us_3m_yield,
    m.term_spread_10y_3m,
    m.ret_eur_usd,
    m.ret_gbp_usd,
    m.ret_brent_oil,
    m.d_us_10y_bps,
    m.d_us_3m_bps
from {{ ref('dim_date') }} d
inner join {{ ref('fct_market_daily') }} m
    on d.date_key = m.date_key
cross join ledger_bounds lb
left join daily_cash dc
    on d.date_key = dc.date_key
where d.full_date between lb.min_settle_date and lb.max_settle_date
order by d.full_date
