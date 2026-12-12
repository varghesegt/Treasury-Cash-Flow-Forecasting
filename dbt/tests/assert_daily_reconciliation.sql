-- Exact accounting reconciliation between transaction-grain fact and daily summary mart.
with tx_total as (
    select sum(signed_amount_usd) as total_tx_usd
    from {{ ref('fct_cashflow_transactions') }}
),

summary_total as (
    select sum(net_cashflow_usd) as total_summary_usd
    from {{ ref('fct_treasury_daily_summary') }}
)

select
    tx_total.total_tx_usd,
    summary_total.total_summary_usd,
    abs(tx_total.total_tx_usd - summary_total.total_summary_usd) as abs_diff_usd
from tx_total
cross join summary_total
where abs(tx_total.total_tx_usd - summary_total.total_summary_usd) > 0.01
