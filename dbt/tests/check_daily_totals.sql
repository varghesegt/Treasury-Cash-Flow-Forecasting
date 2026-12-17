-- Make sure transaction-level USD cash flows sum to the exact same total as the daily mart
with tx as (
    select sum(signed_amount_usd) as total_tx
    from {{ ref('fct_cashflows') }}
),
daily as (
    select sum(net_cashflow_usd) as total_daily
    from {{ ref('fct_treasury_daily') }}
)
select
    tx.total_tx,
    daily.total_daily
from tx
cross join daily
where abs(tx.total_tx - daily.total_daily) > 0.01
