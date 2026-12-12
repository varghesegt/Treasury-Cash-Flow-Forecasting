select
    {{ surrogate_key(['cf.txn_id']) }} as cashflow_key,
    cf.date_key,
    ccy.currency_key,
    cp.counterparty_key,
    cf.txn_id,
    cf.posting_date,
    cf.due_date,
    cf.settlement_date,
    cf.entity_code,
    cf.flow_type,
    cf.category,
    cf.currency_code,
    cf.amount_ccy,
    cf.signed_amount_ccy,
    cf.fx_rate_to_usd,
    cf.usd_aed_rate,
    cf.signed_amount_usd,
    cf.signed_amount_aed,
    cf.payment_terms_days,
    cf.settlement_lag_days,
    cf.is_floating_rate
from {{ ref('int_cashflows_fx_converted') }} cf
inner join {{ ref('dim_currency') }} ccy
    on cf.currency_code = ccy.currency_code
inner join {{ ref('dim_counterparty') }} cp
    on cf.counterparty_id = cp.counterparty_id
