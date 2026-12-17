with fx_converted as (
    select
        c.txn_id,
        m.date_key,
        ccy.currency_key,
        cp.counterparty_key,
        c.posting_date,
        c.due_date,
        c.settlement_date,
        c.entity_code,
        c.flow_type,
        c.category,
        c.currency_code,
        c.amount_ccy,
        c.signed_amount_ccy,
        -- AED is quoted per USD (~3.6725) so divide, whereas EUR/GBP are USD per unit so multiply
        case
            when ccy.quote_convention = 'IDENTITY' then 1.0
            when ccy.quote_convention = 'PER_USD' then 1.0 / m.usd_aed
            when c.currency_code = 'EUR' then m.eur_usd
            when c.currency_code = 'GBP' then m.gbp_usd
        end as fx_rate_to_usd,
        m.usd_aed as usd_aed_rate,
        c.payment_terms_days,
        c.settlement_lag_days,
        c.is_floating_rate
    from {{ ref('stg_cashflows') }} c
    inner join {{ ref('fct_market_daily') }} m
        on c.settlement_date = m.full_date
    inner join {{ ref('dim_currency') }} ccy
        on c.currency_code = ccy.currency_code
    inner join {{ ref('dim_counterparty') }} cp
        on c.counterparty_id = cp.counterparty_id
)

select
    md5(txn_id) as cashflow_key,
    date_key,
    currency_key,
    counterparty_key,
    txn_id,
    posting_date,
    due_date,
    settlement_date,
    entity_code,
    flow_type,
    category,
    currency_code,
    amount_ccy,
    signed_amount_ccy,
    fx_rate_to_usd,
    usd_aed_rate,
    signed_amount_ccy * fx_rate_to_usd as signed_amount_usd,
    (signed_amount_ccy * fx_rate_to_usd) * usd_aed_rate as signed_amount_aed,
    payment_terms_days,
    settlement_lag_days,
    is_floating_rate
from fx_converted
