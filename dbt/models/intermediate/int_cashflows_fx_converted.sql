with ledger as (
    select * from {{ ref('stg_cashflow_ledger') }}
),

mkt as (
    select
        full_date,
        date_key,
        usd_aed,
        eur_usd,
        gbp_usd
    from {{ ref('int_market_daily_panel') }}
),

ccy as (
    select
        currency_code,
        quote_convention
    from {{ ref('dim_currency_seed') }}
)

select
    l.txn_id,
    m.date_key,
    l.posting_date,
    l.due_date,
    l.settlement_date,
    l.entity_code,
    l.counterparty_id,
    l.flow_type,
    l.category,
    l.currency_code,
    l.amount_ccy,
    l.signed_amount_ccy,
    case
        when c.quote_convention = 'IDENTITY' then 1.0
        when c.quote_convention = 'PER_USD' then 1.0 / m.usd_aed
        when l.currency_code = 'EUR' then m.eur_usd
        when l.currency_code = 'GBP' then m.gbp_usd
        else null
    end as fx_rate_to_usd,
    m.usd_aed as usd_aed_rate,
    l.signed_amount_ccy * (
        case
            when c.quote_convention = 'IDENTITY' then 1.0
            when c.quote_convention = 'PER_USD' then 1.0 / m.usd_aed
            when l.currency_code = 'EUR' then m.eur_usd
            when l.currency_code = 'GBP' then m.gbp_usd
            else null
        end
    ) as signed_amount_usd,
    (
        l.signed_amount_ccy * (
            case
                when c.quote_convention = 'IDENTITY' then 1.0
                when c.quote_convention = 'PER_USD' then 1.0 / m.usd_aed
                when l.currency_code = 'EUR' then m.eur_usd
                when l.currency_code = 'GBP' then m.gbp_usd
                else null
            end
        )
    ) * m.usd_aed as signed_amount_aed,
    l.payment_terms_days,
    l.settlement_lag_days,
    l.is_floating_rate
from ledger l
inner join mkt m
    on l.settlement_date = m.full_date
inner join ccy c
    on l.currency_code = c.currency_code
