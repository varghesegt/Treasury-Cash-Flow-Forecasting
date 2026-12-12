with source as (
    select * from {{ source('raw', 'cashflow_ledger') }}
)

select
    cast(txn_id as varchar) as txn_id,
    cast(posting_date as date) as posting_date,
    cast(due_date as date) as due_date,
    cast(settlement_date as date) as settlement_date,
    cast(entity_code as varchar) as entity_code,
    cast(counterparty_id as varchar) as counterparty_id,
    upper(cast(flow_type as varchar)) as flow_type,
    upper(cast(category as varchar)) as category,
    upper(cast(currency as varchar)) as currency_code,
    cast(amount_ccy as double precision) as amount_ccy,
    case
        when upper(cast(flow_type as varchar)) = 'RECEIVABLE' then cast(amount_ccy as double precision)
        when upper(cast(flow_type as varchar)) = 'PAYABLE' then -1.0 * cast(amount_ccy as double precision)
        else null
    end as signed_amount_ccy,
    cast(payment_terms_days as integer) as payment_terms_days,
    {{ date_diff_days('cast(settlement_date as date)', 'cast(due_date as date)') }} as settlement_lag_days,
    cast(is_floating_rate as boolean) as is_floating_rate,
    cast(ingested_at as timestamp) as ingested_at
from source
