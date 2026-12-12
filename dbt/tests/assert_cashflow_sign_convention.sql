-- Fails if any receivable is negative or any payable is positive after USD conversion.
select
    txn_id,
    flow_type,
    signed_amount_ccy,
    signed_amount_usd
from {{ ref('fct_cashflow_transactions') }}
where
    (flow_type = 'RECEIVABLE' and signed_amount_usd <= 0.0)
    or (flow_type = 'PAYABLE' and signed_amount_usd >= 0.0)
