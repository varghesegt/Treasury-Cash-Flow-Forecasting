-- Make sure receivables are positive and payables are negative after FX conversion
select txn_id, flow_type, signed_amount_usd
from {{ ref('fct_cashflows') }}
where
    (flow_type = 'RECEIVABLE' and signed_amount_usd <= 0.0)
    or (flow_type = 'PAYABLE' and signed_amount_usd >= 0.0)
