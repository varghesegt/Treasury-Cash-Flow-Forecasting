select
    {{ surrogate_key(['counterparty_id']) }} as counterparty_key,
    counterparty_id,
    counterparty_name,
    country_iso3,
    sector,
    credit_rating,
    default_currency,
    payment_terms_days
from {{ ref('stg_counterparties') }}
