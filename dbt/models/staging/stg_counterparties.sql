with source as (
    select * from {{ source('raw', 'counterparty_master') }}
)

select
    cast(counterparty_id as varchar) as counterparty_id,
    cast(counterparty_name as varchar) as counterparty_name,
    upper(cast(country_iso3 as varchar)) as country_iso3,
    cast(sector as varchar) as sector,
    cast(credit_rating as varchar) as credit_rating,
    upper(cast(default_currency as varchar)) as default_currency,
    cast(payment_terms_days as integer) as payment_terms_days
from source
