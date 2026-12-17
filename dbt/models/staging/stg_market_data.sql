with ranked as (
    select
        md5(series_id || '|' || cast(cast(obs_date as date) as varchar)) as market_obs_id,
        cast(series_id as varchar) as series_id,
        cast(source as varchar) as source,
        cast(source_symbol as varchar) as source_symbol,
        cast(asset_class as varchar) as asset_class,
        cast(quote_currency as varchar) as quote_currency,
        cast(obs_date as date) as obs_date,
        cast(close_value as double precision) as close_value,
        cast(ingested_at as timestamp) as ingested_at,
        row_number() over (
            partition by series_id, cast(obs_date as date)
            order by ingested_at desc
        ) as rn
    from {{ source('raw', 'market_series_daily') }}
    where close_value is not null
)

select
    market_obs_id,
    series_id,
    source,
    source_symbol,
    asset_class,
    quote_currency,
    obs_date,
    close_value,
    ingested_at
from ranked
where rn = 1
