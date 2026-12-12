with source as (
    select * from {{ source('raw', 'market_series_daily') }}
),

ranked as (
    select
        {{ surrogate_key(['series_id', 'cast(obs_date as date)']) }} as market_obs_id,
        cast(series_id as varchar) as series_id,
        cast(source as varchar) as source,
        cast(source_symbol as varchar) as source_symbol,
        cast(asset_class as varchar) as asset_class,
        cast(quote_currency as varchar) as quote_currency,
        cast(obs_date as date) as obs_date,
        cast(close_value as double precision) as close_value,
        cast(open_value as double precision) as open_value,
        cast(high_value as double precision) as high_value,
        cast(low_value as double precision) as low_value,
        cast(volume as double precision) as volume,
        cast(ingested_at as timestamp) as ingested_at,
        row_number() over (
            partition by series_id, cast(obs_date as date)
            order by ingested_at desc
        ) as rn
    from source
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
    open_value,
    high_value,
    low_value,
    volume,
    ingested_at
from ranked
where rn = 1
