with bounds as (
    select
        min(obs_date) as start_date,
        max(obs_date) as end_date
    from {{ ref('stg_market_data') }}
),

dates as (
    select
        cast(d as date) as full_date
    from bounds,
    generate_series(bounds.start_date, bounds.end_date, interval '1 day') as t(d)
),

enriched as (
    select
        cast(extract(year from full_date) as integer) * 10000
            + cast(extract(month from full_date) as integer) * 100
            + cast(extract(day from full_date) as integer) as date_key,
        full_date,
        cast(extract(year from full_date) as integer) as year,
        cast(extract(quarter from full_date) as integer) as quarter,
        cast(extract(month from full_date) as integer) as month,
        cast(extract(day from full_date) as integer) as day_of_month,
        cast(extract(dow from full_date) as integer) as day_of_week,
        cast(extract(year from full_date) as integer) * 100 + cast(extract(month from full_date) as integer) as year_month,
        extract(dow from full_date) not in (0, 6) as is_business_day
    from dates
),

month_flags as (
    select
        *,
        max(case when is_business_day then full_date end) over (partition by year_month) as month_end_bday,
        max(case when is_business_day and day_of_month <= 26 then full_date end) over (
            partition by year_month
        ) as payroll_bday
    from enriched
)

select
    date_key,
    full_date,
    year,
    quarter,
    month,
    day_of_month,
    day_of_week,
    is_business_day,
    (is_business_day and full_date = month_end_bday) as is_month_end_bday,
    (is_business_day and full_date = month_end_bday and month in (3, 6, 9, 12)) as is_quarter_end_bday,
    (is_business_day and full_date = payroll_bday) as is_payroll_window
from month_flags
order by full_date
