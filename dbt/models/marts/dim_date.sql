select
    date_key,
    full_date,
    year,
    quarter,
    month,
    case month
        when 1 then 'Jan' when 2 then 'Feb' when 3 then 'Mar'
        when 4 then 'Apr' when 5 then 'May' when 6 then 'Jun'
        when 7 then 'Jul' when 8 then 'Aug' when 9 then 'Sep'
        when 10 then 'Oct' when 11 then 'Nov' when 12 then 'Dec'
    end as month_name,
    week_of_year,
    day_of_month,
    day_of_week,
    case day_of_week
        when 0 then 'Sun' when 1 then 'Mon' when 2 then 'Tue'
        when 3 then 'Wed' when 4 then 'Thu' when 5 then 'Fri'
        when 6 then 'Sat'
    end as day_name,
    is_weekend,
    is_business_day,
    is_month_end_bday,
    is_quarter_end_bday,
    is_payroll_window
from {{ ref('int_calendar_spine') }}
order by full_date
