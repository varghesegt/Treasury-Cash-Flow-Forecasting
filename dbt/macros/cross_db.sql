{% macro surrogate_key(columns) -%}
    md5(
        {%- for col in columns -%}
            coalesce(cast({{ col }} as varchar), '_dbt_null_')
            {%- if not loop.last %} || '|' || {% endif -%}
        {%- endfor -%}
    )
{%- endmacro %}

{% macro to_date_key(date_expr) -%}
    (
        cast(extract(year from {{ date_expr }}) as integer) * 10000
        + cast(extract(month from {{ date_expr }}) as integer) * 100
        + cast(extract(day from {{ date_expr }}) as integer)
    )
{%- endmacro %}

{% macro date_diff_days(later_date, earlier_date) -%}
    cast(({{ later_date }} - {{ earlier_date }}) as integer)
{%- endmacro %}
