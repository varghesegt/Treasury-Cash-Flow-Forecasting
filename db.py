import os
import duckdb
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

import config


def pg_dsn():
    if os.environ.get("TREASURY_PG_DSN"):
        return os.environ["TREASURY_PG_DSN"]
    u = os.environ.get("TREASURY_PG_USER", "treasury")
    p = os.environ.get("TREASURY_PG_PASSWORD", "treasury_dev_pass")
    h = os.environ.get("TREASURY_PG_HOST", "localhost")
    port = os.environ.get("TREASURY_PG_PORT", "5432")
    db_name = os.environ.get("TREASURY_PG_DB", "treasury_dw")
    return f"postgresql://{u}:{p}@{h}:{port}/{db_name}"


def read_sql(sql, backend=None):
    b = (backend or config.BACKEND).lower()
    if b == "duckdb":
        con = duckdb.connect(str(config.DUCKDB_PATH), read_only=True)
        df = con.execute(sql).fetchdf()
        con.close()
        return df
    elif b == "postgres":
        con = psycopg2.connect(pg_dsn())
        try:
            cur = con.cursor()
            cur.execute(sql)
            cols = [d[0] for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)
        finally:
            con.close()
    raise ValueError(f"unsupported backend: {b}")


def _pg_dtype(s):
    if pd.api.types.is_bool_dtype(s):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(s):
        return "BIGINT"
    if pd.api.types.is_float_dtype(s):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "TIMESTAMP"
    return "TEXT"


def save_table(df, schema, table, backend=None):
    b = (backend or config.BACKEND).lower()

    if b == "duckdb":
        config.DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(config.DUCKDB_PATH))
        con.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        con.register("_df_tmp", df)
        con.execute(f'CREATE OR REPLACE TABLE "{schema}"."{table}" AS SELECT * FROM _df_tmp')
        con.unregister("_df_tmp")
        con.close()
        return

    if b == "postgres":
        con = psycopg2.connect(pg_dsn())
        try:
            cur = con.cursor()
            cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{table}"')
            cols = ", ".join(f'"{c}" {_pg_dtype(df[c])}' for c in df.columns)
            cur.execute(f'CREATE TABLE "{schema}"."{table}" ({cols})')
            if len(df) > 0:
                clean = df.astype(object).where(pd.notna(df), None)
                vals = [tuple(r) for r in clean.itertuples(index=False, name=None)]
                col_str = ", ".join(f'"{c}"' for c in df.columns)
                execute_values(cur, f'INSERT INTO "{schema}"."{table}" ({col_str}) VALUES %s', vals, page_size=2000)
            con.commit()
        finally:
            con.close()
        return

    raise ValueError(f"unsupported backend: {b}")
