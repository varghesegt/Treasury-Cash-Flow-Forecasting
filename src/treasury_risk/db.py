from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator

import duckdb
import pandas as pd
import psycopg2
from psycopg2 import sql as pg_sql
from psycopg2.extras import execute_values

from treasury_risk.config import PipelineConfig


def _pg_dtype(series: pd.Series) -> str:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TIMESTAMP"
    return "TEXT"


class WarehouseClient:
    """Thin adapter unifying DuckDB (local embedded) and PostgreSQL reads/writes."""

    def __init__(
        self,
        backend: str,
        duckdb_path: Path | None = None,
        postgres_dsn: str | None = None,
        read_only: bool = False,
    ) -> None:
        self.backend = backend.lower()
        self.duckdb_path = duckdb_path
        self.postgres_dsn = postgres_dsn
        self.read_only = read_only
        self._conn = None

    def __enter__(self) -> WarehouseClient:
        if self.backend == "duckdb":
            assert self.duckdb_path is not None
            if not self.read_only:
                self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(str(self.duckdb_path), read_only=self.read_only)
        elif self.backend == "postgres":
            if not self.postgres_dsn:
                raise ValueError("PostgreSQL DSN is required when backend='postgres'.")
            self._conn = psycopg2.connect(self.postgres_dsn)
        else:
            raise ValueError(f"Unsupported warehouse backend: {self.backend}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._conn is not None:
            if self.backend == "postgres":
                if exc_type is None:
                    self._conn.commit()
                else:
                    self._conn.rollback()
            self._conn.close()
            self._conn = None

    def query_df(self, sql: str) -> pd.DataFrame:
        assert self._conn is not None
        if self.backend == "duckdb":
            return self._conn.execute(sql).fetchdf()
        with self._conn.cursor() as cur:
            cur.execute(sql)
            cols = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
        return pd.DataFrame(rows, columns=cols)

    def write_table(self, df: pd.DataFrame, schema: str, table: str) -> None:
        assert self._conn is not None
        if self.read_only:
            raise PermissionError("Cannot write to a read-only warehouse connection.")

        if self.backend == "duckdb":
            self._conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            tmp_name = f"_stg_{schema}_{table}"
            self._conn.register(tmp_name, df)
            try:
                self._conn.execute(
                    f'CREATE OR REPLACE TABLE "{schema}"."{table}" AS SELECT * FROM "{tmp_name}"'
                )
            finally:
                self._conn.unregister(tmp_name)
            return

        with self._conn.cursor() as cur:
            cur.execute(pg_sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(pg_sql.Identifier(schema)))
            cur.execute(
                pg_sql.SQL("DROP TABLE IF EXISTS {}.{}").format(
                    pg_sql.Identifier(schema), pg_sql.Identifier(table)
                )
            )
            col_defs = [
                pg_sql.SQL("{} {}").format(pg_sql.Identifier(col), pg_sql.SQL(_pg_dtype(df[col])))
                for col in df.columns
            ]
            cur.execute(
                pg_sql.SQL("CREATE TABLE {}.{} ({})").format(
                    pg_sql.Identifier(schema),
                    pg_sql.Identifier(table),
                    pg_sql.SQL(", ").join(col_defs),
                )
            )
            if not df.empty:
                clean_df = df.astype(object).where(pd.notna(df), None)
                records = [tuple(row) for row in clean_df.itertuples(index=False, name=None)]
                insert_q = pg_sql.SQL("INSERT INTO {}.{} ({}) VALUES %s").format(
                    pg_sql.Identifier(schema),
                    pg_sql.Identifier(table),
                    pg_sql.SQL(", ").join(pg_sql.Identifier(c) for c in df.columns),
                )
                execute_values(cur, insert_q.as_string(self._conn), records, page_size=2000)
        self._conn.commit()


@contextmanager
def connect_warehouse(
    cfg: PipelineConfig,
    backend: str | None = None,
    read_only: bool = False,
) -> Iterator[WarehouseClient]:
    resolved_backend = (backend or cfg.default_backend).lower()
    dsn = os.environ.get(cfg.postgres_dsn_env)
    if resolved_backend == "postgres" and not dsn:
        user = os.environ.get("TREASURY_PG_USER", "treasury")
        pwd = os.environ.get("TREASURY_PG_PASSWORD", "treasury_dev_pass")
        host = os.environ.get("TREASURY_PG_HOST", "localhost")
        port = os.environ.get("TREASURY_PG_PORT", "5432")
        db = os.environ.get("TREASURY_PG_DB", "treasury_dw")
        dsn = f"postgresql://{user}:{pwd}@{host}:{port}/{db}"

    client = WarehouseClient(
        backend=resolved_backend,
        duckdb_path=cfg.duckdb_path,
        postgres_dsn=dsn,
        read_only=read_only,
    )
    with client:
        yield client
