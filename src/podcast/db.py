"""MySQL 连接与 schema 执行。"""

from __future__ import annotations

import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv

from .config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

_ENV_DB = "__env__"


def connect(
    database: str | None = _ENV_DB,
    *,
    user: str | None = None,
    password: str | None = None,
    autocommit: bool = False,
) -> pymysql.connections.Connection:
    """建立连接。database=_ENV_DB 用 .env 的库；database=None 不选库。"""
    if database == _ENV_DB:
        database = os.getenv("MYSQL_DATABASE", "podcast_analysis")
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=user or os.getenv("MYSQL_USER", "podcast"),
        password=password if password is not None else os.getenv("MYSQL_PASSWORD", ""),
        database=database,
        charset="utf8mb4",
        autocommit=autocommit,
        cursorclass=pymysql.cursors.Cursor,
    )


def execute_sql_file(conn: pymysql.connections.Connection, path: str | Path) -> None:
    """执行 .sql 文件。按分号切分，跳过空语句与整行注释。"""
    sql = Path(path).read_text(encoding="utf-8")
    lines = [line for line in sql.splitlines() if not line.strip().startswith("--")]
    statements = [s.strip() for s in "\n".join(lines).split(";") if s.strip()]
    with conn.cursor() as cur:
        for stmt in statements:
            cur.execute(stmt)
    conn.commit()


def table_counts(conn: pymysql.connections.Connection, tables: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(f"SELECT COUNT(*) FROM `{table}`")
            out[table] = int(cur.fetchone()[0])
    return out
