"""创建数据库、应用账号与表结构。

用法：
    .venv/bin/python scripts/init_db.py
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.db import connect, execute_sql_file  # noqa: E402

IDENT = re.compile(r"^[A-Za-z0-9_]+$")


def main() -> None:
    db = os.getenv("MYSQL_DATABASE", "podcast_analysis")
    user = os.getenv("MYSQL_USER", "podcast")
    password = os.getenv("MYSQL_PASSWORD", "")
    root_user = os.getenv("MYSQL_ROOT_USER", "root")
    root_password = os.getenv("MYSQL_ROOT_PASSWORD", "")

    for name in (db, user, root_user):
        if not IDENT.match(name):
            raise SystemExit(f"非法标识符：{name}")

    root = connect(database=None, user=root_user, password=root_password, autocommit=True)
    with root.cursor() as cur:
        cur.execute(
            f"CREATE DATABASE IF NOT EXISTS `{db}` "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        for host in ("localhost", "127.0.0.1"):
            cur.execute(
                f"CREATE USER IF NOT EXISTS '{user}'@'{host}' IDENTIFIED BY %s",
                (password,),
            )
            cur.execute(
                f"ALTER USER '{user}'@'{host}' IDENTIFIED BY %s",
                (password,),
            )
            cur.execute(f"GRANT ALL PRIVILEGES ON `{db}`.* TO '{user}'@'{host}'")
        cur.execute("FLUSH PRIVILEGES")
    root.close()

    conn = connect(database=db, user=user, password=password, autocommit=True)
    schema = Path(__file__).resolve().parents[1] / "src" / "podcast" / "schema.sql"
    execute_sql_file(conn, schema)
    with conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        version = cur.fetchone()[0]
        cur.execute("SHOW TABLES")
        tables = [r[0] for r in cur.fetchall()]
    conn.close()

    print(f"MySQL {version} / 数据库 {db} / 用户 {user}")
    print("表：" + ", ".join(tables))


if __name__ == "__main__":
    main()
