from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import urlparse


def sqlite_path_from_url(database_url: str, project_root: Path) -> Path:
    if not database_url.startswith("sqlite:///"):
        raise ValueError(f"Only sqlite:/// URLs are supported in Phase 1: {database_url}")
    parsed = urlparse(database_url)
    raw_path = parsed.path
    if raw_path.startswith("/") and len(raw_path) >= 3 and raw_path[2] == ":":
        path = Path(raw_path[1:])
    else:
        path = Path(raw_path.lstrip("/"))
    if not path.is_absolute():
        path = project_root / path
    return path


def connect(database_url: str, project_root: Path) -> sqlite3.Connection:
    db_path = sqlite_path_from_url(database_url, project_root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
