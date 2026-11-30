"""Where YTCG keeps its records: PostgreSQL when DATABASE_URL is set, else data/history.json.

Locally DATABASE_URL points at the self-hosted Postgres, so nothing piles up on disk.
The GitHub cloud run has no DATABASE_URL and keeps using history.json (committed back to git);
every local load merges that file into Postgres, so `git pull` + any command keeps the DB complete.
"""
import json
import logging
import os
from datetime import datetime

from .config import resolve

SCHEMA = """
CREATE TABLE IF NOT EXISTS public.shorts (
    id          serial PRIMARY KEY,
    title       text NOT NULL,
    created     timestamp NOT NULL,
    seconds     real,
    file        text,
    nasa_ids    text[] NOT NULL DEFAULT '{}',
    video_id    text,
    publish_at  timestamptz,
    script      jsonb,
    UNIQUE (title, created)
);
ALTER TABLE public.shorts ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'short';  -- 'short' | 'long'
CREATE TABLE IF NOT EXISTS public.logs (
    id       bigserial PRIMARY KEY,
    at       timestamptz NOT NULL DEFAULT now(),
    message  text NOT NULL
);
"""

_COLS = ("title", "created", "seconds", "file", "nasa_ids", "video_id", "publish_at", "script", "kind")


def db_url() -> str | None:
    return os.environ.get("DATABASE_URL") or None


def _connect():
    import psycopg
    conn = psycopg.connect(db_url(), autocommit=True)
    conn.execute(SCHEMA)
    return conn


def _upsert(conn, records: list[dict]) -> None:
    from psycopg.types.json import Jsonb
    sql = f"""
        INSERT INTO public.shorts AS s ({", ".join(_COLS)}) VALUES ({", ".join(["%s"] * len(_COLS))})
        ON CONFLICT (title, created) DO UPDATE SET
            seconds = EXCLUDED.seconds, file = EXCLUDED.file, nasa_ids = EXCLUDED.nasa_ids,
            video_id = COALESCE(EXCLUDED.video_id, s.video_id),
            publish_at = COALESCE(EXCLUDED.publish_at, s.publish_at),
            script = COALESCE(EXCLUDED.script, s.script), kind = EXCLUDED.kind"""
    with conn.cursor() as cur:
        cur.executemany(sql, [(
            r["title"], r["created"], r.get("seconds"), r.get("file"), r.get("nasa_ids") or [],
            r.get("video_id"), r.get("publish_at"),
            Jsonb(r["script"]) if r.get("script") else None, r.get("kind") or "short",
        ) for r in records])


def _json_history() -> list[dict]:
    path = resolve("data/history.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def load_history(cfg) -> list[dict]:
    if not db_url():
        path = resolve(cfg["paths"]["history_file"])
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    with _connect() as conn:
        _upsert(conn, _json_history())  # pick up Shorts made by the cloud run
        rows = conn.execute(f"SELECT {', '.join(_COLS)} FROM public.shorts ORDER BY created").fetchall()
    history = []
    for row in rows:
        r = dict(zip(_COLS, row))
        r["created"] = r["created"].isoformat(timespec="seconds")
        r["publish_at"] = r["publish_at"].isoformat() if r["publish_at"] else None
        history.append(r)
    return history


def save_history(cfg, history: list[dict]) -> None:
    if db_url():
        with _connect() as conn:
            _upsert(conn, history)
        return
    path = resolve(cfg["paths"]["history_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")


class DBLogHandler(logging.Handler):
    """Sends log lines to the Postgres `logs` table instead of a local file."""

    def __init__(self):
        super().__init__()
        self.conn = _connect()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.conn.execute("INSERT INTO public.logs (at, message) VALUES (%s, %s)",
                              (datetime.fromtimestamp(record.created).astimezone(), record.getMessage()))
        except Exception:
            self.handleError(record)
