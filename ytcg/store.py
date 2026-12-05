"""Where YTCG keeps its records: PostgreSQL when DATABASE_URL is set, else data/history.json.

Locally DATABASE_URL points at the hosted Postgres (Neon), so nothing piles up on disk.
Every row carries a `channel` ('cosmos' = the original English channel, 'hindi', ...).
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
ALTER TABLE public.shorts ADD COLUMN IF NOT EXISTS channel text NOT NULL DEFAULT 'cosmos';  -- which YouTube channel
CREATE TABLE IF NOT EXISTS public.logs (
    id       bigserial PRIMARY KEY,
    at       timestamptz NOT NULL DEFAULT now(),
    message  text NOT NULL
);
"""

_COLS = ("title", "created", "seconds", "file", "nasa_ids", "video_id", "publish_at", "script", "kind", "channel")


def db_url() -> str | None:
    return os.environ.get("DATABASE_URL") or None


def _connect():
    import psycopg
    conn = psycopg.connect(db_url(), autocommit=True)
    conn.execute(SCHEMA)
    return conn


def _upsert(conn, records: list[dict], channel: str) -> None:
    from psycopg.types.json import Jsonb
    sql = f"""
        INSERT INTO public.shorts AS s ({", ".join(_COLS)}) VALUES ({", ".join(["%s"] * len(_COLS))})
        ON CONFLICT (title, created) DO UPDATE SET
            seconds = EXCLUDED.seconds, file = EXCLUDED.file, nasa_ids = EXCLUDED.nasa_ids,
            video_id = COALESCE(EXCLUDED.video_id, s.video_id),
            publish_at = COALESCE(EXCLUDED.publish_at, s.publish_at),
            script = COALESCE(EXCLUDED.script, s.script), kind = EXCLUDED.kind, channel = EXCLUDED.channel"""
    with conn.cursor() as cur:
        cur.executemany(sql, [(
            r["title"], r["created"], r.get("seconds"), r.get("file"), r.get("nasa_ids") or [],
            r.get("video_id"), r.get("publish_at"),
            Jsonb(r["script"]) if r.get("script") else None, r.get("kind") or "short",
            r.get("channel") or channel,
        ) for r in records])


def _channel(cfg) -> str:
    return cfg["channel"].get("id", "cosmos")


def _json_history(cfg) -> list[dict]:
    """This channel's history file (each channel has its own, e.g. data/history-hindi.json)."""
    path = resolve(cfg["paths"]["history_file"])
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def load_history(cfg) -> list[dict]:
    """This channel's Shorts and long videos, oldest first."""
    if not db_url():
        return _json_history(cfg)
    with _connect() as conn:
        _upsert(conn, _json_history(cfg), _channel(cfg))  # pick up videos made by a cloud run without the DB
        rows = conn.execute(f"SELECT {', '.join(_COLS)} FROM public.shorts WHERE channel = %s ORDER BY created",
                            (_channel(cfg),)).fetchall()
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
            _upsert(conn, history, _channel(cfg))
        return
    path = resolve(cfg["paths"]["history_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def delete_records(cfg, records: list[dict]) -> None:
    """Remove records (matched by title + created) from this channel's history."""
    if not records:
        return
    keys = {(r["title"], str(r["created"])) for r in records}
    if db_url():
        with _connect() as conn:
            for title, created in keys:
                conn.execute("DELETE FROM public.shorts WHERE channel = %s AND title = %s AND created = %s",
                             (_channel(cfg), title, created))
    hist = _json_history(cfg)  # also the file (a cloud run without the DB writes there)
    kept = [h for h in hist if (h["title"], str(h["created"])) not in keys]
    if len(kept) != len(hist):
        resolve(cfg["paths"]["history_file"]).write_text(json.dumps(kept, indent=2), encoding="utf-8")


class DBLogHandler(logging.Handler):
    """Sends log lines to the Postgres `logs` table instead of a local file."""

    KEEP_DAYS = 14  # logs only matter for debugging recent runs; older lines are waste

    def __init__(self):
        super().__init__()
        self.conn = _connect()
        try:
            self.conn.execute(f"DELETE FROM public.logs WHERE at < now() - interval '{self.KEEP_DAYS} days'")
        except Exception:
            pass

    def emit(self, record: logging.LogRecord) -> None:
        row = (datetime.fromtimestamp(record.created).astimezone(), record.getMessage())
        for attempt in range(2):  # Neon closes idle connections (e.g. during a long GPU wait): reconnect once
            try:
                if self.conn is None or self.conn.closed:
                    self.conn = _connect()
                self.conn.execute("INSERT INTO public.logs (at, message) VALUES (%s, %s)", row)
                return
            except Exception:
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = None
        self.handleError(record)
