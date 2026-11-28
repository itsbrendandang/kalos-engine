"""Shared SQLite LRU cache for local assistant and semantic-search embeddings.

Stored per tenant at `<state>/assist/<tenant>/embeddings.sqlite`, keyed by
sha256(model, text) and size-bounded via `KALOS_EMBED_CACHE_MAX`. Both
`AssistIndex` (`kalos.assist.index`) and semantic campaign search
(`kalos.assist.semantic`) share this cache instead of maintaining separate
vector files.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

CACHE_MAX_ENV = "KALOS_EMBED_CACHE_MAX"
DEFAULT_CACHE_MAX = 20_000
_CACHE_LOCK = threading.Lock()


def _cache_max() -> int:
    raw = (os.environ.get(CACHE_MAX_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_CACHE_MAX
    except ValueError:
        value = DEFAULT_CACHE_MAX
    return max(100, min(value, 1_000_000))


class EmbeddingCache:
    """Vectors by sha256(model, text), per tenant, size-bounded (LRU)."""

    def __init__(self, directory: Path) -> None:
        self.path = Path(directory) / "embeddings.sqlite"

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, model TEXT NOT NULL, "
            "dim INTEGER NOT NULL, vec BLOB NOT NULL, used_at REAL NOT NULL)"
        )
        return conn

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()

    def get_many(self, model: str, texts: list[str]) -> dict[str, np.ndarray]:
        keys = [self.key(model, t) for t in texts]
        out: dict[str, np.ndarray] = {}
        with _CACHE_LOCK, self._connect() as conn:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                marks = ",".join("?" * len(part))
                for key, dim, blob in conn.execute(
                    f"SELECT key, dim, vec FROM vectors WHERE key IN ({marks})", part  # noqa: S608 - only '?' marks
                ):
                    vec = np.frombuffer(blob, dtype=np.float32)
                    if vec.shape == (dim,):
                        out[key] = vec
            if out:
                now = time.time()
                conn.executemany("UPDATE vectors SET used_at = ? WHERE key = ?", [(now, k) for k in out])
        return out

    def put_many(self, model: str, items: Iterable[tuple[str, np.ndarray]]) -> None:
        now = time.time()
        rows = [
            (self.key(model, t), model, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes(), now)
            for t, v in items
        ]
        if not rows:
            return
        with _CACHE_LOCK, self._connect() as conn:
            conn.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?)", rows)
            limit = _cache_max()
            (count,) = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()
            if count > limit:
                conn.execute(
                    "DELETE FROM vectors WHERE key IN (SELECT key FROM vectors ORDER BY used_at ASC LIMIT ?)",
                    (count - limit,),
                )

    def size(self) -> int:
        if not self.path.exists():
            return 0
        with _CACHE_LOCK, self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])


__all__ = ["CACHE_MAX_ENV", "DEFAULT_CACHE_MAX", "EmbeddingCache"]
