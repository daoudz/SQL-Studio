"""Thread-Safe Per-Manager Database Connection Pooling and Lifecycle Management."""

from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from db_connectors.base import ConnectionConfig
from sql_engine.dialects import SQLDialect


@dataclass
class _PooledEntry:
    conn: Any
    created_at: float
    last_used_at: float


def _close_quietly(conn: Any) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _ping_connection(conn: Any, engine: str) -> bool:
    """Run a lightweight liveness query on a pooled DB-API connection."""
    ping_sql = "SELECT 1 FROM DUAL" if engine == SQLDialect.ORACLE.value else "SELECT 1"
    cur = None
    try:
        cur = conn.cursor()
        cur.execute(ping_sql)
        if getattr(cur, "description", None) is not None:
            cur.fetchone()
        return True
    except Exception:
        return False
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass


class ConnectionPool:
    """Bounded, thread-safe connection pool for a single configured database connection."""

    def __init__(
        self,
        engine: str,
        pool_size: int = 4,
        max_overflow: int = 4,
        pool_timeout_seconds: float = 10.0,
        pool_recycle_seconds: int = 1800,
        read_only: bool = True,
    ) -> None:
        self._engine = engine
        self._pool_size = max(1, int(pool_size))
        self._max_overflow = max(0, int(max_overflow))
        self._max_total = self._pool_size + self._max_overflow
        self._timeout = max(0.05, float(pool_timeout_seconds))
        self._recycle_seconds = max(0, int(pool_recycle_seconds))
        self._read_only = bool(read_only)

        self._idle: queue.Queue[_PooledEntry] = queue.Queue(maxsize=self._max_total)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._in_use = 0
        self._created_total = 0
        self._recycled_total = 0
        self._closed = False

    def acquire(self, connect_fn: Callable[[], Any]) -> _PooledEntry:
        """Borrow a healthy connection from the pool or open a new one within capacity bounds."""
        deadline = time.monotonic() + self._timeout
        while True:
            with self._cond:
                if self._closed:
                    raise RuntimeError("Connection pool is closed.")

                # 1. Try borrowing an idle connection without blocking.
                try:
                    entry = self._idle.get_nowait()
                except queue.Empty:
                    entry = None

                if entry is not None:
                    now = time.monotonic()
                    if self._recycle_seconds > 0 and (now - entry.created_at) > self._recycle_seconds:
                        self._recycled_total += 1
                        _close_quietly(entry.conn)
                        self._cond.notify_all()
                        continue
                    # Reserve slot while validating outside the lock
                    self._in_use += 1
                else:
                    # 2. If idle is empty and total active + idle < max_total, create a new connection.
                    total_open = self._in_use + self._idle.qsize()
                    if total_open < self._max_total:
                        self._in_use += 1
                        create_new = True
                    else:
                        create_new = False

                if entry is None and not create_new:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for pooled {self._engine} connection "
                            f"(pool_size={self._pool_size}, max_overflow={self._max_overflow})."
                        )
                    self._cond.wait(timeout=min(remaining, 0.25))
                    continue

            if entry is not None:
                if _ping_connection(entry.conn, self._engine):
                    entry.last_used_at = time.monotonic()
                    return entry
                # Unhealthy idle connection: close, release reserved slot, and retry.
                _close_quietly(entry.conn)
                with self._cond:
                    self._recycled_total += 1
                    self._in_use = max(0, self._in_use - 1)
                    self._cond.notify_all()
                continue

            # Open a fresh connection outside the lock.
            try:
                conn = connect_fn()
            except Exception:
                with self._cond:
                    self._in_use = max(0, self._in_use - 1)
                    self._cond.notify_all()
                raise

            now = time.monotonic()
            with self._lock:
                self._created_total += 1
            return _PooledEntry(conn=conn, created_at=now, last_used_at=now)

    def release(self, entry: _PooledEntry, *, healthy: bool = True) -> None:
        """Return a connection to the idle queue or discard it if broken/expired/overflow."""
        now = time.monotonic()
        should_close = not healthy
        if not should_close and self._recycle_seconds > 0 and (now - entry.created_at) > self._recycle_seconds:
            should_close = True
            with self._lock:
                self._recycled_total += 1

        if not should_close and self._read_only and hasattr(entry.conn, "rollback"):
            try:
                entry.conn.rollback()
            except Exception:
                should_close = True

        with self._cond:
            self._in_use = max(0, self._in_use - 1)
            if self._closed or should_close or self._idle.qsize() >= self._pool_size:
                _close_quietly(entry.conn)
            else:
                entry.last_used_at = now
                try:
                    self._idle.put_nowait(entry)
                except queue.Full:
                    _close_quietly(entry.conn)
            self._cond.notify_all()

    @contextmanager
    def connection(self, connect_fn: Callable[[], Any]) -> Iterator[Any]:
        """Context manager that borrows a connection and safely returns or discards it."""
        entry = self.acquire(connect_fn)
        healthy = True
        try:
            yield entry.conn
        except Exception:
            healthy = False
            if hasattr(entry.conn, "rollback"):
                try:
                    entry.conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            self.release(entry, healthy=healthy)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "pool_size": self._pool_size,
                "max_overflow": self._max_overflow,
                "idle": self._idle.qsize(),
                "in_use": self._in_use,
                "created_total": self._created_total,
                "recycled_total": self._recycled_total,
                "closed": self._closed,
            }

    def close_all(self) -> None:
        with self._cond:
            self._closed = True
            while True:
                try:
                    entry = self._idle.get_nowait()
                except queue.Empty:
                    break
                _close_quietly(entry.conn)
            self._cond.notify_all()


def config_signature(cfg: ConnectionConfig) -> str:
    """Compute a deterministic hash for connection parameters that affect pooled connections."""
    payload = {
        "engine": cfg.engine.value,
        "host": cfg.host,
        "port": cfg.port,
        "database": cfg.database,
        "service_name": cfg.service_name,
        "username": cfg.username,
        "password": cfg.password,
        "read_only": cfg.read_only,
        "timeout_seconds": cfg.timeout_seconds,
        "use_sandbox_emulation": cfg.use_sandbox_emulation,
        "extra_options": cfg.extra_options,
        "pool_size": cfg.pool_size,
        "max_overflow": cfg.max_overflow,
        "pool_timeout_seconds": cfg.pool_timeout_seconds,
        "pool_recycle_seconds": cfg.pool_recycle_seconds,
        "ssl_mode": cfg.ssl_mode,
        "ssl_ca": cfg.ssl_ca,
        "ssl_cert": cfg.ssl_cert,
        "ssl_key": cfg.ssl_key,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ConnectionPoolRegistry:
    """Per-ConnectionManager registry of ConnectionPool instances keyed by connection ID and config hash."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pools: dict[str, tuple[str, ConnectionPool]] = {}

    def get_or_create(self, cfg: ConnectionConfig) -> ConnectionPool | None:
        if cfg.use_sandbox_emulation or cfg.engine == SQLDialect.SQLITE:
            return None
        sig = config_signature(cfg)
        stale_pool: ConnectionPool | None = None
        with self._lock:
            existing = self._pools.get(cfg.id)
            if existing is not None:
                prev_sig, pool = existing
                if prev_sig == sig and not pool.stats()["closed"]:
                    return pool
                stale_pool = pool
            pool = ConnectionPool(
                engine=cfg.engine.value,
                pool_size=cfg.pool_size,
                max_overflow=cfg.max_overflow,
                pool_timeout_seconds=cfg.pool_timeout_seconds,
                pool_recycle_seconds=cfg.pool_recycle_seconds,
                read_only=cfg.read_only,
            )
            self._pools[cfg.id] = (sig, pool)
        if stale_pool is not None:
            stale_pool.close_all()
        return pool

    def get_stats(self, conn_id: str) -> dict[str, Any] | None:
        with self._lock:
            existing = self._pools.get(conn_id)
            return existing[1].stats() if existing else None

    def close_pool(self, conn_id: str) -> bool:
        with self._lock:
            existing = self._pools.pop(conn_id, None)
        if existing is not None:
            existing[1].close_all()
            return True
        return False

    def close_all(self) -> None:
        with self._lock:
            items = list(self._pools.values())
            self._pools.clear()
        for _, pool in items:
            pool.close_all()
