"""Pooled PostgreSQL-backed LangGraph checkpoint storage for FinSight.

Checkpoint tables live in the dedicated ``langgraph`` schema. Create that
schema and grant the Render database role access using the supplied SQL setup
script before the first deployment. No SQLite checkpoints are imported.
"""

from __future__ import annotations

import os
import threading

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# Require the checkpoint serializer to reject unapproved msgpack payload types.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
from langgraph.checkpoint.postgres import PostgresSaver


_lock = threading.Lock()
_pool: ConnectionPool | None = None
_checkpointer: PostgresSaver | None = None


def _configure_connection(connection) -> None:
    """Apply the dedicated checkpoint schema to every pooled connection."""
    connection.execute("SET search_path TO langgraph")


def get_checkpointer() -> PostgresSaver:
    """Return the process-wide saver backed by a reconnecting connection pool."""
    global _pool, _checkpointer

    if _checkpointer is not None:
        return _checkpointer

    with _lock:
        if _checkpointer is not None:
            return _checkpointer

        database_url = os.getenv("DATABASE_URL", "").strip()
        if not database_url:
            raise RuntimeError("DATABASE_URL is required for PostgreSQL chat memory.")

        # Replace the former single long-lived connection with a small pool.
        # The pool can discard broken connections and create fresh ones.
        pool_size = int(os.getenv("LANGGRAPH_POOL_MAX_SIZE", "5"))
        pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=max(2, min(pool_size, 10)),
            kwargs={"autocommit": True, "row_factory": dict_row},
            configure=_configure_connection,
            open=False,
        )

        try:
            # Wait for a healthy connection before allowing app startup to finish.
            pool.open(wait=True, timeout=10)
            saver = PostgresSaver(pool)
            saver.setup()
        except Exception:
            pool.close()
            raise

        _pool = pool
        _checkpointer = saver
        return _checkpointer


def initialise_checkpointer() -> None:
    """Initialize persistent checkpoint tables during backend startup."""
    get_checkpointer()
