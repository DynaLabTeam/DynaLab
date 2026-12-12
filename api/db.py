"""Database session management supporting PostgreSQL (Cloud SQL) and SQLite (tests)."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from api.models import Base


class Database:
    """Thread-safe SQLAlchemy database wrapper with deterministic write serialization on SQLite."""

    def __init__(self, database_url: str):
        self.database_url = database_url
        self.is_sqlite = database_url.startswith("sqlite")
        connect_args = {"check_same_thread": False, "timeout": 30} if self.is_sqlite else {}
        self.engine: Engine = create_engine(
            database_url,
            connect_args=connect_args,
            future=True,
            pool_pre_ping=True,
        )
        if self.is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn, _conn_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute("PRAGMA busy_timeout=30000;")
                cursor.close()

        self._sqlite_write_lock = threading.RLock()
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)

    def create_tables(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    @contextmanager
    def session(self, write_lock: bool = False) -> Iterator[Session]:
        """Yield a transactional Session; acquires mutex on SQLite when write_lock=True."""
        if write_lock and self.is_sqlite:
            with self._sqlite_write_lock:
                with self.SessionLocal() as db:
                    try:
                        yield db
                        db.commit()
                    except Exception:
                        db.rollback()
                        raise
        else:
            with self.SessionLocal() as db:
                try:
                    yield db
                    db.commit()
                except Exception:
                    db.rollback()
                    raise
