"""
src/storage/db_writer.py
------------------------
SQLite storage layer.
Responsibilities: init schema, insert predictions.
No Kafka or ML logic in this module.
"""

import logging
import os
import sqlite3
from datetime import datetime, timezone

from dotenv import load_dotenv

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

DB_PATH   = os.getenv("DB_PATH", "sentiment.db")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ── Logging ───────────────────────────────────────────────────────────────────
logger = logging.getLogger("db_writer")


# ── Schema ────────────────────────────────────────────────────────────────────
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id        TEXT PRIMARY KEY,
    text      TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
"""


# ── Connection factory ────────────────────────────────────────────────────────
def _get_connection() -> sqlite3.Connection:
    """Open and return a SQLite connection with safe settings."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")   # safe for concurrent reads
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


# ── Public API ────────────────────────────────────────────────────────────────
def init_db() -> None:
    """
    Create the database file and predictions table if they do not exist.
    Safe to call multiple times (idempotent).
    """
    logger.info("Initializing database at %s", DB_PATH)
    try:
        with _get_connection() as conn:
            conn.execute(_CREATE_TABLE_SQL)
            conn.commit()
        logger.info("Database initialized successfully.")
    except sqlite3.Error as exc:
        logger.error("Failed to initialize database: %s", exc)
        raise


def insert_prediction(
    id: str,
    text: str,
    sentiment: str,
    timestamp: str,
) -> None:
    """
    Insert a single prediction row into the predictions table.

    All values are passed as parameters — never interpolated into SQL.
    Duplicate IDs are silently ignored (INSERT OR IGNORE).

    Args:
        id:        Unique feedback ID (UUID string).
        text:      Original raw feedback text.
        sentiment: Predicted label — 'Positive', 'Neutral', or 'Negative'.
        timestamp: ISO-8601 UTC timestamp string.
    """
    if not all([id, text, sentiment, timestamp]):
        logger.error(
            "insert_prediction called with missing fields | "
            "id=%s text_len=%s sentiment=%s timestamp=%s",
            id, len(text) if text else None, sentiment, timestamp,
        )
        raise ValueError("All fields (id, text, sentiment, timestamp) are required.")

    sql = """
        INSERT OR IGNORE INTO predictions (id, text, sentiment, timestamp)
        VALUES (?, ?, ?, ?);
    """
    try:
        with _get_connection() as conn:
            cursor = conn.execute(sql, (id, text, sentiment, timestamp))
            conn.commit()

            if cursor.rowcount == 0:
                logger.warning("Duplicate prediction skipped | id=%s", id)
            else:
                logger.info(
                    "Prediction inserted | id=%s sentiment=%s timestamp=%s",
                    id, sentiment, timestamp,
                )
    except sqlite3.Error as exc:
        logger.error("Failed to insert prediction | id=%s error=%s", id, exc)
        raise