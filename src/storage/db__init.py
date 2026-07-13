"""
src/storage/db_init.py
─────────────────────────────────────────────────────────────────────────────
SQLite schema initialisation.

Creates the `sentiment_results` table if it does not already exist.
Safe to call on every startup — fully idempotent (IF NOT EXISTS).

Schema is intentionally compatible with the legacy TF-IDF branch so that
Power BI reports need no changes when switching inference engines.

Run standalone:
    python -m src.storage.db_init
"""

import sqlite3
from pathlib import Path

from src import config

logger = config.get_logger(__name__)

# ── DDL ───────────────────────────────────────────────────────────────────────
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sentiment_results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,

    -- Raw message received from Kafka
    raw_text        TEXT    NOT NULL,

    -- Sentiment label: -1 (negative), 0 (neutral), 1 (positive)
    sentiment       INTEGER NOT NULL CHECK(sentiment IN (0,1,2)),

    -- Human-readable label for Power BI slicers
    sentiment_label TEXT    NOT NULL CHECK(sentiment_label IN ('negative', 'neutral', 'positive')),

    -- Softmax probabilities from the classification head
    prob_negative   REAL NOT NULL,
    prob_neutral    REAL NOT NULL,
    prob_positive   REAL NOT NULL,
    confidence REAL NOT NULL,   
    -- Inference engine that produced this row (for A/B comparisons)
    model_version   TEXT    NOT NULL DEFAULT 'MiniLM-L6-v2',

    -- Wall-clock inference latency in milliseconds
    latency_ms      REAL NOT NULL,

    -- UTC timestamp of Kafka message receipt
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_created_at  ON sentiment_results (created_at);
CREATE INDEX IF NOT EXISTS idx_sentiment   ON sentiment_results (sentiment);
CREATE INDEX IF NOT EXISTS idx_sentiment_label
ON sentiment_results (sentiment_label);
CREATE INDEX IF NOT EXISTS idx_model_version
ON sentiment_results (model_version);
"""


# ── Public API ────────────────────────────────────────────────────────────────
def init_db(db_path: str | None = None) -> None:
    """
    Initialise the SQLite database at *db_path*.

    Args:
        db_path: Path to the .db file. Defaults to config.SQLITE_DB_PATH.
                 Parent directories are created automatically.

    Raises:
        sqlite3.Error: On any database-level failure.
    """
    path = Path(db_path or config.SQLITE_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Initialising SQLite database at %s", path)

    try:
        with sqlite3.connect(path) as conn:
            cursor = conn.cursor()

            # Create table
            cursor.executescript(_CREATE_TABLE_SQL)

            # Create indexes (executescript handles multiple statements)
            cursor.executescript(_CREATE_INDEX_SQL)

            conn.commit()

        logger.info("Database initialised successfully. Table: sentiment_results")

    except sqlite3.Error as exc:
        logger.exception("Failed to initialise database: %s", exc)
        raise


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """
    Return a configured SQLite connection.

    Sets:
        - WAL journal mode  → allows concurrent reads during writes
        - busy_timeout      → avoids immediate failure under write contention
        - row_factory       → rows accessible as dict-like objects

    Args:
        db_path: Path to the .db file. Defaults to config.SQLITE_DB_PATH.

    Returns:
        sqlite3.Connection ready for use.
    """
    path = Path(db_path or config.SQLITE_DB_PATH)

    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")   # wait up to 5s on lock
    return conn


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    config.validate()
    init_db()