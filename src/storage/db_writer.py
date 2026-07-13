"""
src/storage/db_writer.py
─────────────────────────────────────────────────────────────────────────────
SQLite write layer for sentiment inference results.

Responsibilities:
  - Accept structured prediction results from the consumer / inferencer
  - Insert rows into `sentiment_results` with full probability vectors
  - Handle write failures gracefully (log + raise; consumer decides retry)
  - Expose a thin dataclass so callers don't build raw dicts

Design notes:
  - Uses a module-level connection (lazy-initialised) for performance.
    SQLite in WAL mode handles the single-writer constraint cleanly.
  - All writes are explicit transactions — no autocommit surprises.
  - label decode (-1→"negative", etc.) lives here, not in the inferencer,
    keeping inference logic pure.
"""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src import config
from src.storage.db__init import get_connection, init_db

logger = config.get_logger(__name__)

# ── Data contract ─────────────────────────────────────────────────────────────
@dataclass
class PredictionRecord:
    """
    One inference result to be persisted.

    Fields match the `sentiment_results` schema exactly.
    The consumer constructs this; db_writer persists it.
    """
    raw_text:       str
    sentiment:      int                  # 0=negative | 1=neutral | 2=positive (class index)
    prob_negative:  float
    prob_neutral:   float
    prob_positive:  float
    latency_ms:     float
    confidence:     float = field(init=False)
    model_version:  str  = "roberta-base-v1"

    # Derived — set automatically in __post_init__
    sentiment_label: str = field(init=False)

    def __post_init__(self) -> None:
        if self.sentiment not in config.ID2LABEL:
            raise ValueError(
                f"Invalid sentiment value: {self.sentiment!r}. "
                f"Must be one of {list(config.ID2LABEL.keys())}"
            )
        # sentiment is the raw class index (0,1,2) — map directly to label string
        self.sentiment_label = config.ID2LABEL[self.sentiment]
        self.confidence = max(
            self.prob_negative,
            self.prob_neutral,
            self.prob_positive,
        )


# ── Connection management ─────────────────────────────────────────────────────
_conn: Optional[sqlite3.Connection] = None


def _get_conn() -> sqlite3.Connection:
    """Return the module-level connection, initialising if needed."""
    global _conn
    if _conn is None:
        db_path = config.SQLITE_DB_PATH
        # Ensure schema exists before first write
        if not Path(db_path).exists():
            logger.info("Database not found — running db_init.")
            init_db(db_path)
        _conn = get_connection(db_path)
        logger.info("SQLite connection established: %s", db_path)
    return _conn


def close() -> None:
    """Explicitly close the module-level connection (call on consumer shutdown)."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None
        logger.info("SQLite connection closed.")


# ── Insert logic ──────────────────────────────────────────────────────────────
_INSERT_SQL = """
    INSERT INTO sentiment_results
        (raw_text, sentiment, sentiment_label,
         prob_negative, prob_neutral, prob_positive,confidence,
         model_version, latency_ms)
    VALUES
        (:raw_text, :sentiment, :sentiment_label,
         :prob_negative, :prob_neutral, :prob_positive, :confidence,
         :model_version, :latency_ms)
"""


def write(record: PredictionRecord) -> int:
    """
    Persist a single PredictionRecord to SQLite.

    Args:
        record: A fully populated PredictionRecord.

    Returns:
        The row id (lastrowid) of the inserted row.

    Raises:
        sqlite3.Error: Propagated after logging; consumer handles retry logic.
    """
    conn = _get_conn()

    row = {
        "raw_text":       record.raw_text,
        "sentiment":      record.sentiment,
        "sentiment_label": record.sentiment_label,
        "prob_negative":  round(record.prob_negative, 6),
        "prob_neutral":   round(record.prob_neutral,  6),
        "prob_positive":  round(record.prob_positive, 6),
        "confidence":     round(record.confidence, 6),
        "model_version":  record.model_version,
        "latency_ms":     round(record.latency_ms, 3),
    }

    try:
        with conn:   # context manager = auto commit/rollback
            cursor = conn.execute(_INSERT_SQL, row)
            row_id = cursor.lastrowid
            if row_id is None:
                raise sqlite3.Error("Failed to obtain lastrowid for inserted row")

        logger.debug(
            "Wrote row id=%d | sentiment=%s (%.0fms)",
            row_id, record.sentiment_label, record.latency_ms
        )
        return row_id

    except sqlite3.Error as exc:
        logger.error(
            "SQLite write failed for text=%r | error=%s",
            record.raw_text[:60], exc,
        )
        raise


def write_batch(records: list[PredictionRecord]) -> list[int]:
    """
    Persist multiple PredictionRecords in a single transaction.

    More efficient than calling write() in a loop when the consumer
    is processing a polled batch from Kafka.

    Args:
        records: List of PredictionRecord instances.

    Returns:
        List of inserted row ids (same order as input).

    Raises:
        sqlite3.Error: Entire batch is rolled back on failure.
        ValueError:    If records list is empty.
    """
    if not records:
        raise ValueError("write_batch called with an empty records list.")

    conn = _get_conn()
    row_ids: list[int] = []

    rows = [
        {
            "raw_text":        r.raw_text,
            "sentiment":       r.sentiment,
            "sentiment_label": r.sentiment_label,
            "prob_negative":   round(r.prob_negative, 6),
            "prob_neutral":    round(r.prob_neutral,  6),
            "prob_positive":   round(r.prob_positive, 6),
            "confidence":      round(r.confidence, 6),
            "model_version":   r.model_version,
            "latency_ms":      round(r.latency_ms, 3),
        }
        for r in records
    ]

    try:
        t_start = time.perf_counter()
        with conn:
            for row in rows:
                cursor = conn.execute(_INSERT_SQL, row)
                lastrowid = cursor.lastrowid
                if lastrowid is None:
                    raise sqlite3.Error("Failed to obtain lastrowid for inserted row")
                row_ids.append(lastrowid)
        elapsed = (time.perf_counter() - t_start) * 1000

        logger.info(
            "Batch write: %d rows inserted in %.1fms",
            len(row_ids), elapsed,
        )
        return row_ids

    except sqlite3.Error as exc:
        logger.error("Batch write failed (%d records): %s", len(records), exc)
        raise