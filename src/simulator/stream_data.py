"""
src/simulator/stream_data.py
─────────────────────────────────────────────────────────────────────────────
Streaming simulator for the Kafka feedback topic.

Reads rows from TEST_DATASET_PATH and sends them as feedback messages
with configurable random delays. No ML logic — message envelope is identical
to producer.py so the consumer cannot distinguish simulated from live traffic.

Changes from original:
  - Replaced raw os.getenv() with src.config imports (single source of truth)
  - KAFKA_BROKER → KAFKA_BOOTSTRAP_SERVERS (consistent with project .env key)
  - DATASET_PATH driven by config.TEST_DATASET_PATH (not hardcoded)
  - Removed duplicate logging setup — uses config.get_logger()
  - Added config.validate() at startup
  - Added full type hints
  - Delivery callbacks moved inside run() to avoid polluting module namespace

Run:
    python -m src.simulator.stream_data
"""

import json
import random
import time
import uuid
from datetime import datetime, timezone

from kafka import KafkaProducer
from kafka.errors import KafkaError
import pandas as pd

from src import config

logger = config.get_logger(__name__)

# ── Tunable delays (can be moved to .env if needed) ───────────────────────────
DELAY_MIN: float = 0.5   # seconds between messages
DELAY_MAX: float = 2.0


# ── Dataset loader ────────────────────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """
    Load the simulation dataset and validate the required 'text' column.

    Args:
        path: Path to the CSV file.

    Returns:
        DataFrame with null/empty rows removed.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError:        If the 'text' column is missing.
    """
    logger.info("Loading simulation dataset from %s", path)
    try:
        if path.endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
    except FileNotFoundError:
        logger.critical("Simulation dataset not found at %s", path)
        raise
    except Exception as exc:
        logger.critical("Failed to read dataset: %s", exc)
        raise

    if "text" not in df.columns:
        raise ValueError(
            f"Dataset must contain a 'text' column. Found: {list(df.columns)}"
        )

    before = len(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].astype(str).str.strip() != ""]
    after = len(df)

    if before != after:
        logger.warning("Dropped %d null/empty rows.", before - after)

    logger.info("Simulation dataset loaded: %d valid rows.", after)
    return df


# ── Message builder ───────────────────────────────────────────────────────────
def build_message(text: str) -> dict:
    """
    Construct a feedback message envelope.

    Schema is identical to producer.py so the consumer treats
    simulated and live messages uniformly.

    Args:
        text: Raw feedback text from the dataset row.

    Returns:
        Dict ready for JSON serialisation and Kafka dispatch.
    """
    return {
        "feedback_id": str(uuid.uuid4()),
        "text":        text.strip(),
        "source":      "simulation",
        "timestamp":   datetime.now(timezone.utc).isoformat(),
    }


# ── Producer factory ──────────────────────────────────────────────────────────
def build_producer() -> KafkaProducer:
    """
    Create and return a configured KafkaProducer.

    Uses config.KAFKA_BOOTSTRAP_SERVERS — set via KAFKA_BOOTSTRAP_SERVERS in .env.

    Returns:
        Connected KafkaProducer instance.

    Raises:
        KafkaError: If the broker is unreachable.
    """
    logger.info("Connecting to Kafka broker at %s", config.KAFKA_BOOTSTRAP_SERVERS)
    try:
        producer = KafkaProducer(
            bootstrap_servers=config.KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks="all",
            retries=3,
            max_block_ms=10_000,
        )
        logger.info("Kafka producer connected successfully.")
        return producer
    except KafkaError as exc:
        logger.critical("Failed to connect to Kafka: %s", exc)
        raise


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    """
    Stream dataset rows to Kafka with random inter-message delays.

    Sends to config.KAFKA_TOPIC (KAFKA_TOPIC in .env).
    Each message is flushed synchronously so the simulation produces
    predictable, ordered output. For throughput testing, move
    producer.flush() outside the loop.

    Stops cleanly on Ctrl+C.
    """
    config.validate()

    df       = load_dataset(config.TEST_DATASET_PATH)
    producer = build_producer()

    # ── Delivery callbacks (defined inside run to keep namespace clean) ────────
    def on_send_success(record_metadata) -> None:
        logger.info(
            "Delivered | topic=%s | partition=%s | offset=%s",
            record_metadata.topic,
            record_metadata.partition,
            record_metadata.offset,
        )

    def on_send_error(exc: Exception) -> None:
        logger.error("Delivery failed: %s", exc)

    # ── Stream loop ───────────────────────────────────────────────────────────
    total = len(df)
    logger.info("Starting simulation: %d messages → topic '%s'", total, config.KAFKA_TOPIC)
    print(f"\nStreaming {total} messages to topic '{config.KAFKA_TOPIC}' ...")
    print("Press Ctrl+C to stop.\n")

    try:
        for i, (_, row) in enumerate(df.iterrows(), start=1):
            text    = str(row["text"]).strip()
            message = build_message(text)

            (
                producer
                .send(config.KAFKA_TOPIC, value=message)
                .add_callback(on_send_success)
                .add_errback(on_send_error)
            )
            # Synchronous flush — guarantees ordering for simulation purposes.
            # Remove to maximise throughput in load-testing scenarios.
            producer.flush()

            logger.info(
                "Sent %d/%d | id=%s | preview='%s'",
                i, total,
                message["feedback_id"],
                text[:60],
            )
            print(
                f"[{i:>{len(str(total))}}/{total}] "
                f"id={message['feedback_id']} | {text[:80]}"
            )

            delay = random.uniform(DELAY_MIN, DELAY_MAX)
            logger.debug("Sleeping %.2fs before next message.", delay)
            time.sleep(delay)

    except KeyboardInterrupt:
        logger.info("Simulation stopped by user (KeyboardInterrupt).")
        print("\nSimulation stopped.")

    except KafkaError as exc:
        logger.error("Fatal Kafka error during simulation: %s", exc)
        raise

    finally:
        producer.flush()
        producer.close()
        logger.info("Kafka producer closed. Simulation complete.")
        print("Producer closed.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()