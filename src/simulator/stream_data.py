"""
src/simulator/stream_data.py
----------------------------
Streaming simulator for the raw_text Kafka topic.
Reads dataset rows and sends them as feedback messages with random delays.
No ML logic. Message envelope is identical to producer.py.
"""

import json
import logging
import os
import random
import sys
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from kafka import KafkaProducer
from kafka.errors import KafkaError

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

KAFKA_BROKER  = os.getenv("KAFKA_BROKER",   "localhost:9092")
KAFKA_TOPIC   = os.getenv("KAFKA_TOPIC",    "raw_text")
DATASET_PATH  = "./data/Test_Reddit_Data.csv"
LOG_LEVEL     = os.getenv("LOG_LEVEL",      "INFO")

DELAY_MIN = 0.5   # seconds
DELAY_MAX = 2.0   # seconds

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("stream_data")


# ── Dataset loader ────────────────────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset and validate the required 'text' column exists."""
    logger.info("Loading dataset from %s", path)
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        logger.critical("Dataset not found at %s", path)
        raise
    except Exception as exc:
        logger.critical("Failed to read dataset: %s", exc)
        raise

    if "text" not in df.columns:
        raise ValueError(f"Dataset must contain a 'text' column. Found: {list(df.columns)}")

    df = df.dropna(subset=["text"])
    df = df[df["text"].astype(str).str.strip() != ""]
    logger.info("Dataset loaded: %d valid rows.", len(df))
    return df


# ── Message builder ───────────────────────────────────────────────────────────
def build_message(text: str) -> dict:
    """Construct a feedback message envelope identical to producer.py."""
    return {
        "feedback_id": str(uuid.uuid4()),
        "text":        text.strip(),
        "source":      "simulation",
        "timestamp":   datetime.now(timezone.utc).isoformat(),
    }


# ── Delivery callbacks ────────────────────────────────────────────────────────
def on_send_success(record_metadata) -> None:
    logger.info(
        "Message delivered | topic=%s partition=%s offset=%s",
        record_metadata.topic,
        record_metadata.partition,
        record_metadata.offset,
    )


def on_send_error(exc: Exception) -> None:
    logger.error("Message delivery failed: %s", exc)


# ── Producer factory ──────────────────────────────────────────────────────────
def build_producer() -> KafkaProducer:
    """Create and return a configured KafkaProducer."""
    logger.info("Connecting to Kafka broker at %s", KAFKA_BROKER)
    try:
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BROKER,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks="all",
            retries=3,
            max_block_ms=10000,
        )
        logger.info("Kafka producer connected successfully.")
        return producer
    except KafkaError as exc:
        logger.critical("Failed to connect to Kafka: %s", exc)
        raise


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    """Stream dataset rows to Kafka with random delays between messages."""
    df       = load_dataset(DATASET_PATH)
    producer = build_producer()

    total = len(df)
    logger.info("Starting simulation: %d messages to stream.", total)
    print(f"\nStreaming {total} messages to topic '{KAFKA_TOPIC}' ...")
    print("Press Ctrl+C to stop.\n")

    try:
        # Use enumerate to get a consistent 0-based sequence counter
        for i, (index, row) in enumerate(df.iterrows(), start=1):
            text    = str(row["text"]).strip()
            message = build_message(text)

            producer.send(
                KAFKA_TOPIC,
                value=message,
            ).add_callback(on_send_success).add_errback(on_send_error)

            # Note: producer.flush() here makes the simulation synchronous. 
            # If you want high throughput, move flush() outside the loop.
            producer.flush()

            logger.info(
                "Sent message %d/%d | id=%s | text_preview='%s'",
                i,
                total,
                message["feedback_id"],
                text[:60],
            )
            print(
                f"[{i}/{total}] Sent | id={message['feedback_id']}\n"
                f"  text: {text[:80]}\n"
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
        logger.info("Kafka producer closed. Simulation ended.")
        print("Producer closed.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()