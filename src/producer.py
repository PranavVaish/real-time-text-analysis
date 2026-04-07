"""
src/producer.py
---------------
Kafka producer for the raw_text topic.
Responsibilities: read terminal input → build message → validate → serialize → send.
No ML or DB logic in this module.
"""

import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from kafka import KafkaProducer
from kafka.errors import KafkaError
from pydantic import BaseModel, Field, ValidationError

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
KAFKA_TOPIC  = os.getenv("KAFKA_TOPIC", "raw_text")
SOURCE_ID    = os.getenv("PRODUCER_SOURCE", "terminal")

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("producer")


# ── Pydantic schema ───────────────────────────────────────────────────────────
class FeedbackMessage(BaseModel):
    feedback_id: str = Field(..., min_length=1, max_length=100)
    text: str        = Field(..., min_length=1, max_length=5000)
    source: str      = Field(..., min_length=1, max_length=100)
    timestamp: str   = Field(..., min_length=1)


# ── Message builder ───────────────────────────────────────────────────────────
def build_message(text: str) -> FeedbackMessage | None:
    """Construct and validate a FeedbackMessage from raw text input."""
    text = text.strip()
    try:
        return FeedbackMessage(
            feedback_id=str(uuid.uuid4()),
            text=text,
            source=SOURCE_ID,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except ValidationError as exc:
        logger.error("Message validation failed: %s", exc)
        return None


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
            acks="all",               # wait for full broker acknowledgement
            retries=3,                # retry transient failures
            max_block_ms=10000,       # timeout if broker unreachable after 10s
        )
        logger.info("Kafka producer connected successfully.")
        return producer
    except KafkaError as exc:
        logger.critical("Failed to connect to Kafka: %s", exc)
        raise


def send_message(producer: KafkaProducer, message: FeedbackMessage) -> None:
    try:
        future = producer.send(
            KAFKA_TOPIC,
            value=message.model_dump(),
        )

        # 🔥 CRITICAL FIX
        result = future.get(timeout=10)

        logger.info(
            "Message delivered | topic=%s partition=%s offset=%s",
            result.topic,
            result.partition,
            result.offset,
        )

    except KafkaError as exc:
        logger.error("Kafka send error: %s", exc)
        raise


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    """Main producer loop: prompt terminal → build → validate → send."""
    producer = build_producer()

    logger.info("Producer ready. Type feedback and press Enter. Ctrl+C to exit.")
    print("\nReal-Time Feedback Producer")
    print("Type your feedback and press Enter. Press Ctrl+C to quit.\n")

    try:
        while True:
            try:
                raw_input = input("Feedback > ").strip()
            except EOFError:
                # Handle non-interactive / piped input gracefully
                logger.info("EOF reached. Shutting down producer.")
                break

            if not raw_input:
                print("  [!] Empty input. Please enter some text.\n")
                continue

            message = build_message(raw_input)
            if message is None:
                print("  [!] Invalid message. Check logs for details.\n")
                continue

            send_message(producer, message)
            logger.info("Message queued | id=%s", message.feedback_id)
            print(f"  [✓] Sent | id={message.feedback_id} | timestamp={message.timestamp}\n")

    except KeyboardInterrupt:
        logger.info("Producer stopped by user (KeyboardInterrupt).")
        print("\nShutting down producer...")
    except KafkaError as exc:
        logger.error("Fatal Kafka error: %s", exc)
        raise
    finally:
        producer.flush()
        producer.close()
        logger.info("Kafka producer closed.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()