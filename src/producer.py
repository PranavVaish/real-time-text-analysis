"""
src/producer.py
─────────────────────────────────────────────────────────────────────────────
Kafka producer for the customer_feedback topic.

Responsibilities:
  - Read terminal input from the user
  - Build + validate a FeedbackMessage (Pydantic)
  - Serialize to JSON and send to Kafka synchronously
  - No ML, no DB logic in this module

Run:
    python -m src.producer
"""

import json
import uuid
from datetime import datetime, timezone

from kafka import KafkaProducer
from kafka.errors import KafkaError
from pydantic import ValidationError

from src import config
from src.schemas import FeedbackMessage

logger = config.get_logger(__name__)


# ── Message builder ───────────────────────────────────────────────────────────
def build_message(text: str) -> FeedbackMessage | None:
    """
    Construct and validate a FeedbackMessage from raw terminal input.

    Args:
        text: Raw string typed by the user.

    Returns:
        Validated FeedbackMessage, or None if validation fails.
    """
    try:
        return FeedbackMessage(
            feedback_id=str(uuid.uuid4()),
            text=text.strip(),
            source=config.PRODUCER_SOURCE,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except ValidationError as exc:
        logger.error("Message validation failed: %s", exc)
        return None


# ── Producer factory ──────────────────────────────────────────────────────────
def build_producer() -> KafkaProducer:
    """
    Create and return a configured KafkaProducer.

    Uses config.KAFKA_BOOTSTRAP_SERVERS (set via KAFKA_BOOTSTRAP_SERVERS in .env).

    Returns:
        Connected KafkaProducer instance.

    Raises:
        KafkaError: If the broker is unreachable within max_block_ms.
    """
    logger.info("Connecting to Kafka broker at %s", config.KAFKA_BOOTSTRAP_SERVERS)
    try:
        producer = KafkaProducer(
            bootstrap_servers=config.KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks="all",          # wait for full broker acknowledgement
            retries=3,           # retry on transient failures
            max_block_ms=10_000, # raise after 10s if broker unreachable
        )
        logger.info("Kafka producer connected successfully.")
        return producer
    except KafkaError as exc:
        logger.critical("Failed to connect to Kafka: %s", exc)
        raise


# ── Send ──────────────────────────────────────────────────────────────────────
def send_message(producer: KafkaProducer, message: FeedbackMessage) -> None:
    """
    Send a validated FeedbackMessage to Kafka synchronously.

    Uses future.get(timeout=10) to block until broker acknowledgement,
    ensuring the message is confirmed delivered before returning.

    Args:
        producer: Active KafkaProducer instance.
        message:  Validated FeedbackMessage to send.

    Raises:
        KafkaError: On delivery failure after retries.
    """
    try:
        future = producer.send(
            config.KAFKA_TOPIC,
            value=message.model_dump(),
        )
        result = future.get(timeout=10)   # synchronous — blocks until ACK
        logger.info(
            "Delivered | topic=%s | partition=%s | offset=%s",
            result.topic,
            result.partition,
            result.offset,
        )
    except KafkaError as exc:
        logger.error("Kafka send error: %s", exc)
        raise


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    """
    Main producer loop: prompt terminal → build → validate → send.

    Reads one line of input per iteration. Stops on Ctrl+C or EOF
    (e.g. piped input from a file).
    """
    config.validate()
    producer = build_producer()

    logger.info(
        "Producer ready. Topic='%s' | Source='%s'",
        config.KAFKA_TOPIC,
        config.PRODUCER_SOURCE,
    )
    print("\nReal-Time Feedback Producer")
    print(f"Topic  : {config.KAFKA_TOPIC}")
    print(f"Source : {config.PRODUCER_SOURCE}")
    print("Type your feedback and press Enter. Ctrl+C to quit.\n")

    try:
        while True:
            try:
                raw_input = input("Feedback > ").strip()
            except EOFError:
                # Handle non-interactive / piped input gracefully
                logger.info("EOF reached. Shutting down producer.")
                break

            if not raw_input:
                print("  [!] Empty input — please enter some text.\n")
                continue

            message = build_message(raw_input)
            if message is None:
                print("  [!] Invalid message — check logs for details.\n")
                continue

            send_message(producer, message)
            logger.info("Sent | id=%s", message.feedback_id)
            print(
                f"  [✓] Sent | id={message.feedback_id} | "
                f"timestamp={message.timestamp}\n"
            )

    except KeyboardInterrupt:
        logger.info("Producer stopped by user (KeyboardInterrupt).")
        print("\nShutting down producer ...")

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