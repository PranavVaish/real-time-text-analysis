"""
src/consumer.py
─────────────────────────────────────────────────────────────────────────────
Kafka consumer for the customer_feedback topic.

Pipeline:
    consume → parse JSON → validate schema → [inference] → SQLite → log

Phase status:
    Phase 2 (current): inference is stubbed — all messages stored as Neutral (0).
    Phase 3:           stub block replaced by TransformerInferencer.predict().

The only code that changes in Phase 3 is the 4-line stub inside run().
Everything else — parsing, validation, storage, logging — is final.

Run:
    python -m src.consumer
"""

import json
from kafka import KafkaConsumer
from kafka.errors import KafkaError
from pydantic import ValidationError

from src import config
from src.storage.db__init import init_db
from src.storage.db_writer import PredictionRecord, write, close
from src.schemas import FeedbackMessage

from src.inference.transformer_inferencer import TransformerInferencer

logger = config.get_logger(__name__)


# ── Safe JSON parser ──────────────────────────────────────────────────────────
def parse_message(raw_bytes: bytes) -> dict | None:
    """
    Decode raw Kafka message bytes to a Python dict.

    Args:
        raw_bytes: Raw bytes from the Kafka record value.

    Returns:
        Parsed dict, or None on decode / JSON failure.
    """
    try:
        return json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.error("JSON parse failed: %s", exc)
        return None


# ── Schema validator ──────────────────────────────────────────────────────────
def validate_message(data: dict) -> FeedbackMessage | None:
    """
    Validate a parsed dict against the FeedbackMessage schema.

    Args:
        data: Dict from parse_message().

    Returns:
        Validated FeedbackMessage, or None on schema violation.
    """
    try:
        return FeedbackMessage(**data)
    except ValidationError as exc:
        logger.error("Schema validation failed: %s", exc)
        return None


# ── Consumer factory ──────────────────────────────────────────────────────────
def build_consumer() -> KafkaConsumer:
    """
    Create and return a configured KafkaConsumer.

    Settings:
        - group_id: from config — enables offset tracking across restarts
        - auto_offset_reset: from config (default: earliest)
        - enable_auto_commit: False — manual control; consumer never commits
          (stateless for sentiment processing — re-processing is safe)
        - value_deserializer: None — raw bytes, parsed manually in parse_message()

    Returns:
        Subscribed KafkaConsumer instance.

    Raises:
        KafkaError: If broker is unreachable.
    """
    logger.info(
        "Connecting to Kafka | broker=%s | topic=%s | group=%s",
        config.KAFKA_BOOTSTRAP_SERVERS,
        config.KAFKA_TOPIC,
        config.KAFKA_GROUP_ID,
    )
    try:
        consumer = KafkaConsumer(
            config.KAFKA_TOPIC,
            bootstrap_servers=config.KAFKA_BOOTSTRAP_SERVERS,
            group_id=config.KAFKA_GROUP_ID,
            auto_offset_reset=config.KAFKA_AUTO_OFFSET_RESET,
            enable_auto_commit=False,
            value_deserializer=None,   # raw bytes — parsed in parse_message()
            consumer_timeout_ms=-1,    # block indefinitely until messages arrive
        )
        logger.info("Kafka consumer connected and subscribed.")
        return consumer
    except KafkaError as exc:
        logger.critical("Failed to connect to Kafka: %s", exc)
        raise


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    """
    Main consumer loop: consume → parse → validate → infer → persist → log.

    Phase 2: inference is stubbed (Neutral placeholder).
    Phase 3: replace the stub block with TransformerInferencer calls.
    """
    config.validate()
    init_db()

    inferencer = TransformerInferencer()

    consumer = build_consumer()
    logger.info("Listening on topic '%s' ...", config.KAFKA_TOPIC)
    print(f"\nConsumer active | topic={config.KAFKA_TOPIC} | Ctrl+C to stop\n")

    try:
        for record in consumer:
            logger.debug(
                "Record received | partition=%s | offset=%s",
                record.partition,
                record.offset,
            )

            # ── Step 1: Parse JSON ────────────────────────────────────────────
            data = parse_message(record.value)
            if data is None:
                logger.warning("Skipping unparseable message at offset %s.", record.offset)
                continue

            # ── Step 2: Validate schema ───────────────────────────────────────
            message = validate_message(data)
            if message is None:
                logger.warning("Skipping invalid message at offset %s.", record.offset)
                continue

            logger.info(
                "Received | id=%s | source=%s | timestamp=%s",
                message.feedback_id,
                message.source,
                message.timestamp,
            )

            # ── Step 3: Inference ─────────────────────────────────────────────
            result = inferencer.predict(message.text)

            prob_neg = result.prob_negative
            prob_neu = result.prob_neutral
            prob_pos = result.prob_positive
            latency_ms = result.latency_ms
            # ── Step 4: Persist to SQLite ─────────────────────────────────────
            prediction = PredictionRecord(
                raw_text      = message.text,
                sentiment     = result.class_index,  # pass raw 0/1/2 index
                prob_negative = prob_neg,
                prob_neutral  = prob_neu,
                prob_positive = prob_pos,
                latency_ms    = latency_ms,
            )
            row_id = write(prediction)

            # ── Step 5: Output ────────────────────────────────────────────────
            label = result.label
            confidence = result.confidence
            print(
                f"\nInput  : {message.text}\n"
                f"Output : {label}"
                f" ({confidence:.1%}) "
                f"(latency={latency_ms:.1f}ms | row={row_id})\n"
                f"{'─' * 60}"
            )   
            logger.info(
                "Result | id=%s | sentiment=%s | confidence=%.2f | latency=%.1fms | row=%d",
                message.feedback_id,
                label,
                confidence,
                latency_ms,
                row_id,
            )

    except KeyboardInterrupt:
        logger.info("Consumer stopped by user (KeyboardInterrupt).")
        print("\nShutting down consumer ...")

    except KafkaError as exc:
        logger.error("Kafka error during consumption: %s", exc)
        raise

    finally:
        consumer.close()
        close()
        logger.info("Consumer shut down cleanly.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()
