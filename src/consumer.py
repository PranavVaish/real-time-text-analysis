"""
src/consumer.py
---------------
Kafka consumer for the raw_text topic.
Responsibilities: consume → parse JSON → validate → preprocess → ML inference → log.
# Added DB logic in this module.
"""
import json
import logging
import os
import re
import sys

import joblib
import nltk
import nltk.data
from storage.db_writer import init_db, insert_prediction
from dotenv import load_dotenv
from kafka import KafkaConsumer
from kafka.errors import KafkaError
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from pydantic import BaseModel, Field, ValidationError

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

KAFKA_BROKER        = os.getenv("KAFKA_BROKER",         "localhost:9092")
KAFKA_TOPIC         = os.getenv("KAFKA_TOPIC",          "raw_text")
KAFKA_GROUP_ID      = os.getenv("KAFKA_GROUP_ID",       "feedback-consumer-group-v2")
MODEL_PATH          = os.getenv("MODEL_PATH",           "models/sentiment_model.pkl")
VECTORIZER_PATH     = os.getenv("VECTORIZER_PATH",      "models/vectorizer.pkl")
LOG_LEVEL           = os.getenv("LOG_LEVEL",            "INFO")

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("consumer")


# ── Pydantic schema ───────────────────────────────────────────────────────────
class FeedbackMessage(BaseModel):
    feedback_id: str = Field(..., min_length=1, max_length=100)
    text: str        = Field(..., min_length=1, max_length=5000)
    source: str      = Field(..., min_length=1, max_length=100)
    timestamp: str   = Field(..., min_length=1)


# ── NLTK bootstrap ────────────────────────────────────────────────────────────
def _download_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt",                          "punkt"),
        ("tokenizers/punkt_tab",                      "punkt_tab"),
        ("corpora/stopwords",                         "stopwords"),
        ("corpora/wordnet",                           "wordnet"),
        ("taggers/averaged_perceptron_tagger",        "averaged_perceptron_tagger"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK resource: %s", name)
            nltk.download(name, quiet=True)


# ── NLP preprocessing (mirrors train_model.py exactly) ───────────────────────
_lemmatizer = WordNetLemmatizer()
_stop_words: set | None = None


def _get_stop_words() -> set:
    global _stop_words
    if _stop_words is None:
        _stop_words = set(stopwords.words("english"))
    return _stop_words


def _penn_to_wordnet(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess(text: str) -> str:
    """
    NLP pipeline (must stay identical to train_model.py):
      1. Lowercase
      2. Regex cleaning
      3. Tokenize
      4. Stopword removal
      5. POS-aware lemmatization
    NOTE: will be replaced by import from src.processing.preprocessing
          once that module is built in the next phase.
    """
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _get_stop_words() and len(t) > 1]
    tagged = nltk.pos_tag(tokens)
    tokens = [
        _lemmatizer.lemmatize(token, _penn_to_wordnet(tag))
        for token, tag in tagged
    ]
    return " ".join(tokens)


# ── Sentiment label mapping ───────────────────────────────────────────────────
LABEL_MAP = {
     1: "Positive",
     0: "Neutral",
    -1: "Negative",
}


# ── Artifact loader ───────────────────────────────────────────────────────────
def load_artifacts() -> tuple:
    """Load and return (model, vectorizer). Raises on failure."""
    logger.info("Loading model from %s", MODEL_PATH)
    try:
        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded successfully.")
    except FileNotFoundError:
        logger.critical("Model file not found at %s. Run train_model.py first.", MODEL_PATH)
        raise
    except Exception as exc:
        logger.critical("Failed to load model: %s", exc)
        raise

    logger.info("Loading vectorizer from %s", VECTORIZER_PATH)
    try:
        vectorizer = joblib.load(VECTORIZER_PATH)
        logger.info("Vectorizer loaded successfully.")
    except FileNotFoundError:
        logger.critical("Vectorizer file not found at %s. Run train_model.py first.", VECTORIZER_PATH)
        raise
    except Exception as exc:
        logger.critical("Failed to load vectorizer: %s", exc)
        raise

    return model, vectorizer


# ── ML inference ──────────────────────────────────────────────────────────────
def predict_sentiment(text: str, model, vectorizer) -> str:
    """
    Preprocess → vectorize → predict.
    Returns a human-readable sentiment label.
    """
    clean = preprocess(text)
    if not clean.strip():
        logger.warning("Text is empty after preprocessing. Defaulting to Neutral.")
        return "Neutral"

    features = vectorizer.transform([clean])

    # 🔥 Use probability instead of direct prediction
    probs = model.predict_proba(features)[0]
    classes = model.classes_

    max_prob = probs.max()
    pred_class = classes[probs.argmax()]

    if max_prob < 0.60:
        sentiment = "Neutral"
    elif pred_class == -1 and max_prob < 0.70:
        sentiment = "Neutral"
    else:
        sentiment = LABEL_MAP.get(int(pred_class), "Unknown")

    logger.info(
        "Inference | class=%s confidence=%.3f sentiment=%s",
        pred_class,
        max_prob,
        sentiment,
    )
    return sentiment


# ── Safe JSON parser ──────────────────────────────────────────────────────────
def parse_message(raw_bytes: bytes) -> dict | None:
    try:
        return json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.error("JSON parse failed: %s", exc)
        return None


# ── Schema validator ──────────────────────────────────────────────────────────
def validate_message(data: dict) -> FeedbackMessage | None:
    try:
        return FeedbackMessage(**data)
    except ValidationError as exc:
        logger.error("Schema validation failed: %s", exc)
        return None


# ── Consumer factory ──────────────────────────────────────────────────────────
def build_consumer() -> KafkaConsumer:
    logger.info("Connecting to Kafka broker at %s (topic: %s)", KAFKA_BROKER, KAFKA_TOPIC)
    try:
        consumer = KafkaConsumer(
            KAFKA_TOPIC,
            bootstrap_servers=KAFKA_BROKER,
            group_id=None,
            auto_offset_reset="latest",
            enable_auto_commit=False,
            value_deserializer=None,
            consumer_timeout_ms=-1,
        )
        consumer.subscribe([KAFKA_TOPIC])
        logger.info("Kafka consumer connected successfully.")
        return consumer
    except KafkaError as exc:
        logger.critical("Failed to connect to Kafka: %s", exc)
        raise


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    """Main consumer loop: consume → parse → validate → preprocess → infer → log."""
    _download_nltk_resources()
    model, vectorizer = load_artifacts()
    consumer          = build_consumer()
    init_db()
    logger.info("Database initialized.")
    logger.info("Listening for messages on topic '%s' ...", KAFKA_TOPIC)

    try:
        for record in consumer:
            logger.debug(
                "Raw record received | partition=%s offset=%s",
                record.partition,
                record.offset,
            )

            # Step 1: parse JSON
            data = parse_message(record.value)
            if data is None:
                logger.warning("Skipping unparseable message at offset %s.", record.offset)
                continue

            # Step 2: validate schema
            message = validate_message(data)
            if message is None:
                logger.warning("Skipping invalid message at offset %s.", record.offset)
                continue

            logger.info(
                "Message received | id=%s source=%s timestamp=%s",
                message.feedback_id,
                message.source,
                message.timestamp,
            )

            # Step 3: ML inference
            sentiment = predict_sentiment(message.text, model, vectorizer)
            insert_prediction(
                message.feedback_id,
                message.text,
                sentiment,
                message.timestamp
            )
            # Step 4: output
            print(
                f"\nInput : {message.text}\n"
                f"Output: Sentiment: {sentiment}\n"
                f"────────────────────────────────────────"
            )
            logger.info(
                "Result | id=%s sentiment=%s",
                message.feedback_id,
                sentiment,
            )

    except KeyboardInterrupt:
        logger.info("Consumer stopped by user (KeyboardInterrupt).")
    except KafkaError as exc:
        logger.error("Kafka error during consumption: %s", exc)
        raise
    finally:
        consumer.close()
        logger.info("Kafka consumer closed.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()