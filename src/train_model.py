"""
src/train_model.py
------------------
Offline training script.
Pipeline: load CSV → preprocess → TF-IDF → Logistic Regression → save artifacts.
Run once before starting the consumer.
"""

import logging
import os
import re
import sys

import joblib
import nltk
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV  # 🔥 add import at top
from dotenv import load_dotenv
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

DATASET_PATH   = os.getenv("DATASET_PATH", "Twitter_Data.csv")
MODEL_PATH     = os.getenv("MODEL_PATH",   "models/sentiment_model.pkl")
VECTORIZER_PATH = os.getenv("VECTORIZER_PATH", "models/vectorizer.pkl")
LOG_LEVEL      = os.getenv("LOG_LEVEL", "INFO")

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("train_model")

# ── NLTK resource bootstrap ───────────────────────────────────────────────────
def download_nltk_resources() -> None:
    """Ensure required NLTK corpora are present."""
    resources = [
        ("tokenizers/punkt",         "punkt"),
        ("tokenizers/punkt_tab",     "punkt_tab"),
        ("corpora/stopwords",        "stopwords"),
        ("corpora/wordnet",          "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"), # <-- Added this line
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK resource: %s", name)
            nltk.download(name, quiet=True)

# ── NLP helpers ───────────────────────────────────────────────────────────────
_lemmatizer  = WordNetLemmatizer()
_stop_words  = None   # lazy-loaded after NLTK download


def _get_stop_words() -> set:
    global _stop_words
    if _stop_words is None:
        _stop_words = set(stopwords.words("english"))
    return _stop_words


def _penn_to_wordnet(tag: str) -> str:
    """Map a Penn Treebank POS tag to a WordNet POS constant."""
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN   # default


def preprocess(text: str) -> str:
    """
    Full NLP preprocessing pipeline:
      1. Lowercase
      2. Regex cleaning (remove punctuation / special chars)
      3. Tokenize
      4. Stopword removal
      5. POS-aware lemmatization (WordNet)
    """
    # 1. Lowercase
    text = text.lower()

    # 2. Remove non-alphabetic characters
    text = re.sub(r"[^a-z\s]", "", text)

    # 3. Tokenize
    tokens = word_tokenize(text)

    # 4. Stopword removal
    stop_words = _get_stop_words()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]

    # 5. POS tagging + lemmatization
    pos_tags = nltk.pos_tag(tokens)
    tokens   = [
        _lemmatizer.lemmatize(token, _penn_to_wordnet(tag))
        for token, tag in pos_tags
    ]

    return " ".join(tokens)


# ── Data loading ──────────────────────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the CSV dataset."""
    logger.info("Loading dataset from %s", path)
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        logger.critical("Dataset not found at %s", path)
        raise
    except Exception as exc:
        logger.critical("Failed to read dataset: %s", exc)
        raise

    required_columns = {"text", "sentiment"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # Drop rows with null text or sentiment
    before = len(df)
    df = df.dropna(subset=["text", "sentiment"])
    after  = len(df)
    if before != after:
        logger.warning("Dropped %d rows with null values.", before - after)

    # Validate sentiment labels
    valid_labels = {1, 0, -1}
    invalid_mask = ~df["sentiment"].isin(valid_labels)
    if invalid_mask.any():
        logger.warning("Dropping %d rows with invalid sentiment labels.", invalid_mask.sum())
        df = df[~invalid_mask]

    logger.info("Dataset loaded: %d samples | label distribution: %s",
                len(df), df["sentiment"].value_counts().to_dict())
    return df


# ── Preprocessing step ────────────────────────────────────────────────────────
def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply NLP preprocessing to all text rows."""
    logger.info("Preprocessing text corpus ...")
    df = df.copy()
    df["clean_text"] = df["text"].astype(str).apply(preprocess)

    # Drop rows where preprocessing produced empty strings
    empty_mask = df["clean_text"].str.strip() == ""
    if empty_mask.any():
        logger.warning("Dropping %d rows with empty text after preprocessing.", empty_mask.sum())
        df = df[~empty_mask]

    logger.info("Preprocessing complete. %d samples remain.", len(df))
    return df


# ── Feature extraction ────────────────────────────────────────────────────────
def build_vectorizer() -> TfidfVectorizer:
    """Return a configured TF-IDF vectorizer."""
    return TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 3),   # 🔥 BIG upgrade (captures phrases)
    analyzer="word",
    min_df=3,
    max_df=0.85,
    sublinear_tf=True,
    )

# ── Model training ────────────────────────────────────────────────────────────
def train(X_train, y_train):
    """Train and return a calibrated Logistic Regression classifier."""
    logger.info("Training Logistic Regression model with calibration...")

    # Base model
    base_model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        C=3.0,
        solver="lbfgs"
    )

    # 🔥 Wrap with calibration
    model = CalibratedClassifierCV(
        base_model,
        method="sigmoid",
        cv=3
    )

    model.fit(X_train, y_train)

    logger.info("Calibrated model training complete.")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(model, vectorizer, X_test, y_test) -> None:
    """Log a classification report on the test split."""
    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_tfidf)
    report = classification_report(
        y_test, y_pred,
        target_names=["negative (-1)", "neutral (0)", "positive (1)"],
        zero_division=0,
    )
    logger.info("Classification Report:\n%s", report)
    print("\n── Classification Report ──────────────────────────────")
    print(report)


# ── Artifact persistence ──────────────────────────────────────────────────────
def save_artifacts(model, vectorizer) -> None:
    """Persist trained model and vectorizer to disk."""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    joblib.dump(model,      MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    joblib.dump(vectorizer, VECTORIZER_PATH)
    logger.info("Vectorizer saved to %s", VECTORIZER_PATH)


# ── Orchestrator ──────────────────────────────────────────────────────────────
def run() -> None:
    """Full training pipeline."""
    download_nltk_resources()

    # 1. Load
    df = load_dataset(DATASET_PATH)

    # 2. Preprocess
    df = preprocess_dataset(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"],
    )
    logger.info("Train/test split: %d train | %d test", len(X_train), len(X_test))

    # 4. Vectorize
    logger.info("Fitting TF-IDF vectorizer (max_features=5000) ...")
    vectorizer = build_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    logger.info("Vectorization complete. Feature matrix shape: %s", X_train_tfidf.shape)

    # 5. Train
    model = train(X_train_tfidf, y_train)

    # 6. Evaluate
    evaluate(model, vectorizer, X_test, y_test)

    # 7. Save
    save_artifacts(model, vectorizer)

    logger.info("Training pipeline finished successfully.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()