"""
src/config.py
─────────────────────────────────────────────────────────────────────────────
Central configuration module.

All environment variables are read exactly once here.
Every other module imports from config — never from os.environ directly.
This ensures:
  - One place to change defaults
  - Type-safe access (int/float casts happen here, not scattered across files)
  - Easy mocking in tests (patch config attributes, not env vars)
"""

import logging
import os
import sys
from pathlib import Path

import torch
from dotenv import load_dotenv

# ── Load .env ─────────────────────────────────────────────────────────────────
# Searches upward from CWD; safe to call multiple times (idempotent)
load_dotenv()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _get(key: str, default: str) -> str:
    return os.getenv(key, default)


def _get_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError as exc:
        raise ValueError(f"[config] {key} must be an integer. Got: {os.getenv(key)!r}") from exc


def _get_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError as exc:
        raise ValueError(f"[config] {key} must be a float. Got: {os.getenv(key)!r}") from exc


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key, str(default)).strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    raise ValueError(f"[config] {key} must be a boolean. Got: {raw!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
DATASET_PATH: str       = _get("DATASET_PATH",      "data/final_dataset_v4/train.parquet")
VALIDATION_DATASET_PATH: str  = _get("VALIDATION_DATASET_PATH", "data/final_dataset_v4/validation.parquet")
TEST_DATASET_PATH: str  = _get("TEST_DATASET_PATH", "data/final_dataset_v4/test.parquet")

# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
MODEL_CHECKPOINT: str   = _get("MODEL_CHECKPOINT",  "sentence-transformers/all-MiniLM-L6-v2")
MODEL_SAVE_PATH: str    = _get("MODEL_SAVE_PATH",   "models/transformer")

# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────────────────────────────────────────
MAX_TOKEN_LENGTH: int   = _get_int("MAX_TOKEN_LENGTH", 256)

# ─────────────────────────────────────────────────────────────────────────────
# Device  (resolved once at import time)
# ─────────────────────────────────────────────────────────────────────────────
# DEVICE env var: "auto" | "cuda" | "cpu"
# "auto" picks CUDA when available — no code changes needed between GPU/CPU runs.
_device_pref: str = _get("DEVICE", "auto").strip().lower()

if _device_pref == "auto":
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
elif _device_pref in {"cuda", "cpu"}:
    if _device_pref == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError(
            "DEVICE=cuda requested but torch.cuda.is_available() is False. "
            "Check your CUDA installation or set DEVICE=cpu."
        )
    DEVICE = _device_pref
else:
    raise ValueError(f"DEVICE must be 'auto', 'cuda', or 'cpu'. Got: {_device_pref!r}")

# fp16 only makes sense on CUDA; force False on CPU to avoid AMP errors
FP16: bool = _get_bool("FP16", True) and DEVICE == "cuda"

# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
NUM_LABELS: int                 = _get_int("NUM_LABELS",            3)
NUM_TRAIN_EPOCHS: int           = _get_int("NUM_TRAIN_EPOCHS",      6)
TRAIN_BATCH_SIZE: int           = _get_int("TRAIN_BATCH_SIZE",      16)
EVAL_BATCH_SIZE: int            = _get_int("EVAL_BATCH_SIZE",       32)
LEARNING_RATE: float            = _get_float("LEARNING_RATE",       2e-5)
WEIGHT_DECAY: float             = _get_float("WEIGHT_DECAY",        0.01)
WARMUP_RATIO: float             = _get_float("WARMUP_RATIO",        0.06)
GRADIENT_ACCUMULATION_STEPS: int= _get_int("GRADIENT_ACCUMULATION_STEPS",2)
FREEZE_LAYERS: int              = _get_int("FREEZE_LAYERS",         0)
LABEL_SMOOTHING_FACTOR: float   = _get_float("LABEL_SMOOTHING_FACTOR",0.1)
EVAL_STRATEGY: str              = _get("EVAL_STRATEGY",             "epoch")
SAVE_STRATEGY: str              = _get("SAVE_STRATEGY",             "epoch")
LOAD_BEST_MODEL_AT_END: bool    = _get_bool("LOAD_BEST_MODEL_AT_END", True)
EARLY_STOPPING_PATIENCE: int    = _get_int("EARLY_STOPPING_PATIENCE", 2)
# TEST_SPLIT_SIZE: float          = _get_float("TEST_SPLIT_SIZE",     0.2)
RANDOM_SEED: int                = _get_int("RANDOM_SEED",           42)
LOGGING_STEPS: int              = _get_int("LOGGING_STEPS",         50)
# ─────────────────────────────────────────────────────────────────────────────
# Label mapping  (model output index → sentiment integer)
# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace Trainer requires labels in [0, num_labels).
# The dataset uses {-1, 0, 1}. We map:
#   -1 → 0  (negative)
#    0 → 1  (neutral)
#   +1 → 2  (positive)
LABEL_ENCODE: dict[int, int] = {
    0:0,
    1:1,
    2:2
}
LABEL_DECODE: dict[int, int] = {0: -1, 1: 0, 2: 1}
ID2LABEL: dict[int, str]     = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID: dict[str, int]     = {"negative": 0, "neutral": 1, "positive": 2}

# ─────────────────────────────────────────────────────────────────────────────
# Kafka
# ─────────────────────────────────────────────────────────────────────────────
KAFKA_BOOTSTRAP_SERVERS: str  = _get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC: str              = _get("KAFKA_TOPIC",             "customer_feedback")
KAFKA_GROUP_ID: str           = _get("KAFKA_GROUP_ID",          "sentiment_consumer_group")
KAFKA_AUTO_OFFSET_RESET: str  = _get("KAFKA_AUTO_OFFSET_RESET", "earliest")
PRODUCER_SOURCE: str = _get("PRODUCER_SOURCE", "terminal")
# ─────────────────────────────────────────────────────────────────────────────
# SQLite
# ─────────────────────────────────────────────────────────────────────────────
SQLITE_DB_PATH: str = _get("SQLITE_DB_PATH", "data/feedback.db")

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
LOG_LEVEL: str          = _get("LOG_LEVEL",          "INFO")
TRAINING_LOG_FILE: str  = _get("TRAINING_LOG_FILE",  "logs/training.log")


# ─────────────────────────────────────────────────────────────────────────────
# Logging factory
# ─────────────────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger writing to both stdout and the training log file.
    Call this once per module:  logger = config.get_logger(__name__)
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured — avoid duplicate handlers on re-import
        return logger

    level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── stdout handler ────────────────────────────────────────────────────────
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # ── file handler ──────────────────────────────────────────────────────────
    log_path = Path(TRAINING_LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Startup validation
# ─────────────────────────────────────────────────────────────────────────────
def validate() -> None:
    """
    Lightweight sanity-check on critical config values.
    Call at the top of any entry-point script (train, consumer, etc.)
    to surface misconfiguration early rather than mid-run.
    """
    _log = get_logger("config.validate")
    errors: list[str] = []

    if NUM_LABELS != 3:
        errors.append(f"NUM_LABELS must be 3, got {NUM_LABELS}")

    # if not (0.0 < TEST_SPLIT_SIZE < 1.0):
    #     errors.append(f"TEST_SPLIT_SIZE must be in (0, 1), got {TEST_SPLIT_SIZE}")

    if not (0.0 < LEARNING_RATE < 1.0):
        errors.append(f"LEARNING_RATE looks wrong: {LEARNING_RATE}")

    if EARLY_STOPPING_PATIENCE < 1:
        errors.append(f"EARLY_STOPPING_PATIENCE must be >= 1, got {EARLY_STOPPING_PATIENCE}")

    if LABEL_ENCODE.keys() != {0, 1, 2}:
        errors.append("LABEL_ENCODE must map exactly {0, 1, 2}")

    if DEVICE not in {"cuda", "cpu"}:
        errors.append(f"DEVICE must be 'cuda' or 'cpu' after resolution, got {DEVICE!r}")
    
    if errors:
        for err in errors:
            _log.critical("Config error: %s", err)
        raise ValueError(f"Configuration validation failed with {len(errors)} error(s).")
    # Log resolved device info
    cuda_info = ""
    if DEVICE == "cuda":
        cuda_info = (
            f" | GPU={torch.cuda.get_device_name(0)}"
            f" | VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB"
            f" | fp16={FP16}"
        )
    _log.info(
        "Configuration validated. MODEL_CHECKPOINT=%s | MAX_TOKEN_LENGTH=%d | DEVICE=%s%s",
        MODEL_CHECKPOINT, MAX_TOKEN_LENGTH, DEVICE, cuda_info,
    )