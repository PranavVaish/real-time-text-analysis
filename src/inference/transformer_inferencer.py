"""Inference wrapper for the fine-tuned MiniLM sentiment classifier."""

from dataclasses import dataclass
import time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src import config

@dataclass
class PredictionResult:
    """Sentiment prediction, class probabilities, confidence and latency."""

    sentiment: int      # decoded label: -1=negative | 0=neutral | 1=positive
    class_index: int    # raw model output index: 0=negative | 1=neutral | 2=positive
    label: str
    confidence: float
    prob_negative: float
    prob_neutral: float
    prob_positive: float
    latency_ms: float

class TransformerInferencer:
    """Load the saved transformer once and provide single-text predictions."""

    def __init__(self) -> None:

        self.device = torch.device(config.DEVICE)

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_SAVE_PATH
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_SAVE_PATH
        )

        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> PredictionResult:
        """
        Predict sentiment for a single text string.

        Returns:
            PredictionResult containing:
            - sentiment integer
            - label string
            - confidence
            - probabilities
            - latency in milliseconds
        """

        text = text.strip()

        # Handle empty input
        if not text:
            return PredictionResult(
                sentiment=1,
                label="neutral",
                confidence=1.0,
                prob_negative=0.0,
                prob_neutral=1.0,
                prob_positive=0.0,
                latency_ms=0.0,
            )

        start = time.perf_counter()

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=config.MAX_TOKEN_LENGTH,
        )

        encoded = {
            name: tensor.to(self.device)
            for name, tensor in encoded.items()
        }

        with torch.inference_mode():

            outputs = self.model(**encoded)

            logits = outputs.logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            class_index = int(
                torch.argmax(
                    probabilities,
                    dim=-1
                ).item()
            )

        # Ensure GPU work is completed before stopping timer
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        scores = (
            probabilities[0]
            .detach()
            .cpu()
            .tolist()
        )

        confidence = max(scores)

        return PredictionResult(
            sentiment=config.LABEL_DECODE[class_index],
            class_index=class_index,
            label=config.ID2LABEL[class_index],
            confidence=float(confidence),
            prob_negative=float(scores[0]),
            prob_neutral=float(scores[1]),
            prob_positive=float(scores[2]),
            latency_ms=latency_ms,
        )