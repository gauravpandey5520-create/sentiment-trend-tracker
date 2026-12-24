"""Sentiment scorers: Hugging Face transformers (default) with a VADER fallback."""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from sentiment_tracker.config import DEFAULT_MODEL, VADER_MODEL
from sentiment_tracker.models import SentimentResult

logger = logging.getLogger(__name__)

NEUTRAL_RESULT = SentimentResult("neutral", 0.0, 0.0, 1.0, 0.0)
_GENERIC_LABEL_RE = re.compile(r"^label_(\d+)$")
_GENERIC_LABEL_ORDER = {
    2: ("negative", "positive"),
    3: ("negative", "neutral", "positive"),
}


class Scorer(ABC):
    """Interface for sentiment scorers: a ``name`` (stored with every score) and ``score()``."""

    name: str

    @abstractmethod
    def score(self, texts: Sequence[str]) -> list[SentimentResult]:
        """Score each text; the result list has the same length and order as ``texts``."""


def result_from_probs(p_pos: float, p_neu: float, p_neg: float) -> SentimentResult:
    """Build a result: label = argmax, net score = P(positive) - P(negative) clipped to [-1, 1]."""
    probs = {"positive": float(p_pos), "neutral": float(p_neu), "negative": float(p_neg)}
    label = max(probs, key=probs.__getitem__)
    net = max(-1.0, min(1.0, probs["positive"] - probs["negative"]))
    return SentimentResult(label, net, probs["positive"], probs["neutral"], probs["negative"])


def canonical_label(label: str) -> str | None:
    """Map label spellings such as ``Positive``/``NEG``/``neutral`` to canonical names."""
    value = str(label).strip().lower()
    for prefix, canonical in (("pos", "positive"), ("neg", "negative"), ("neu", "neutral")):
        if value.startswith(prefix):
            return canonical
    return None


def build_label_map(id2label: Mapping[Any, str]) -> dict[str, str]:
    """Map a model's output labels (from ``config.id2label``) to positive/neutral/negative.

    Named labels are matched by prefix; generic ``LABEL_n`` labels are interpreted as
    negative/neutral/positive (3 classes) or negative/positive (2 classes).
    """
    names = [str(name) for name in id2label.values()]
    mapping = {name: canonical_label(name) for name in names}
    if names and all(mapping.values()):
        return {name: canon for name, canon in mapping.items() if canon}
    matches = [_GENERIC_LABEL_RE.match(name.lower()) for name in names]
    order = _GENERIC_LABEL_ORDER.get(len(names))
    if order and all(matches):
        numbers = {name: int(match.group(1)) for name, match in zip(names, matches, strict=True)}
        if sorted(numbers.values()) == list(range(len(names))):
            return {name: order[number] for name, number in numbers.items()}
    raise ValueError(f"cannot map model labels {sorted(names)} to positive/neutral/negative")


class TransformerScorer(Scorer):
    """Scores texts with a Hugging Face ``text-classification`` pipeline (all label scores)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        batch_size: int = 32,
        *,
        max_length: int = 512,
        device: int | str | None = None,
        pipe: Any | None = None,
    ) -> None:
        self.name = model_id
        self.batch_size = max(1, int(batch_size))
        self._pipe = pipe if pipe is not None else self._load_pipeline(model_id, device)
        self.label_map = build_label_map(self._pipe.model.config.id2label)
        tokenizer_max = getattr(getattr(self._pipe, "tokenizer", None), "model_max_length", None)
        if isinstance(tokenizer_max, int) and 0 < tokenizer_max < max_length:
            max_length = tokenizer_max
        self.max_length = max_length

    @staticmethod
    def _load_pipeline(model_id: str, device: int | str | None) -> Any:
        try:
            from transformers import pipeline
            from transformers.utils import logging as hf_logging
        except ImportError as exc:
            raise RuntimeError(
                "transformers/torch are not installed - install requirements.txt "
                "or use the 'vader' model"
            ) from exc
        hf_logging.set_verbosity_error()  # hide load reports such as unused pooler weights
        # Don't start transformers' background download of bot-converted safetensors weights
        # for .bin-only repos (it fetches the whole model again just to cache it).
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        kwargs: dict[str, Any] = {"model": model_id, "top_k": None}
        if device is not None:
            kwargs["device"] = device
        return pipeline("text-classification", **kwargs)

    def _to_result(self, output: Any) -> SentimentResult:
        items = [output] if isinstance(output, Mapping) else list(output)
        probs = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for item in items:
            canonical = self.label_map.get(str(item["label"]))
            if canonical:
                probs[canonical] += float(item["score"])
        return result_from_probs(probs["positive"], probs["neutral"], probs["negative"])

    def score(self, texts: Sequence[str]) -> list[SentimentResult]:
        """Score texts in batches; empty texts are neutral without running the model."""
        results: list[SentimentResult] = [NEUTRAL_RESULT] * len(texts)
        todo = [i for i, text in enumerate(texts) if text and text.strip()]
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start : start + self.batch_size]
            outputs = self._pipe(
                [texts[i] for i in chunk],
                batch_size=self.batch_size,
                truncation=True,
                max_length=self.max_length,
            )
            if len(outputs) != len(chunk):
                raise RuntimeError(f"model returned {len(outputs)} results for {len(chunk)} texts")
            for index, output in zip(chunk, outputs, strict=True):
                results[index] = self._to_result(output)
        return results


class VaderScorer(Scorer):
    """Lexicon-based VADER scorer: compound score is the net score (+-0.05 neutral band)."""

    name = VADER_MODEL

    def __init__(self, threshold: float = 0.05, max_chars: int = 5000) -> None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self._analyzer = SentimentIntensityAnalyzer()
        self.threshold = threshold
        self.max_chars = max_chars
        self.fallback_reason: str | None = None

    def score(self, texts: Sequence[str]) -> list[SentimentResult]:
        """Score each text with VADER's compound polarity."""
        results = []
        for text in texts:
            if not text or not text.strip():
                results.append(NEUTRAL_RESULT)
                continue
            scores = self._analyzer.polarity_scores(text[: self.max_chars])
            compound = float(scores["compound"])
            if compound >= self.threshold:
                label = "positive"
            elif compound <= -self.threshold:
                label = "negative"
            else:
                label = "neutral"
            results.append(
                SentimentResult(label, compound, scores["pos"], scores["neu"], scores["neg"])
            )
        return results


def get_scorer(spec: str = "auto", *, batch_size: int = 32, fallback: bool | None = None) -> Scorer:
    """Create a scorer from ``"auto"``, ``"vader"`` or a Hugging Face model id.

    ``"auto"`` loads the default transformer and falls back to VADER (logging a warning and
    setting ``fallback_reason``) if it cannot be loaded. Explicit model ids raise on failure
    unless ``fallback=True``.
    """
    key = (spec or "auto").strip()
    if key.lower() == VADER_MODEL:
        return VaderScorer()
    is_auto = key.lower() == "auto"
    model_id = DEFAULT_MODEL if is_auto else key
    allow_fallback = is_auto if fallback is None else fallback
    try:
        return TransformerScorer(model_id, batch_size=batch_size)
    except Exception as exc:
        if not allow_fallback:
            raise
        reason = (
            f"Could not load transformer model '{model_id}' ({type(exc).__name__}: {exc}). "
            "Falling back to VADER."
        )
        logger.warning(reason)
        scorer = VaderScorer()
        scorer.fallback_reason = reason
        return scorer
