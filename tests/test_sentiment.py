from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from sentiment_tracker import sentiment
from sentiment_tracker.config import DEFAULT_MODEL
from sentiment_tracker.models import SentimentResult
from sentiment_tracker.sentiment import (
    TransformerScorer,
    VaderScorer,
    build_label_map,
    get_scorer,
    result_from_probs,
)

CARDIFF_LABELS = {0: "negative", 1: "neutral", 2: "positive"}


class FakePipeline:
    """Mimics a ``text-classification`` pipeline created with ``top_k=None``."""

    def __init__(
        self,
        id2label: dict[int, str],
        scores: dict[str, list[float]],
        *,
        legacy: bool = False,
        model_max_length: int | None = None,
    ) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=id2label))
        self.tokenizer = SimpleNamespace(model_max_length=model_max_length)
        self.scores = scores
        self.legacy = legacy
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, texts: list[str], **kwargs: Any) -> list[Any]:
        self.calls.append((list(texts), kwargs))
        outputs = []
        for text in texts:
            probs = self.scores[text]
            items = sorted(
                ({"label": self.model.config.id2label[i], "score": p} for i, p in enumerate(probs)),
                key=lambda item: item["score"],
                reverse=True,
            )
            outputs.append(items[0] if self.legacy else items)
        return outputs


@pytest.mark.parametrize(
    ("id2label", "expected"),
    [
        (CARDIFF_LABELS, {"negative": "negative", "neutral": "neutral", "positive": "positive"}),
        (
            {0: "positive", 1: "negative", 2: "neutral"},  # ProsusAI/finbert order
            {"positive": "positive", "negative": "negative", "neutral": "neutral"},
        ),
        (
            {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"},
        ),
        ({0: "LABEL_0", 1: "LABEL_1"}, {"LABEL_0": "negative", "LABEL_1": "positive"}),
        ({"0": "NEGATIVE", "1": "POSITIVE"}, {"NEGATIVE": "negative", "POSITIVE": "positive"}),
        ({0: "Neg", 1: "Neu", 2: "Pos"}, {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}),
    ],
)
def test_build_label_map(id2label: dict[Any, str], expected: dict[str, str]) -> None:
    assert build_label_map(id2label) == expected


@pytest.mark.parametrize(
    "id2label",
    [
        {0: "1 star", 1: "2 stars", 2: "3 stars", 3: "4 stars", 4: "5 stars"},
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2", 3: "LABEL_3"},
        {0: "positive", 1: "mixed"},
    ],
)
def test_build_label_map_rejects_unknown_labels(id2label: dict[int, str]) -> None:
    with pytest.raises(ValueError, match="cannot map"):
        build_label_map(id2label)


def test_result_from_probs_net_score_and_argmax() -> None:
    result = result_from_probs(0.7, 0.2, 0.1)
    assert result.label == "positive"
    assert result.net_score == pytest.approx(0.6)
    assert result_from_probs(0.1, 0.3, 0.6).label == "negative"
    assert result_from_probs(0.3, 0.4, 0.3).net_score == pytest.approx(0.0)


def test_transformer_scorer_maps_scores_and_batches() -> None:
    scores = {
        "great news": [0.05, 0.15, 0.80],
        "awful news": [0.70, 0.20, 0.10],
        "plain news": [0.10, 0.80, 0.10],
        "more news": [0.20, 0.30, 0.50],
        "last news": [0.60, 0.30, 0.10],
    }
    pipe = FakePipeline(CARDIFF_LABELS, scores)
    scorer = TransformerScorer("fake/model", batch_size=2, pipe=pipe)
    texts = ["great news", "", "awful news", "plain news", "   ", "more news", "last news"]

    results = scorer.score(texts)

    assert scorer.name == "fake/model"
    assert [r.label for r in results] == [
        "positive",
        "neutral",
        "negative",
        "neutral",
        "neutral",
        "positive",
        "negative",
    ]
    assert results[0] == SentimentResult("positive", pytest.approx(0.75), 0.80, 0.15, 0.05)
    assert results[2].net_score == pytest.approx(-0.6)
    assert results[1] == sentiment.NEUTRAL_RESULT  # empty texts never reach the model
    assert [len(batch) for batch, _ in pipe.calls] == [2, 2, 1]
    assert all(
        kwargs == {"batch_size": 2, "truncation": True, "max_length": 512}
        for _, kwargs in pipe.calls
    )


def test_transformer_scorer_two_class_model_and_legacy_output() -> None:
    pipe = FakePipeline({0: "NEGATIVE", 1: "POSITIVE"}, {"meh": [0.3, 0.7]}, legacy=True)
    result = TransformerScorer("binary", pipe=pipe).score(["meh"])[0]
    assert result.label == "positive"
    assert result.p_neu == 0.0
    # Legacy (top-1 dict) output only carries the winning label's probability.
    assert result.net_score == pytest.approx(0.7)


def test_transformer_scorer_respects_shorter_tokenizer_limit() -> None:
    pipe = FakePipeline(CARDIFF_LABELS, {"x": [0.2, 0.6, 0.2]}, model_max_length=128)
    scorer = TransformerScorer("short", pipe=pipe)
    scorer.score(["x"])
    assert pipe.calls[0][1]["max_length"] == 128


def test_vader_scores_real_text() -> None:
    scorer = VaderScorer()
    positive, negative, neutral, empty = scorer.score(
        [
            "I love this, it's fantastic and wonderful!",
            "This is terrible, awful and a total disaster.",
            "The meeting is on Tuesday.",
            "",
        ]
    )
    assert scorer.name == "vader"
    assert positive.label == "positive"
    assert positive.net_score > 0.5
    assert negative.label == "negative"
    assert negative.net_score < -0.5
    assert neutral.label == "neutral"
    assert neutral.net_score == pytest.approx(0.0)
    assert empty == sentiment.NEUTRAL_RESULT
    assert positive.p_pos + positive.p_neu + positive.p_neg == pytest.approx(1.0, abs=0.01)


def test_get_scorer_vader_and_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert isinstance(get_scorer("vader"), VaderScorer)
    assert isinstance(get_scorer("VADER"), VaderScorer)

    requested: list[str] = []

    def broken(model_id: str, **kwargs: Any) -> TransformerScorer:
        requested.append(model_id)
        raise OSError("model not found")

    monkeypatch.setattr(sentiment, "TransformerScorer", broken)
    with caplog.at_level(logging.WARNING, logger="sentiment_tracker.sentiment"):
        scorer = get_scorer("auto")
    assert isinstance(scorer, VaderScorer)
    assert requested == [DEFAULT_MODEL]
    assert "falling back to vader" in scorer.fallback_reason.lower()
    assert "model not found" in caplog.text

    with pytest.raises(OSError, match="model not found"):
        get_scorer("some/model")
    assert isinstance(get_scorer("some/model", fallback=True), VaderScorer)


def test_get_scorer_loads_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = FakePipeline(CARDIFF_LABELS, {"hi": [0.1, 0.2, 0.7]})
    monkeypatch.setattr(TransformerScorer, "_load_pipeline", staticmethod(lambda m, d: pipe))
    scorer = get_scorer("auto")
    assert isinstance(scorer, TransformerScorer)
    assert scorer.name == DEFAULT_MODEL
    assert scorer.score(["hi"])[0].label == "positive"
