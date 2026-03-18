import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sentiment_analyzer as sa


class FakeSIA:
    def polarity_scores(self, text):
        if "love" in text.lower():
            return {"compound": 0.9, "pos": 0.8, "neu": 0.2, "neg": 0.0}
        if "hate" in text.lower():
            return {"compound": -0.7, "pos": 0.0, "neu": 0.3, "neg": 0.7}
        return {"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0}


def make_analyzer(monkeypatch):
    monkeypatch.setattr(sa.SentimentAnalyzer, "download_models", staticmethod(lambda: None))
    monkeypatch.setattr(sa, "SentimentIntensityAnalyzer", FakeSIA)
    return sa.SentimentAnalyzer(auto_download=False)


def test_analyze_positive(monkeypatch):
    analyzer = make_analyzer(monkeypatch)
    result = analyzer.analyze("I love this product")
    assert result["label"] == "Positive"
    assert result["compound_score"] == 0.9


def test_analyze_negative(monkeypatch):
    analyzer = make_analyzer(monkeypatch)
    result = analyzer.analyze("I hate this")
    assert result["label"] == "Negative"
    assert result["compound_score"] == -0.7


def test_analyze_neutral(monkeypatch):
    analyzer = make_analyzer(monkeypatch)
    result = analyzer.analyze("This is a table")
    assert result["label"] == "Neutral"


def test_analyze_empty_text(monkeypatch):
    analyzer = make_analyzer(monkeypatch)
    result = analyzer.analyze("   ")
    assert "error" in result


def test_batch_analyze(monkeypatch):
    analyzer = make_analyzer(monkeypatch)
    results = analyzer.batch_analyze(["love it", "hate it", "meh"])
    assert len(results) == 3
    assert [r.get("label") for r in results] == ["Positive", "Negative", "Neutral"]


def test_save_result(tmp_path):
    result = {"label": "Positive", "compound_score": 0.8}
    output = tmp_path / "out.json"
    ok = sa.SentimentAnalyzer.save_result(result, str(output))
    assert ok is True
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["label"] == "Positive"


def test_init_raises_when_backend_fails(monkeypatch):
    monkeypatch.setattr(sa.SentimentAnalyzer, "download_models", staticmethod(lambda: None))

    class BrokenSIA:
        def __init__(self):
            raise LookupError("missing vader")

    monkeypatch.setattr(sa, "SentimentIntensityAnalyzer", BrokenSIA)

    with pytest.raises(RuntimeError):
        sa.SentimentAnalyzer(auto_download=False)
