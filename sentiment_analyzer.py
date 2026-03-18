"""Simple sentiment analysis utility using NLTK VADER.

This module preserves the original script behavior while improving reliability,
error handling, and testability.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    """Wrapper around NLTK's VADER sentiment analyzer."""

    def __init__(self, auto_download: bool = True):
        self.sia: Optional[SentimentIntensityAnalyzer] = None

        if auto_download:
            self.download_models()

        # Initialize the analyzer
        try:
            self.sia = SentimentIntensityAnalyzer()
        except LookupError as exc:
            raise RuntimeError(
                "NLTK VADER lexicon is missing. Run nltk.download('vader_lexicon')."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize sentiment analyzer: {exc}") from exc

    @staticmethod
    def download_models() -> None:
        """Download required NLTK resources if missing."""
        print("[i] Checking for NLP model downloads...")

        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            print("[!] Downloading VADER Lexicon (Vocabulary)...")
            try:
                nltk.download("vader_lexicon", quiet=True)
            except Exception as exc:  # pragma: no cover - print path only
                print(f"[-] Could not download NLTK data automatically: {exc}")

    def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze text sentiment.

        Returns keys compatible with the original script:
        - label, compound_score, positive, neutral, negative, text
        - on invalid text/errors: includes error and score placeholders
        """
        if not isinstance(text, str) or not text.strip():
            return {
                "error": "No text provided",
                "compound": None,
                "neg": 0,
                "neu": 0,
                "pos": 0,
            }

        if self.sia is None:
            return {
                "error": "Analyzer is not initialized",
                "compound": None,
                "neg": 0,
                "neu": 0,
                "pos": 0,
            }

        try:
            scores = self.sia.polarity_scores(text)
            compound = scores.get("compound", 0.0)

            if compound >= 0.05:
                label = "Positive"
            elif compound <= -0.05:
                label = "Negative"
            else:
                label = "Neutral"

            return {
                "text": text,
                "label": label,
                "compound_score": round(compound, 2),
                "positive": scores.get("pos", 0.0),
                "neutral": scores.get("neu", 0.0),
                "negative": scores.get("neg", 0.0),
            }

        except Exception as exc:
            return {
                "error": str(exc),
                "compound": None,
                "neg": 0,
                "neu": 0,
                "pos": 0,
            }

    @staticmethod
    def save_result(result: Dict[str, Any], filename: Optional[str] = None) -> bool:
        """Save analysis output to a JSON file.

        If no filename is provided, creates sentiment_YYYYMMDD_HHMMSS.json in CWD.
        """
        if not filename:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"sentiment_{timestamp}.json"

        try:
            output_path = Path(filename)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(result, indent=4), encoding="utf-8")
            return True
        except Exception as exc:
            print(f"[-] Failed to save result: {exc}")
            return False

    def batch_analyze(self, texts_list: Iterable[str]) -> List[Dict[str, Any]]:
        """Analyze each text item and return a list of results."""
        if texts_list is None:
            return []

        items = list(texts_list)
        results: List[Dict[str, Any]] = []

        for i, text in enumerate(items, 1):
            print(f"[+] Analyzing {i}/{len(items)}...")
            results.append(self.analyze(text))

        return results


def main() -> None:
    analyzer = SentimentAnalyzer()

    print("--- Sentiment Analyzer ---")
    print("Enter a text snippet (or type 'exit' to finish):")
    print("Example: 'I absolutely love this product!'")

    while True:
        try:
            text = input("\nText: ")
        except EOFError:
            print("\n--- Analysis Complete ---")
            break

        if text.lower() == "exit":
            print("\n--- Analysis Complete ---")
            break

        if not text.strip():
            continue

        result = analyzer.analyze(text)

        print("\nResult:")
        print(f"  Label: {result.get('label', 'Error')}")
        print(f"  Compound Score: {result.get('compound_score', 'N/A')}")
        print("  (Scores > 0.05 are Positive, < -0.05 are Negative)")

        save = input("\nSave to log file? (y/n): ").strip().lower()
        if save == "y":
            analyzer.save_result(result)


if __name__ == "__main__":
    main()
