# Sentiment Analyzer (Audited)

Audited and improved version of `sentiment_analyzer.py` using NLTK VADER.

## What it does

- Classifies text as **Positive**, **Neutral**, or **Negative**.
- Returns sentiment scores and a rounded compound score.
- Supports single text analysis, batch analysis, and saving JSON logs.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python3 sentiment_analyzer.py
```

Example input:

```text
I absolutely love this product!
```

## Run checks

```bash
python3 -m py_compile sentiment_analyzer.py
pytest -q
```

## Notes

- Script auto-checks/downloads `vader_lexicon` when needed.
- Tests mock the NLTK backend to keep runs fast and offline.
