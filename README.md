# SpamShield

[![CI](https://github.com/sudeept-max/spam-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/sudeept-max/spam-detector/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Live demo:** https://spamshield-t6e1.onrender.com — deployed from this repo on Render's free tier (it may sleep after inactivity and take a few seconds to wake). API docs: https://spamshield-t6e1.onrender.com/docs

A spam/ham classifier for SMS with a REST API, a CLI and a small dashboard. The part I care about most: every prediction comes with the words and signals that caused it, so you can sanity-check the model instead of trusting a score.

The project started as a Flask demo with 132 sample messages. This version retrains on the full UCI SMS Spam Collection, compares three models, tunes the decision threshold out-of-fold, and ships the same pipeline behind the API, CLI and UI.

## Results

Training data: 5,158 unique messages after cleaning (642 spam, 4,516 ham). Stratified 80/20 split, `random_state=42`. The test set was used once, after model selection and threshold tuning.

| Model | 5-fold CV F1 | CV ROC-AUC |
| --- | ---: | ---: |
| **Multinomial Naive Bayes** (selected) | **0.9524 ± 0.0181** | 0.9879 |
| Logistic Regression | 0.9490 ± 0.0175 | **0.9929** |
| Complement Naive Bayes | 0.9363 ± 0.0167 | 0.9879 |

Held-out test set:

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9913 | 0.9917 | 0.9375 | **0.9639** | **0.9939** | 0.9787 |

Confusion matrix: `[[903, 1], [8, 120]]` (rows ham/spam, columns predicted ham/spam). Logistic Regression had the best ROC-AUC but NB won on the F1 metric used for selection. Full report is written to `artifacts/metrics.json` when you train.

## How it works

```mermaid
flowchart LR
    A[Raw SMS] --> B[Lowercase + sentinel tokens<br/>for links, emails, phones, amounts]
    B --> C1[Word TF-IDF 1-2 grams]
    B --> C2[Character TF-IDF 3-5 grams]
    A --> C3[16 numeric spam signals]
    C1 --> D[Feature union]
    C2 --> D
    C3 --> D
    D --> E[Classifier chosen by CV]
    E --> F[Tuned threshold]
    F --> G[Verdict + feature attribution]
    G --> H[API / CLI / dashboard]
```

Replacing URLs and phone numbers with tokens instead of deleting them matters: the model learns that `phonetoken` and `urltoken` are suspicious, without memorizing individual numbers.

Character n-grams help with misspellings like `frree` or `w1n`. The numeric signals cover things TF-IDF misses, such as uppercase ratio, repeated punctuation and urgency words.

All fitted components live inside one `sklearn.Pipeline`. The saved bundle is the single source of truth for the API and CLI, which removes training/serving skew.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m spamshield.cli train     # writes artifacts/model.joblib + metrics.json
python -m spamshield.cli serve     # http://localhost:8000
```

The API trains on first use if the artifact is missing. For a container:

```bash
docker build -t spamshield .
docker run --rm -p 8000:8000 spamshield
```

`render.yaml` and `Procfile` are included for PaaS deploys. Build with `pip install -r requirements.txt && python -m spamshield.cli train`, start with `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Dashboard |
| `POST` | `/predict` | Classify one message |
| `POST` | `/predict/batch` | Classify 1–100 messages |
| `GET` | `/health` | Model status |
| `GET` | `/model` | Dataset, CV and test metrics |
| `GET` | `/docs` | Swagger UI |

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"message": "Congratulations! You won a free prize. Call 09001234567 now."}'
```

```json
{
  "label": "spam",
  "spam_score": 0.9998,
  "confidence": 0.9998,
  "risk": "high",
  "threshold": 0.5152,
  "normalized_text": "congratulations you won a free prize call phonetoken now",
  "signals": { "url_count": 0.0, "phone_count": 1.0, "reward_words": 0.667 },
  "explanation": [
    { "feature": "phone count", "weight": 2.908, "direction": "spam" },
    { "feature": "prize", "weight": 1.125, "direction": "spam" }
  ],
  "model_name": "Multinomial Naive Bayes",
  "model_version": "1.0.0",
  "request_id": "…",
  "latency_ms": 1.42
}
```

`threshold` can be overridden per request (0–1) if you want fewer false positives or fewer missed spam messages.

## CLI

```bash
python -m spamshield.cli train
python -m spamshield.cli predict "You won a prize!"
python -m spamshield.cli predict "..." --json
python -m spamshield.cli info
```

## Tests

```bash
pytest -q    # 16 tests; trains a tiny model fixture, no network needed
ruff check .
```

CI runs lint and tests on Python 3.10–3.13, plus a training job that fails the build if F1 < 0.90 or ROC-AUC < 0.95.

## Layout

```text
spam-detector/
├── app/                     FastAPI app, request schemas, dashboard
├── spamshield/              Features, training, inference, CLI
├── tests/                   Unit and API tests
├── data/sms_spam.csv        Bundled UCI dataset
├── artifacts/               Generated model + metrics (gitignored)
├── MODEL_CARD.md            Data, methodology, limitations
├── Dockerfile               Model baked into the image
└── .github/workflows/ci.yml Lint, tests and quality gate
```

## Known limitations

English SMS only. The dataset is from 2011–2013, so newer phishing patterns may be missed. Scores are not guaranteed calibrated probabilities. Do not use this for consequential decisions about people without human review. More detail in [MODEL_CARD.md](MODEL_CARD.md).

## Data

UCI SMS Spam Collection (Almeida & Gomes, 2011), via the public PyCon 2016 tutorial mirror.

## License

MIT — see [LICENSE](LICENSE).
