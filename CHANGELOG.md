# Changelog

All notable changes to this project are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2026-12-15

### Added
- FastAPI service with `/predict`, `/predict/batch`, `/health`, `/model` and Swagger UI.
- Signal-preserving normalization, hybrid word + character TF-IDF and 16 handcrafted spam signals.
- Cross-validated comparison of Logistic Regression, Multinomial NB and Complement NB with out-of-fold threshold tuning.
- Feature-level explanations returned by the API and rendered in the dashboard.
- CLI (`train`, `predict`, `info`, `serve`), pytest suite, ruff config, GitHub Actions CI with quality gates.
- Multi-stage Dockerfile, `render.yaml`, `Procfile`, Makefile, model card, issue templates and MIT license.

### Changed
- Replaced the single-model Flask prototype and 132-row sample dataset with the full UCI SMS Spam Collection and a reproducible training pipeline.
- Rebuilt the frontend as a responsive dashboard with single and batch analysis.

### Migration notes
- `artifacts/model.joblib` is generated, not committed. The first run trains automatically, or run `python -m spamshield.cli train`.
- Legacy `app.py`, `train_model.py`, `text_preprocessing.py` and `static/script.js` were removed in favor of the `app/` and `spamshield/` packages.
