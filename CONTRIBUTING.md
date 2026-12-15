# Contributing

Thanks for helping improve SpamShield!

## Development setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

## Workflow

1. Open an issue first for larger changes (see issue templates).
2. Fork, create a branch (`feature/calibration`, `fix/tokenizer`, …).
3. Add or update tests for behavior changes. Keep `pytest -q` and `ruff check .` green.
4. If you change features or model hyperparameters, retrain with `python -m spamshield.cli train` and report before/after metrics in the PR.
5. Update `README.md` / `MODEL_CARD.md` when user-facing behavior or performance changes.

## Design principles

- Everything used at inference must live inside the saved sklearn pipeline.
- Never evaluate a new model on data used for model selection or threshold tuning.
- Keep the API backward compatible; add new fields rather than renaming existing ones.

## Reporting security issues

Please open a private security advisory on GitHub instead of a public issue.
