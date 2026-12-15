.PHONY: install train test lint run docker clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

train:
	$(PYTHON) -m spamshield.cli train

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

run:
	$(PYTHON) -m spamshield.cli serve

docker:
	docker build -t spamshield .
	docker run --rm -p 8000:8000 spamshield

clean:
	rm -rf artifacts .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
