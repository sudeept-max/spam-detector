# Multi-stage build: dependencies are installed in a builder stage and only the
# runtime pieces are copied into the final image.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /install /usr/local
COPY pyproject.toml README.md ./
COPY spamshield ./spamshield
COPY app ./app
COPY data ./data

# Bake the trained model into the image so containers start serving immediately.
RUN python -m spamshield.cli train --no-download --folds 3

ENV PYTHONUNBUFFERED=1 \
    SPAMSHIELD_MODEL_PATH=/app/artifacts/model.joblib
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
