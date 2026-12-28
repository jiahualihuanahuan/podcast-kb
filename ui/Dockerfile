# Lightweight FastAPI UI & SQLite Feedback service for podcast-kb
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=America/Toronto \
    UI_PORT=8087

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl \
      tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY ui/requirements.txt ./ui/requirements.txt
RUN pip install --no-cache-dir -r ui/requirements.txt

COPY ui ./ui

EXPOSE 8087

CMD ["sh", "-c", "uvicorn ui.app:app --host 0.0.0.0 --port ${UI_PORT:-8087}"]
