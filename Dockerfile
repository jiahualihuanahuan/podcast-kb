# Podcast Knowledge Base & Daily Learning Pipeline
# NOTE: Intentionally does NOT install ffmpeg — videos go straight to Whisper ASR via find | curl.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     TZ=America/Toronto

RUN apt-get update && apt-get install -y --no-install-recommends       bash       curl       tzdata       build-essential     && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml digest_config.yaml config_loader.py db.py llm_client.py learning_pipeline.py podcast_kb.py web.py scheduler.py transcribe_missing.sh process_new_srts.sh ./
COPY static ./static

RUN chmod +x transcribe_missing.sh process_new_srts.sh

EXPOSE 8086

CMD ["uvicorn", "web:app", "--host", "0.0.0.0", "--port", "8086"]
