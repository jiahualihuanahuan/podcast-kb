# Podcast Knowledge Base

End-to-end local pipeline for media files in `/mnt/data/docker/jellyfin/videos`.

**Flow:** MP4/MKV (no SRT) → local Whisper ASR → clean transcript → Ollama/Qwen summary → chunk + embed → SQLite knowledge base.

## Requirements

- Local Whisper ASR server running at `http://127.0.0.1:9000` (same one your existing transcription job uses)
- Ollama running with a Qwen model (`ollama pull qwen2.5:7b`)
- Python 3.10+

## Setup

```bash
cd ~/podcast-kb
pip install -r requirements.txt
```

## Usage

```bash
# One-shot: transcribe any media missing an SRT, then process new SRTs into the KB
python podcast_kb.py process

# Continuous watch (reacts to new media or SRT files)
python podcast_kb.py watch

# Semantic search
python podcast_kb.py search "covered call ETF risks"

# Generate a short teaching article from random chunks
python podcast_kb.py teach

# Build interactive knowledge map
python podcast_kb.py map
```

## Cron (optional, does not touch your existing Whisper job)

Add a separate line that runs after your Whisper job has had time to finish:

```cron
20 * * * * cd $HOME/podcast-kb && /usr/bin/flock -n /tmp/podcast-kb.lock python3 podcast_kb.py process >> $HOME/podcast-kb.log 2>&1
```

Or use the helper:

```cron
20 * * * * /usr/bin/flock -n /tmp/podcast-kb.lock $HOME/podcast-kb/process_new_srts.sh
```

## Outputs

Everything lands in `~/podcast-kb/kb_output/`:

- One `.md` per episode (summary + cleaned transcript)
- `INDEX.md`
- `podcast_kb.sqlite` (episodes, chunks, embeddings)
- `knowledge_map.html`
- `teach_YYYYMMDD_HHMM.md`

SRT files are written next to the original media files (same as your existing Whisper script).

## Configuration

Override with environment variables:

- `PODCAST_MEDIA_DIR` (default `/mnt/data/docker/jellyfin/videos`)
- `PODCAST_OUTPUT_DIR`
- `WHISPER_URL` (default `http://127.0.0.1:9000/asr`)
- `OLLAMA_URL` / `OLLAMA_MODEL`
- `EMBED_MODEL`
