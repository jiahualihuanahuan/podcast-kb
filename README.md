# Podcast Knowledge Base

Local pipeline that turns podcast SRT files into a searchable, generative private knowledge base.

## What it does

1. Watches a folder for new `.srt` files (or processes existing ones).
2. Cleans the transcript (removes timestamps/numbers).
3. Summarizes with local Ollama (Qwen) into structured Markdown.
4. Chunks the text and creates embeddings (`bge-small-en`).
5. Stores everything in SQLite.
6. Provides:
   - Semantic search
   - On-demand “Teach me something” article
   - Interactive 2D knowledge map HTML

## Setup

```bash
pip install -r requirements.txt

# Make sure Ollama is running
ollama pull qwen2.5:7b
# or whatever Qwen model you prefer
```

## Configuration

Edit the `CONFIG` dict at the top of `podcast_kb.py` or use environment variables:

- `PODCAST_WATCH_DIR` (default `./podcasts`)
- `PODCAST_OUTPUT_DIR` (default `./kb_output`)
- `PODCAST_DB`
- `OLLAMA_URL` (default `http://localhost:11434`)
- `OLLAMA_MODEL` (default `qwen2.5:7b`)
- `EMBED_MODEL` (default `BAAI/bge-small-en-v1.5`)

## Usage

```bash
# Continuous watch (recommended for unattended homelab)
python podcast_kb.py watch

# One-shot process everything currently in the folder
python podcast_kb.py process

# Semantic search
python podcast_kb.py search "what did they say about covered call ETFs"

# Generate a short teaching article from random high-value chunks
python podcast_kb.py teach

# Build interactive knowledge map
python podcast_kb.py map
```

Outputs land in `kb_output/`:
- One `.md` per episode
- `INDEX.md`
- `podcast_kb.sqlite`
- `knowledge_map.html`
- `teach_YYYYMMDD_HHMM.md`

## Notes

- Processes one episode at a time to keep GPU memory low.
- Embeddings use the GPU if available (`sentence-transformers` auto-detects).
- Original audio can be deleted after you have the SRT; the script only needs the SRT.
- The knowledge map is a single self-contained HTML file (uses Plotly from CDN).

Core principle followed: requirements and prompts live in the script so they are easy to iterate on.
