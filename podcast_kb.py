# Podcast Knowledge Base
# Fully local pipeline: SRT → clean → Ollama summarize → chunk → embed → SQLite
# Plus semantic search, "teach me", and knowledge map.

# Install:
#   pip install -r requirements.txt
#   # Make sure Ollama is running with a Qwen model, e.g.:
#   #   ollama pull qwen2.5:7b
#   #   ollama serve

# Quick start:
#   python podcast_kb.py watch          # continuous folder watch
#   python podcast_kb.py process        # one-shot process all new SRTs
#   python podcast_kb.py search "your query"
#   python podcast_kb.py teach
#   python podcast_kb.py map

import argparse
import json
import os
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

# ---------------------------------------------------------------------------
# Configuration (edit or override with env vars)
# ---------------------------------------------------------------------------
CONFIG = {
    "watch_dir": os.getenv("PODCAST_WATCH_DIR", "/mnt/data/docker/jellyfin/videos"),  # folder with .srt files
    "output_dir": os.getenv("PODCAST_OUTPUT_DIR", "./kb_output"),       # markdown summaries + INDEX.md
    "db_path": os.getenv("PODCAST_DB", "./kb_output/podcast_kb.sqlite"),
    "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),            # or qwen2.5:14b, qwen3, etc.
    "embed_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),  # fast + good quality
    "chunk_size": int(os.getenv("CHUNK_SIZE", "700")),                  # approximate tokens/words
    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "100")),
    "n_clusters": int(os.getenv("N_CLUSTERS", "12")),
}

Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
Path(CONFIG["db_path"]).parent.mkdir(parents=True, exist_ok=True)
