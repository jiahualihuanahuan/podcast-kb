#!/usr/bin/env python3
"""
Podcast Knowledge Base
End-to-end local pipeline for media in /mnt/data/docker/jellyfin/videos

Flow:
  MP4/MKV (no .srt) → local Whisper ASR → clean transcript
  → Ollama/Qwen summary → chunk + embed → SQLite knowledge base

Commands:
  python podcast_kb.py process     # one-shot: transcribe missing + process new SRTs
  python podcast_kb.py watch       # continuous folder watch
  python podcast_kb.py search "query"
  python podcast_kb.py teach
  python podcast_kb.py map
  python podcast_kb.py index
"""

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
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "media_dir": os.getenv("PODCAST_MEDIA_DIR", "/mnt/data/docker/jellyfin/videos"),
    "output_dir": os.getenv("PODCAST_OUTPUT_DIR", str(Path.home() / "podcast-kb" / "kb_output")),
    "db_path": os.getenv("PODCAST_DB", str(Path.home() / "podcast-kb" / "kb_output" / "podcast_kb.sqlite")),
    "whisper_url": os.getenv("WHISPER_URL", "http://127.0.0.1:9000/asr"),
    "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    "embed_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
    "chunk_size": int(os.getenv("CHUNK_SIZE", "700")),
    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "100")),
    "n_clusters": int(os.getenv("N_CLUSTERS", "12")),
    "media_exts": (".mp4", ".mkv", ".mov", ".m4a", ".mp3", ".wav"),
}

Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
Path(CONFIG["db_path"]).parent.mkdir(parents=True, exist_ok=True)
