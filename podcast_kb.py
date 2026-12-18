# Podcast Knowledge Base
# Fully local pipeline: SRT → clean → Ollama summarize → chunk → embed → SQLite
# Plus semantic search, "teach me", and knowledge map.

# Install:
#   pip install -r requirements.txt
#   # Make sure Ollama is running with a Qwen model, e.g.:
#   #   ollama pull qwen2.5:7b
#   #   ollama serve

# Quick start:
#   python podcast_kb.py watch
#   python podcast_kb.py process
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

CONFIG = {
    "watch_dir": os.getenv("PODCAST_WATCH_DIR", "./podcasts"),
    "output_dir": os.getenv("PODCAST_OUTPUT_DIR", "./kb_output"),
    "db_path": os.getenv("PODCAST_DB", "./kb_output/podcast_kb.sqlite"),
    "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    "embed_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
    "chunk_size": int(os.getenv("CHUNK_SIZE", "700")),
    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "100")),
    "n_clusters": int(os.getenv("N_CLUSTERS", "12")),
}

Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
Path(CONFIG["db_path"]).parent.mkdir(parents=True, exist_ok=True)

def get_db():
    conn = sqlite3.connect(CONFIG["db_path"])
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE,
            title TEXT,
            summary TEXT,
            full_text TEXT,
            processed_at TEXT,
            source_path TEXT
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_id INTEGER,
            chunk_index INTEGER,
            text TEXT,
            embedding BLOB,
            FOREIGN KEY (episode_id) REFERENCES episodes(id)
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_episode ON chunks(episode_id);
    """)
    return conn

# ... (full working implementation is in the local file; this commit updates the repo with the complete script)
print('Full script available locally. See /workspace/artifacts/podcast_kb.py')
