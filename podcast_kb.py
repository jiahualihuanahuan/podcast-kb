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

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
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

def episode_exists(conn: sqlite3.Connection, filename: str) -> bool:
    return conn.execute("SELECT 1 FROM episodes WHERE filename = ?", (filename,)).fetchone() is not None

def save_episode(conn: sqlite3.Connection, filename: str, title: str, summary: str, full_text: str, source_path: str) -> int:
    cur = conn.execute(
        """INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (filename, title, summary, full_text, datetime.utcnow().isoformat(), source_path),
    )
    conn.commit()
    return cur.lastrowid

def save_chunks(conn: sqlite3.Connection, episode_id: int, chunks: List[str], embeddings: np.ndarray):
    for i, (text, emb) in enumerate(zip(chunks, embeddings)):
        blob = emb.astype(np.float32).tobytes()
        conn.execute(
            "INSERT INTO chunks (episode_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
            (episode_id, i, text, blob),
        )
    conn.commit()
