#!/usr/bin/env python3
"""
SQLite database connection and additive schema migrations for podcast-kb.

Preserves the original episodes and chunks tables untouched and adds:
  - additive columns on episodes (plain_text_path, summary_tags_json)
  - episode_tags: extracted [KEY_DATA], [STRATEGY], [QUOTE] lines from structured summaries
  - daily_digests, digest_items, digest_processed_episodes
  - topic_rollups (weekly cross-episode consensus)
  - chunk_clusters (2D UMAP + HDBSCAN topic cluster map)
  - feedback, topic_weights (feedback loop)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


SCHEMA_SQL = """
-- Original tables (preserved for backward compatibility)
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT UNIQUE,
    title TEXT,
    summary TEXT,
    full_text TEXT,
    processed_at TEXT,
    source_path TEXT,
    plain_text_path TEXT DEFAULT '',
    summary_tags_json TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER,
    chunk_index INTEGER,
    section_title TEXT DEFAULT '',
    text TEXT,
    embedding BLOB,
    FOREIGN KEY (episode_id) REFERENCES episodes(id)
);
CREATE INDEX IF NOT EXISTS idx_chunks_episode ON chunks(episode_id);

-- Extracted structured summary inline tags ([KEY_DATA], [STRATEGY], [QUOTE])
CREATE TABLE IF NOT EXISTS episode_tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER NOT NULL,
    tag_type TEXT NOT NULL CHECK (tag_type IN ('KEY_DATA', 'STRATEGY', 'QUOTE')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_episode_tags_ep ON episode_tags(episode_id, tag_type);

-- Daily learning digests
CREATE TABLE IF NOT EXISTS daily_digests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    brief_zh TEXT NOT NULL,
    item_count INTEGER NOT NULL DEFAULT 0,
    episode_ids_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_daily_digests_date ON daily_digests(digest_date DESC);

-- Individual items within a daily digest
CREATE TABLE IF NOT EXISTS digest_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_id INTEGER NOT NULL,
    episode_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    matched_tags_json TEXT NOT NULL DEFAULT '[]',
    relevance_score REAL NOT NULL DEFAULT 0.0,
    why_it_matters TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (digest_id) REFERENCES daily_digests(id) ON DELETE CASCADE,
    FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_digest_items_digest ON digest_items(digest_id);

-- Tracks episodes already evaluated by the daily digest so they are not repeated
CREATE TABLE IF NOT EXISTS digest_processed_episodes (
    episode_id INTEGER PRIMARY KEY,
    first_digest_id INTEGER,
    included INTEGER NOT NULL DEFAULT 1,
    processed_at TEXT NOT NULL,
    FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE,
    FOREIGN KEY (first_digest_id) REFERENCES daily_digests(id) ON DELETE SET NULL
);

-- Weekly cross-episode topic rollups
CREATE TABLE IF NOT EXISTS topic_rollups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week_label TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    topic_label TEXT NOT NULL,
    episode_count INTEGER NOT NULL DEFAULT 0,
    source_filenames_json TEXT NOT NULL DEFAULT '[]',
    consensus_summary TEXT NOT NULL,
    disagreements TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    model_used TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_topic_rollups_week ON topic_rollups(week_label DESC, topic_id);

-- 2D UMAP + HDBSCAN (or fallback) topic cluster map over chunk embeddings
CREATE TABLE IF NOT EXISTS chunk_clusters (
    chunk_id INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    section_title TEXT NOT NULL DEFAULT '',
    x REAL NOT NULL,
    y REAL NOT NULL,
    cluster_id INTEGER NOT NULL,
    cluster_label TEXT NOT NULL,
    snippet TEXT NOT NULL DEFAULT '',
    method TEXT NOT NULL DEFAULT 'umap_hdbscan',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE,
    FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunk_clusters_cluster ON chunk_clusters(cluster_id);

-- Feedback signals on digest items
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_item_id INTEGER NOT NULL,
    topic_id TEXT NOT NULL,
    vote TEXT NOT NULL CHECK (vote IN ('useful', 'not_useful')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (digest_item_id) REFERENCES digest_items(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_feedback_item ON feedback(digest_item_id);
CREATE INDEX IF NOT EXISTS idx_feedback_topic ON feedback(topic_id);

-- Cached per-topic feedback weights used by future daily digest ranking
CREATE TABLE IF NOT EXISTS topic_weights (
    topic_id TEXT PRIMARY KEY,
    useful_count INTEGER NOT NULL DEFAULT 0,
    not_useful_count INTEGER NOT NULL DEFAULT 0,
    weight REAL NOT NULL DEFAULT 1.0,
    updated_at TEXT NOT NULL
);
"""


def _ensure_episode_columns(conn: sqlite3.Connection) -> None:
    """Safely add new columns to legacy tables without data loss."""
    ep_cols = {row["name"] for row in conn.execute("PRAGMA table_info(episodes)").fetchall()}
    if "plain_text_path" not in ep_cols:
        conn.execute("ALTER TABLE episodes ADD COLUMN plain_text_path TEXT DEFAULT ''")
    if "summary_tags_json" not in ep_cols:
        conn.execute("ALTER TABLE episodes ADD COLUMN summary_tags_json TEXT DEFAULT '{}'")
    ch_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()}
    if "section_title" not in ch_cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN section_title TEXT DEFAULT ''")
    cc_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunk_clusters)").fetchall()}
    if "section_title" not in cc_cols:
        conn.execute("ALTER TABLE chunk_clusters ADD COLUMN section_title TEXT NOT NULL DEFAULT ''")
    conn.commit()


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode and ensure all schema tables exist."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA_SQL)
    _ensure_episode_columns(conn)
    return conn
