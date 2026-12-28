#!/usr/bin/env python3
"""
Topic clustering & incremental chunk embedding module for podcast-kb.

Features:
  1. Incremental, content-hash deduplicated chunk embeddings stored in SQLite
     (updates chunks.embedding float32 BLOB + additive chunk_embedding_meta table).
  2. Configurable embedding backends via env vars / config.yaml:
     - ollama (POST {OLLAMA_BASE_URL}/api/embed with /api/embeddings fallback)
     - openai (POST {EMBEDDING_BASE_URL}/v1/embeddings)
     - sentence_transformers (local HuggingFace model)
     - injectable callable for deterministic offline tests
  3. UMAP (2D projection) + HDBSCAN clustering with graceful small-N handling
     (0, 1, 2..5, 6+ chunks) and deterministic SVD + K-Means fallback.
  4. Persists results to SQLite chunk_clusters (100% aligned with web.py /api/clusters)
     and additive cluster_runs table, plus exports a UI-ready JSON map file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from config_loader import load_config
from db import get_connection


EmbedFn = Callable[[Sequence[str]], np.ndarray]

ADDITIVE_CLUSTER_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_embedding_meta (
    chunk_id INTEGER PRIMARY KEY,
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    dim INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cluster_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    method TEXT NOT NULL,
    point_count INTEGER NOT NULL DEFAULT 0,
    cluster_count INTEGER NOT NULL DEFAULT 0,
    noise_count INTEGER NOT NULL DEFAULT 0,
    params_json TEXT NOT NULL DEFAULT '{}',
    map_path TEXT NOT NULL DEFAULT ''
);
"""

_EN_STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "have", "about", "they",
    "what", "your", "into", "more", "will", "would", "could", "should",
    "there", "their", "them", "then", "than", "when", "where", "which",
    "while", "been", "being", "also", "just", "very", "some", "such",
    "only", "over", "most", "much", "many", "each", "other", "here",
    "does", "doing", "done", "make", "made", "like", "well", "good",
}

_ZH_STOPWORDS = {
    "我们", "你们", "他们", "这个", "那个", "这些", "那些", "因为", "所以",
    "但是", "如果", "可以", "需要", "已经", "还是", "或者", "以及", "一个",
    "一些", "进行", "通过", "关于", "对于", "其实", "就是", "不是", "没有",
    "非常", "比较", "主要", "可能", "应该", "这样", "那样", "同时", "方面",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_cluster_tables(conn: sqlite3.Connection) -> None:
    """Create additive embedding-meta and cluster-run tables without altering core schema."""
    conn.executescript(ADDITIVE_CLUSTER_SCHEMA)
    conn.commit()


def compute_chunk_hash(section_title: str, text: str) -> str:
    """Compute stable SHA-256 content hash for a headed topic chunk."""
    payload = f"{(section_title or '').strip()}\n{(text or '').strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_embedding_input(section_title: str, text: str) -> str:
    """Combine section title and chunk body without duplicating an existing heading."""
    title = (section_title or "").strip()
    body = (text or "").strip()
    if not title:
        return body
    if not body:
        return title
    first_line = body.splitlines()[0].lstrip("#").strip()
    if first_line == title:
        return body
    return f"{title}\n{body}"


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


class OllamaEmbedder:
    """Embedding client for Ollama (/api/embed with /api/embeddings fallback)."""

    def __init__(self, base_url: str, model: str, timeout_sec: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        resp = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": items},
            timeout=self.timeout_sec,
        )
        if resp.status_code in (404, 405):
            vecs = []
            for text in items:
                r = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=self.timeout_sec,
                )
                r.raise_for_status()
                vecs.append(r.json()["embedding"])
            return _l2_normalize(np.asarray(vecs, dtype=np.float32))
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings")
        if embeddings is None and "embedding" in data:
            embeddings = [data["embedding"]]
        if not embeddings:
            raise RuntimeError(f"Ollama returned empty embeddings for model {self.model!r}")
        return _l2_normalize(np.asarray(embeddings, dtype=np.float32))


class OpenAIEmbedder:
    """Embedding client for OpenAI-compatible /v1/embeddings endpoints."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_sec: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            f"{self.base_url}/v1/embeddings",
            headers=headers,
            json={"model": self.model, "input": items},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        rows = sorted(resp.json().get("data", []), key=lambda x: x.get("index", 0))
        vecs = [r["embedding"] for r in rows]
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))


class SentenceTransformerEmbedder:
    """Local HuggingFace sentence-transformers embedder."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(items, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


def resolve_embedding_settings(
    cfg: Dict[str, Any],
    backend: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve embedding backend, model, base_url, and api_key from env + config."""
    env_backend = (backend or os.environ.get("EMBEDDING_BACKEND") or "").strip().lower()
    if not env_backend:
        if os.environ.get("OLLAMA_BASE_URL"):
            env_backend = "ollama"
        else:
            env_backend = "sentence_transformers"

    base_url = (
        os.environ.get("EMBEDDING_BASE_URL")
        or os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("LLM_BASE_URL")
        or cfg.get("llm", {}).get("base_url")
        or "http://127.0.0.1:11434"
    ).strip()

    default_model = (
        "nomic-embed-text"
        if env_backend == "ollama"
        else cfg.get("embeddings", {}).get("model", "BAAI/bge-small-en-v1.5")
    )
    resolved_model = (model or os.environ.get("EMBEDDING_MODEL") or default_model).strip()
    api_key = (
        os.environ.get("EMBEDDING_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or cfg.get("llm", {}).get("api_key", "")
    ).strip()
    timeout_sec = int(os.environ.get("EMBEDDING_TIMEOUT_SEC", "120"))

    return {
        "backend": env_backend,
        "model": resolved_model,
        "base_url": base_url,
        "api_key": api_key,
        "timeout_sec": timeout_sec,
    }


def create_embedder(
    cfg: Dict[str, Any],
    backend: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[EmbedFn, str]:
    """Build configured embedding callable and return (embed_fn, model_label)."""
    settings = resolve_embedding_settings(cfg, backend=backend, model=model)
    b = settings["backend"]
    m = settings["model"]
    if b == "ollama":
        return OllamaEmbedder(settings["base_url"], m, timeout_sec=settings["timeout_sec"]), f"ollama:{m}"
    if b == "openai":
        return OpenAIEmbedder(settings["base_url"], m, api_key=settings["api_key"], timeout_sec=settings["timeout_sec"]), f"openai:{m}"
    if b == "sentence_transformers":
        return SentenceTransformerEmbedder(m), f"st:{m}"
    raise ValueError(f"Unsupported EMBEDDING_BACKEND={b!r}; expected 'ollama', 'openai', or 'sentence_transformers'.")


def embed_chunks_incremental(
    conn: sqlite3.Connection,
    cfg: Dict[str, Any],
    embed_fn: Optional[EmbedFn] = None,
    model_name: Optional[str] = None,
    batch_size: int = 32,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Incrementally embed chunks and store float32 BLOBs in chunks.embedding.

    Idempotency rules:
      - Unchanged chunks that already have an embedding + matching content_hash are skipped.
      - Pre-embedded chunks created by podcast_kb.py (embedding present, no meta row yet)
        have their content_hash recorded without re-embedding unless force=True.
      - Chunks with missing embeddings or changed content_hash are embedded in batches.
    """
    ensure_cluster_tables(conn)
    rows = conn.execute(
        "SELECT id, section_title, text, embedding FROM chunks ORDER BY id ASC"
    ).fetchall()
    meta_rows = {
        int(r["chunk_id"]): dict(r)
        for r in conn.execute("SELECT chunk_id, content_hash, model, dim FROM chunk_embedding_meta").fetchall()
    }

    to_embed: List[Tuple[int, str, str]] = []
    backfilled = 0
    skipped = 0
    now = utc_now_iso()

    for r in rows:
        cid = int(r["id"])
        sec = r["section_title"] or ""
        txt = r["text"] or ""
        c_hash = compute_chunk_hash(sec, txt)
        has_blob = r["embedding"] is not None and len(r["embedding"]) > 0
        meta = meta_rows.get(cid)

        if not force and has_blob:
            if meta is None:
                dim = len(r["embedding"]) // 4
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunk_embedding_meta (chunk_id, content_hash, model, dim, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, c_hash, model_name or "precomputed", dim, now),
                )
                backfilled += 1
                continue
            if meta["content_hash"] == c_hash and (not model_name or meta["model"] in (model_name, "precomputed")):
                skipped += 1
                continue

        to_embed.append((cid, c_hash, build_embedding_input(sec, txt)))

    embedded = 0
    resolved_model = model_name or ""
    if to_embed:
        if embed_fn is None:
            embed_fn, resolved_model = create_embedder(cfg, model=model_name)
        elif not resolved_model:
            resolved_model = "custom"

        step = max(1, batch_size)
        for i in range(0, len(to_embed), step):
            batch = to_embed[i : i + step]
            vecs = _l2_normalize(embed_fn([item[2] for item in batch]))
            if vecs.shape[0] != len(batch):
                raise RuntimeError(
                    f"Embedder returned {vecs.shape[0]} vectors for batch of {len(batch)} chunks."
                )
            for (cid, c_hash, _), vec in zip(batch, vecs):
                blob = np.asarray(vec, dtype=np.float32).tobytes()
                conn.execute("UPDATE chunks SET embedding = ? WHERE id = ?", (blob, cid))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunk_embedding_meta (chunk_id, content_hash, model, dim, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, c_hash, resolved_model, int(vec.shape[0]), now),
                )
                embedded += 1

    conn.commit()
    return {
        "total_chunks": len(rows),
        "embedded_count": embedded,
        "skipped_count": skipped,
        "backfilled_meta_count": backfilled,
        "model": resolved_model,
    }


def _svd_2d(embeddings: np.ndarray) -> np.ndarray:
    """Deterministic 2D projection via centered SVD (safe for any N >= 2)."""
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    if np.allclose(centered, 0.0):
        n = embeddings.shape[0]
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float32)
        return np.stack([np.cos(angles) * 0.01, np.sin(angles) * 0.01], axis=1)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    if coords.shape[1] < 2:
        pad = np.zeros((coords.shape[0], 2 - coords.shape[1]), dtype=np.float32)
        coords = np.hstack([coords, pad])
    return coords.astype(np.float32)


def _cosine_kmeans(embeddings: np.ndarray, k: int, seed: int = 42, iters: int = 30) -> np.ndarray:
    """Deterministic cosine K-Means clustering using NumPy."""
    n = embeddings.shape[0]
    k = max(1, min(k, n))
    normed = _l2_normalize(embeddings)
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = normed[init_idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = normed @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                c = normed[mask].mean(axis=0)
                centroids[ci] = c / max(float(np.linalg.norm(c)), 1e-8)
    return labels


def cluster_embeddings(
    embeddings: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, str, Dict[str, Any]]:
    """
    Run UMAP (2D) + HDBSCAN clustering over chunk embeddings with safe small-N handling.

    Returns (coords_2d, labels, method, params_used).
    """
    n = int(embeddings.shape[0])
    c_cfg = cfg.get("clustering", {})
    seed = int(c_cfg.get("random_state", 42))
    preferred = str(c_cfg.get("method", "umap_hdbscan"))

    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32), "none", {"n": 0}
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32), np.zeros((1,), dtype=np.int32), "single_point", {"n": 1}

    normed = _l2_normalize(embeddings)

    if preferred == "umap_hdbscan" and n >= 6:
        try:
            import umap  # type: ignore
            import hdbscan  # type: ignore

            n_neighbors = max(2, min(int(c_cfg.get("umap_n_neighbors", 15)), n - 1))
            min_dist = float(c_cfg.get("umap_min_dist", 0.1))
            min_cluster_size = max(2, min(int(c_cfg.get("hdbscan_min_cluster_size", 5)), max(2, n // 3)))
            min_samples = max(1, min(min_cluster_size, 3))

            try:
                reducer = umap.UMAP(
                    n_components=2,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    metric="cosine",
                    random_state=seed,
                )
                coords = np.asarray(reducer.fit_transform(normed), dtype=np.float32)
            except Exception:
                reducer = umap.UMAP(
                    n_components=2,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    metric="cosine",
                    init="random",
                    random_state=seed,
                )
                coords = np.asarray(reducer.fit_transform(normed), dtype=np.float32)

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="euclidean",
            )
            labels = np.asarray(clusterer.fit_predict(coords), dtype=np.int32)
            params = {
                "n": n,
                "n_neighbors": n_neighbors,
                "min_dist": min_dist,
                "min_cluster_size": min_cluster_size,
                "min_samples": min_samples,
                "random_state": seed,
            }
            return coords, labels, "umap_hdbscan", params
        except ImportError:
            pass
        except Exception:
            pass

    coords = _svd_2d(normed)
    k = max(1, min(int(c_cfg.get("fallback_n_clusters", 8)), max(2, n // 2), n))
    labels = _cosine_kmeans(normed, k=k, seed=seed)
    return coords, labels, "svd_kmeans_fallback", {"n": n, "k": k, "random_state": seed}


def _keyword_tag_score(text_lower: str, tag: Dict[str, Any]) -> float:
    keywords = [str(kw).strip().lower() for kw in tag.get("keywords", []) if str(kw).strip()]
    if not keywords:
        return 0.0
    hits = 0
    for kw in keywords:
        if len(kw) <= 3 and kw.isascii():
            if re.search(rf"\b{re.escape(kw)}\b", text_lower):
                hits += 1
        elif kw in text_lower:
            hits += 1
    return min(1.0, hits / max(1, min(3, len(keywords))))


def extract_cluster_keywords(texts: Sequence[str], top_k: int = 5) -> List[str]:
    """Extract top English words and Chinese 2-4 char terms from cluster texts."""
    combined = " ".join(texts)
    en_tokens = [
        w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", combined.lower())
        if w not in _EN_STOPWORDS and not w.isdigit()
    ]
    zh_tokens: List[str] = []
    for seg in re.findall(r"[\u4e00-\u9fff]{2,8}", combined):
        if len(seg) <= 4:
            if seg not in _ZH_STOPWORDS:
                zh_tokens.append(seg)
        else:
            for i in range(0, len(seg) - 1):
                bg = seg[i : i + 2]
                if bg not in _ZH_STOPWORDS:
                    zh_tokens.append(bg)

    counts = Counter(en_tokens) + Counter(zh_tokens)
    return [tok for tok, _ in counts.most_common(top_k)]


def label_cluster(
    texts: Sequence[str],
    interest_tags: Sequence[Dict[str, Any]],
    cluster_id: int,
    keywords: Optional[Sequence[str]] = None,
) -> str:
    """Assign a human-readable topic label using interest_tags or top keywords."""
    if cluster_id == -1:
        return "Unclustered / Noise"
    combined_lower = " ".join(texts).lower()
    best_label = ""
    best_score = 0.0
    for tag in interest_tags:
        sc = _keyword_tag_score(combined_lower, tag)
        if sc > best_score:
            best_score = sc
            best_label = f"{tag['label']} ({tag['label_zh']})"
    if best_score >= 0.25:
        return best_label
    kws = list(keywords) if keywords is not None else extract_cluster_keywords(texts, top_k=3)
    return f"Cluster {cluster_id}: {' / '.join(kws[:3])}" if kws else f"Cluster {cluster_id}"


def build_cluster_map_payload(
    conn: sqlite3.Connection,
    cluster_keywords: Optional[Dict[int, List[str]]] = None,
) -> Dict[str, Any]:
    """Read chunk_clusters from SQLite and format the UI JSON map payload."""
    rows = conn.execute(
        """
        SELECT chunk_id, episode_id, filename, title, section_title, x, y,
               cluster_id, cluster_label, snippet, method, updated_at
        FROM chunk_clusters
        ORDER BY cluster_id ASC, chunk_id ASC
        """
    ).fetchall()

    if not rows:
        return {
            "status": "empty",
            "method": "none",
            "updated_at": "",
            "point_count": 0,
            "cluster_count": 0,
            "noise_count": 0,
            "clusters": [],
            "points": [],
        }

    summary: Dict[int, Dict[str, Any]] = {}
    points: List[Dict[str, Any]] = []
    noise_count = 0

    for r in rows:
        cid = int(r["cluster_id"])
        x = float(r["x"])
        y = float(r["y"])
        if cid == -1:
            noise_count += 1
        if cid not in summary:
            summary[cid] = {
                "cluster_id": cid,
                "cluster_label": r["cluster_label"],
                "point_count": 0,
                "episodes": set(),
                "xs": [],
                "ys": [],
            }
        summary[cid]["point_count"] += 1
        summary[cid]["episodes"].add(r["filename"])
        summary[cid]["xs"].append(x)
        summary[cid]["ys"].append(y)
        points.append({
            "chunk_id": int(r["chunk_id"]),
            "episode_id": int(r["episode_id"]),
            "filename": r["filename"],
            "title": r["title"],
            "section_title": r["section_title"],
            "x": x,
            "y": y,
            "cluster_id": cid,
            "cluster_label": r["cluster_label"],
            "snippet": r["snippet"],
        })

    kw_map = cluster_keywords or {}
    clusters_list = []
    for c in sorted(summary.values(), key=lambda item: item["cluster_id"]):
        cid = c["cluster_id"]
        clusters_list.append({
            "cluster_id": cid,
            "cluster_label": c["cluster_label"],
            "point_count": c["point_count"],
            "episode_count": len(c["episodes"]),
            "keywords": kw_map.get(cid, []),
            "centroid": {
                "x": round(float(np.mean(c["xs"])), 5),
                "y": round(float(np.mean(c["ys"])), 5),
            },
        })

    return {
        "status": "ok",
        "method": rows[0]["method"],
        "updated_at": rows[0]["updated_at"],
        "point_count": len(points),
        "cluster_count": len(clusters_list),
        "noise_count": noise_count,
        "clusters": clusters_list,
        "points": points,
    }


def run_clustering_pipeline(
    cfg: Dict[str, Any],
    conn: Optional[sqlite3.Connection] = None,
    embed_fn: Optional[EmbedFn] = None,
    embed_missing: bool = False,
    force_reembed: bool = False,
    model_name: Optional[str] = None,
    output_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    End-to-end clustering pipeline:
      1. Optionally compute missing/changed chunk embeddings incrementally.
      2. Run UMAP + HDBSCAN (with safe small-N & fallback handling).
      3. Persist assignments into SQLite chunk_clusters + cluster_runs.
      4. Export JSON map for UI rendering.
    """
    own_conn = conn is None
    if conn is None:
        conn = get_connection(cfg["paths"]["db_path"])

    try:
        ensure_cluster_tables(conn)
        embed_stats = None
        if embed_missing or force_reembed or embed_fn is not None:
            embed_stats = embed_chunks_incremental(
                conn,
                cfg,
                embed_fn=embed_fn,
                model_name=model_name,
                force=force_reembed,
            )

        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.episode_id, c.section_title, c.text, c.embedding,
                   e.filename, e.title
            FROM chunks c
            JOIN episodes e ON c.episode_id = e.id
            WHERE c.embedding IS NOT NULL
            ORDER BY c.id ASC
            """
        ).fetchall()

        map_path = Path(
            output_json
            or os.environ.get("CLUSTER_MAP_PATH")
            or (Path(cfg["paths"]["output_dir"]) / "clusters" / "cluster_map.json")
        )
        map_path.parent.mkdir(parents=True, exist_ok=True)
        now = utc_now_iso()

        if not rows:
            conn.execute("DELETE FROM chunk_clusters")
            conn.execute(
                """
                INSERT INTO cluster_runs (run_at, method, point_count, cluster_count, noise_count, params_json, map_path)
                VALUES (?, ?, 0, 0, 0, '{}', ?)
                """,
                (now, "none", str(map_path)),
            )
            conn.commit()
            payload = build_cluster_map_payload(conn)
            if embed_stats is not None:
                payload["embedding_stats"] = embed_stats
            payload["map_path"] = str(map_path)
            map_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return payload

        raw_vecs = [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
        dims = {v.shape[0] for v in raw_vecs}
        if len(dims) != 1:
            raise ValueError(f"Inconsistent embedding dimensions in chunks table: {sorted(dims)}")
        embeddings = np.stack(raw_vecs)

        coords, labels, method, params = cluster_embeddings(embeddings, cfg)

        cluster_texts: Dict[int, List[str]] = defaultdict(list)
        for r, cid in zip(rows, labels):
            cluster_texts[int(cid)].append(
                f"{r['title'] or ''} {r['section_title'] or ''} {r['text'] or ''}"
            )

        kw_map = {cid: extract_cluster_keywords(texts, top_k=5) for cid, texts in cluster_texts.items()}
        label_map = {
            cid: label_cluster(texts, cfg.get("interest_tags", []), cid, keywords=kw_map[cid])
            for cid, texts in cluster_texts.items()
        }

        conn.execute("DELETE FROM chunk_clusters")
        for r, (x, y), cid in zip(rows, coords, labels):
            cid_i = int(cid)
            snippet = (r["text"] or "").replace("\n", " ").strip()[:240]
            conn.execute(
                """
                INSERT INTO chunk_clusters
                    (chunk_id, episode_id, filename, title, section_title, x, y,
                     cluster_id, cluster_label, snippet, method, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(r["chunk_id"]),
                    int(r["episode_id"]),
                    r["filename"],
                    r["title"] or r["filename"],
                    r["section_title"] or "",
                    round(float(x), 5),
                    round(float(y), 5),
                    cid_i,
                    label_map[cid_i],
                    snippet,
                    method,
                    now,
                ),
            )

        payload = build_cluster_map_payload(conn, cluster_keywords=kw_map)
        conn.execute(
            """
            INSERT INTO cluster_runs (run_at, method, point_count, cluster_count, noise_count, params_json, map_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                method,
                payload["point_count"],
                payload["cluster_count"],
                payload["noise_count"],
                json.dumps(params, ensure_ascii=False),
                str(map_path),
            ),
        )
        conn.commit()

        if embed_stats is not None:
            payload["embedding_stats"] = embed_stats
        payload["map_path"] = str(map_path)
        map_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload
    finally:
        if own_conn:
            conn.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute incremental chunk embeddings and UMAP + HDBSCAN topic clusters for podcast-kb."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--db", default=None, help="Override SQLite database path")
    parser.add_argument("--output-json", default=None, help="Override output JSON map path")
    parser.add_argument("--embed-missing", action="store_true", help="Compute embeddings for missing/changed chunks")
    parser.add_argument("--force-reembed", action="store_true", help="Force re-embedding all chunks")
    parser.add_argument("--model", default=None, help="Override embedding model name")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.db:
        cfg["paths"]["db_path"] = args.db

    result = run_clustering_pipeline(
        cfg,
        embed_missing=args.embed_missing,
        force_reembed=args.force_reembed,
        model_name=args.model,
        output_json=args.output_json,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "method": result["method"],
                "point_count": result["point_count"],
                "cluster_count": result["cluster_count"],
                "noise_count": result.get("noise_count", 0),
                "map_path": result.get("map_path", ""),
                "embedding_stats": result.get("embedding_stats"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
