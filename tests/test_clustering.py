#!/usr/bin/env python3
"""Tests for umap_hdbscan.py incremental embeddings, UMAP+HDBSCAN clustering, and JSON map export."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config_loader import load_config
from db import get_connection
import umap_hdbscan as uh


@pytest.fixture
def cluster_cfg(tmp_path: Path):
    cfg = load_config()
    cfg["paths"]["output_dir"] = str(tmp_path / "kb_output")
    cfg["paths"]["db_path"] = str(tmp_path / "kb_output" / "podcast_kb.sqlite")
    return cfg


def _insert_episode(conn, filename: str, title: str, processed_at: str = "2026-12-27T12:00:00+00:00") -> int:
    cur = conn.execute(
        "INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path) VALUES (?, ?, ?, ?, ?, ?)",
        (filename, title, "", "", processed_at, f"/media/{filename}"),
    )
    return int(cur.lastrowid)


def _insert_chunk(conn, episode_id: int, idx: int, section_title: str, text: str, vec: np.ndarray | None = None) -> int:
    blob = np.asarray(vec, dtype=np.float32).tobytes() if vec is not None else None
    cur = conn.execute(
        "INSERT INTO chunks (episode_id, chunk_index, section_title, text, embedding) VALUES (?, ?, ?, ?, ?)",
        (episode_id, idx, section_title, text, blob),
    )
    return int(cur.lastrowid)


def _deterministic_embed(texts: Sequence[str]) -> np.ndarray:
    vecs = []
    for t in texts:
        low = t.lower()
        v = np.array([
            1.0 if ("covered call" in low or "jepi" in low or "备兑" in low) else 0.05,
            1.0 if ("reit" in low or "affo" in low or "地产" in low) else 0.05,
            1.0 if ("rrsp" in low or "tfsa" in low or "税务" in low) else 0.05,
            0.1 + (len(t) % 7) * 0.01,
        ], dtype=np.float32)
        vecs.append(v / np.linalg.norm(v))
    return np.stack(vecs)


def test_build_embedding_input_deduplicates_heading():
    assert uh.build_embedding_input("备兑期权机制", "正文内容") == "备兑期权机制\n正文内容"
    assert uh.build_embedding_input("备兑期权机制", "## 备兑期权机制\n正文内容") == "## 备兑期权机制\n正文内容"
    assert uh.build_embedding_input("", "仅正文") == "仅正文"


def test_incremental_embedding_hash_dedup_and_precomputed_preservation(cluster_cfg):
    conn = get_connection(cluster_cfg["paths"]["db_path"])
    ep1 = _insert_episode(conn, "ep1.srt", "期权收益")
    pre_vec = np.array([0.8, 0.2, 0.0, 0.0], dtype=np.float32)
    c1 = _insert_chunk(conn, ep1, 0, "已有向量小节", "precomputed JEPI covered call", vec=pre_vec)
    c2 = _insert_chunk(conn, ep1, 1, "待嵌入小节", "REITs AFFO commercial real estate", vec=None)
    conn.commit()

    calls = []
    def spy_embed(texts: Sequence[str]) -> np.ndarray:
        calls.append(list(texts))
        return _deterministic_embed(texts)

    # First run: c1 preserved (backfilled meta), c2 embedded
    st1 = uh.embed_chunks_incremental(conn, cluster_cfg, embed_fn=spy_embed, model_name="test-model")
    assert st1["backfilled_meta_count"] == 1
    assert st1["embedded_count"] == 1
    assert len(calls) == 1 and len(calls[0]) == 1

    # Verify c1 kept original precomputed vector
    row1 = conn.execute("SELECT embedding FROM chunks WHERE id = ?", (c1,)).fetchone()
    assert np.allclose(np.frombuffer(row1["embedding"], dtype=np.float32), pre_vec)

    # Second run: zero re-embedding
    st2 = uh.embed_chunks_incremental(conn, cluster_cfg, embed_fn=spy_embed, model_name="test-model")
    assert st2["embedded_count"] == 0
    assert st2["skipped_count"] == 2
    assert len(calls) == 1

    # Mutate c2 text -> only c2 re-embedded
    conn.execute("UPDATE chunks SET text = ? WHERE id = ?", ("RRSP TFSA 税务优化新内容", c2))
    conn.commit()
    st3 = uh.embed_chunks_incremental(conn, cluster_cfg, embed_fn=spy_embed, model_name="test-model")
    assert st3["embedded_count"] == 1
    assert st3["skipped_count"] == 1
    assert len(calls) == 2
    conn.close()


def test_ollama_embedder_api_embed_and_fallback(monkeypatch):
    class FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")
        def json(self):
            return self._payload

    seen_urls = []
    def fake_post(url, json=None, timeout=None, headers=None):
        seen_urls.append(url)
        if url.endswith("/api/embed"):
            return FakeResp(404, {})
        return FakeResp(200, {"embedding": [3.0, 4.0]})

    monkeypatch.setattr(uh.requests, "post", fake_post)
    emb = uh.OllamaEmbedder("http://localhost:11434", "nomic-embed-text")
    out = emb(["chunk a", "chunk b"])
    assert out.shape == (2, 2)
    assert np.allclose(out[0], [0.6, 0.8], atol=1e-5)
    assert seen_urls[0].endswith("/api/embed")
    assert seen_urls[1].endswith("/api/embeddings")


@pytest.mark.parametrize("n_chunks", [0, 1, 2, 3, 5])
def test_small_n_edge_cases_never_crash(cluster_cfg, n_chunks: int):
    conn = get_connection(cluster_cfg["paths"]["db_path"])
    ep = _insert_episode(conn, "small.srt", "小样本测试")
    rng = np.random.default_rng(7)
    for i in range(n_chunks):
        v = rng.normal(size=(8,)).astype(np.float32)
        _insert_chunk(conn, ep, i, f"小节 {i}", f"Covered call ETF topic chunk number {i}", vec=v)
    conn.commit()

    res = uh.run_clustering_pipeline(cluster_cfg, conn=conn)
    map_file = Path(res["map_path"])
    assert map_file.exists()
    loaded = json.loads(map_file.read_text(encoding="utf-8"))
    assert loaded["point_count"] == n_chunks
    if n_chunks == 0:
        assert loaded["status"] == "empty"
    elif n_chunks == 1:
        assert loaded["status"] == "ok"
        assert loaded["method"] == "single_point"
        assert loaded["cluster_count"] == 1
    else:
        assert loaded["status"] == "ok"
        assert len(loaded["points"]) == n_chunks
        assert conn.execute("SELECT COUNT(*) FROM chunk_clusters").fetchone()[0] == n_chunks
    conn.close()


def test_umap_hdbscan_full_pipeline_and_web_api_alignment(cluster_cfg):
    conn = get_connection(cluster_cfg["paths"]["db_path"])
    rng = np.random.default_rng(42)

    centers = [
        ("covered_calls", "备兑看涨期权", "JEPI covered call option income yield", np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)),
        ("reits", "房地产信托", "REITs AFFO commercial real estate cap rate", np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)),
        ("retirement_tax", "退休税务", "RRSP TFSA retirement tax withholding Canada", np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32)),
    ]
    for g_idx, (slug, sec, body, center) in enumerate(centers):
        for ep_i in range(3):
            ep_id = _insert_episode(conn, f"{slug}_{ep_i}.srt", f"{sec} 第{ep_i + 1}期")
            for ch_i in range(2):
                vec = center + rng.normal(scale=0.05, size=center.shape).astype(np.float32)
                _insert_chunk(conn, ep_id, ch_i, f"{sec}核心机制", f"{body} episode {ep_i} part {ch_i}", vec=vec)
    conn.commit()

    res = uh.run_clustering_pipeline(cluster_cfg, conn=conn)
    assert res["status"] == "ok"
    assert res["point_count"] == 18
    assert res["cluster_count"] >= 2

    # If umap and hdbscan are installed (e.g., inside .venv or Docker), assert real UMAP+HDBSCAN ran
    try:
        import umap  # noqa: F401
        import hdbscan  # noqa: F401
        assert res["method"] == "umap_hdbscan"
    except ImportError:
        assert res["method"] == "svd_kmeans_fallback"

    # Verify JSON map file & cluster_runs audit row
    map_json = json.loads(Path(res["map_path"]).read_text(encoding="utf-8"))
    assert map_json["point_count"] == 18
    assert all({"chunk_id", "episode_id", "filename", "title", "section_title", "x", "y", "cluster_id", "cluster_label", "snippet"}.issubset(p.keys()) for p in map_json["points"])
    assert all({"cluster_id", "cluster_label", "point_count", "episode_count", "keywords", "centroid"}.issubset(c.keys()) for c in map_json["clusters"])
    run_cnt = conn.execute("SELECT COUNT(*) FROM cluster_runs").fetchone()[0]
    assert run_cnt == 1
    conn.close()

    # Verify web.py GET /api/clusters reads our SQLite rows seamlessly (if fastapi is installed)
    try:
        from fastapi.testclient import TestClient
        from web import create_app
        client = TestClient(create_app(cluster_cfg))
        resp = client.get("/api/clusters")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["point_count"] == 18
        assert body["cluster_count"] == res["cluster_count"]
    except ImportError:
        pass


def test_cli_main_runs_cleanly(cluster_cfg, tmp_path: Path, capsys):
    conn = get_connection(cluster_cfg["paths"]["db_path"])
    ep = _insert_episode(conn, "cli.srt", "CLI 测试")
    _insert_chunk(conn, ep, 0, "小节A", "JEPI covered call", vec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    _insert_chunk(conn, ep, 1, "小节B", "REITs AFFO", vec=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    conn.commit()
    conn.close()

    out_json = tmp_path / "custom_map.json"
    rc = uh.main(["--db", cluster_cfg["paths"]["db_path"], "--output-json", str(out_json)])
    assert rc == 0
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["point_count"] == 2
    assert out_json.exists()
