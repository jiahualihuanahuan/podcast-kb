#!/usr/bin/env python3
"""Unit and API tests for podcast-kb FastAPI UI and SQLite feedback weighting."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.app import create_app
from ui.feedback_store import (
    WeightParams,
    compute_weight,
    connect,
    decay_factor,
    topic_weight_map,
    weights_from_signals,
)


def _seed_pipeline_sqlite(db_path: Path, digest_date: str = "2026-12-28") -> None:
    """Create minimal pipeline tables matching db.py for interoperability tests."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS daily_digests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            digest_date TEXT NOT NULL,
            created_at TEXT NOT NULL,
            brief_zh TEXT NOT NULL,
            item_count INTEGER NOT NULL,
            episode_ids_json TEXT NOT NULL,
            model_used TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS digest_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            digest_id INTEGER NOT NULL,
            episode_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            title TEXT NOT NULL,
            matched_tags_json TEXT NOT NULL,
            relevance_score REAL NOT NULL,
            why_it_matters TEXT NOT NULL,
            snippet TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunk_clusters (
            chunk_id INTEGER PRIMARY KEY,
            episode_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            title TEXT NOT NULL,
            section_title TEXT NOT NULL,
            x REAL NOT NULL,
            y REAL NOT NULL,
            cluster_id INTEGER NOT NULL,
            cluster_label TEXT NOT NULL,
            snippet TEXT NOT NULL,
            method TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            digest_item_id INTEGER NOT NULL,
            topic_id TEXT NOT NULL,
            vote TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS topic_weights (
            topic_id TEXT PRIMARY KEY,
            useful_count INTEGER NOT NULL DEFAULT 0,
            not_useful_count INTEGER NOT NULL DEFAULT 0,
            weight REAL NOT NULL DEFAULT 1.0,
            updated_at TEXT NOT NULL
        );
        """
    )
    now = "2026-12-28T13:00:00+00:00"
    cur = conn.execute(
        """INSERT INTO daily_digests (digest_date, created_at, brief_zh, item_count, episode_ids_json, model_used)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (digest_date, now, "今日重点关注 REITs 现金流质量与备兑期权 ETF 收益结构。", 2, "[101, 102]", "qwen3.5:9b"),
    )
    digest_id = cur.lastrowid
    conn.execute(
        """INSERT INTO digest_items
           (digest_id, episode_id, filename, title, matched_tags_json, relevance_score, why_it_matters, snippet, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            digest_id,
            101,
            "ep101_reits.srt",
            "REITs FFO 与资本化率拆解",
            json.dumps(["reits", "etfs"]),
            0.91,
            "用 AFFO 覆盖率筛除高杠杆商业地产陷阱。",
            "对比工业地产与办公楼 REITs 的资本化率利差。",
            now,
        ),
    )
    conn.execute(
        """INSERT INTO digest_items
           (digest_id, episode_id, filename, title, matched_tags_json, relevance_score, why_it_matters, snippet, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            digest_id,
            102,
            "ep102_cc.srt",
            "备兑看涨期权 ETF 上行封顶分析",
            json.dumps(["covered_calls"]),
            0.84,
            "震荡市期权金增厚收益，但单边牛市易跑输宽基指数。",
            "JEPI 与 QYLD 在不同波动率区间的净值表现。",
            now,
        ),
    )
    conn.commit()
    conn.close()


def _write_umap_cluster_json(path: Path) -> None:
    payload = {
        "method": "umap_hdbscan",
        "updated_at": "2026-12-28T13:30:00+00:00",
        "clusters": [
            {"cluster_id": 0, "label": "REITs 与现金流", "keywords": ["reits", "ffo", "cap_rate"]},
            {"cluster_id": 1, "label": "期权收益 ETF", "keywords": ["covered_calls", "jepi"]},
            {"cluster_id": -1, "label": "噪声 / 离群", "keywords": []},
        ],
        "points": [
            {
                "id": "c1",
                "umap_x": 1.25,
                "umap_y": -0.45,
                "cluster": 0,
                "title": "REITs FFO 估值框架",
                "section_title": "AFFO 覆盖率",
                "filename": "ep101_reits.srt",
                "snippet": "关注租约到期结构与利率敏感度。",
            },
            {
                "id": "c2",
                "umap_x": 1.48,
                "umap_y": -0.32,
                "cluster": 0,
                "title": "商业地产周期复盘",
                "section_title": "资本化率",
                "filename": "ep103_cre.srt",
                "snippet": "高息环境下资本化率扩张的滞后效应。",
            },
            {
                "id": "c3",
                "umap_x": -1.80,
                "umap_y": 2.10,
                "cluster": 1,
                "title": "备兑看涨期权策略",
                "section_title": "波动率与期权金",
                "filename": "ep102_cc.srt",
                "snippet": "隐含波动率上升时卖权收益提高。",
            },
            {
                "id": "c4",
                "umap_x": 0.05,
                "umap_y": 0.02,
                "cluster": -1,
                "title": "杂谈与听众问答",
                "section_title": "Q&A",
                "filename": "ep104_misc.srt",
                "snippet": "零散市场评论，未归入主聚类。",
            },
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_health_and_northyard_ui_page(tmp_path: Path):
    db_path = tmp_path / "kb.sqlite"
    app = create_app(db_path=db_path, output_dir=tmp_path)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["service"] == "podcast-kb-ui"
    assert body["digest_status"] == "empty"
    assert body["cluster_status"] == "empty"

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "播客知识库" in r_index.text
    assert "/static/styles.css" in r_index.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "#f3efe7" in r_css.text  # Northyard warm canvas
    assert "#8c6742" in r_css.text  # Northyard bronze accent
    assert 'data-theme="dark"' in r_css.text


def test_digest_and_clusters_and_feedback_loop_sqlite(tmp_path: Path):
    db_path = tmp_path / "podcast_kb.sqlite"
    _seed_pipeline_sqlite(db_path, digest_date="2026-12-28")
    cluster_json = tmp_path / "clusters" / "clusters.json"
    _write_umap_cluster_json(cluster_json)

    app = create_app(
        db_path=db_path,
        output_dir=tmp_path,
        clusters_path=cluster_json,
    )
    client = TestClient(app)

    # 1. Digest from SQLite
    r_dig = client.get("/api/digest/today?date=2026-12-28")
    assert r_dig.status_code == 200
    dig = r_dig.json()
    assert dig["status"] == "ok"
    assert dig["source"] == "sqlite"
    assert dig["item_count"] == 2
    assert dig["items"][0]["title"] == "REITs FFO 与资本化率拆解"

    # 2. Clusters from UMAP/HDBSCAN JSON (including noise cluster -1)
    r_cl = client.get("/api/clusters")
    assert r_cl.status_code == 200
    cl = r_cl.json()
    assert cl["status"] == "ok"
    assert cl["method"] == "umap_hdbscan"
    assert cl["point_count"] == 4
    assert cl["cluster_count"] == 2
    assert cl["noise_count"] == 1
    assert any(c["is_noise"] for c in cl["clusters"])

    # 3. Vote useful on digest_item #1 -> writes to pipeline 'feedback' table & updates topic_weights
    r_fb1 = client.post(
        "/api/feedback",
        json={
            "target_type": "digest_item",
            "target_id": "1",
            "topic_ids": ["reits", "etfs"],
            "vote": "useful",
            "title": "REITs FFO 与资本化率拆解",
            "note": "干货很足",
        },
    )
    assert r_fb1.status_code == 200
    fb1 = r_fb1.json()
    assert fb1["stored_in"] == "feedback"
    assert fb1["target_feedback"]["useful"] == 1
    assert fb1["updated_weights"]["reits"]["weight"] > 1.0

    # 4. Vote not_useful on cluster #1 -> writes to 'ui_feedback' table & lowers cluster:1 weight
    r_fb2 = client.post(
        "/api/feedback",
        json={
            "target_type": "cluster",
            "target_id": "1",
            "topic_ids": ["cluster:1"],
            "vote": "not_useful",
            "title": "期权收益 ETF",
        },
    )
    assert r_fb2.status_code == 200
    fb2 = r_fb2.json()
    assert fb2["stored_in"] == "ui_feedback"
    assert fb2["updated_weights"]["cluster:1"]["weight"] < 1.0

    # 5. GET /api/weights reflects both signals, and topic_weight_map() matches
    r_w = client.get("/api/weights")
    assert r_w.status_code == 200
    w_data = r_w.json()
    assert w_data["weights"]["reits"]["weight"] == pytest.approx(1.15, abs=1e-4)
    assert w_data["weights"]["cluster:1"]["weight"] == pytest.approx(0.80, abs=1e-4)

    py_map = topic_weight_map(db_path)
    assert py_map["reits"] == pytest.approx(1.15, abs=1e-4)
    assert py_map["cluster:1"] == pytest.approx(0.80, abs=1e-4)

    # 6. Verify pipeline topic_weights cache table was refreshed
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT weight FROM topic_weights WHERE topic_id = 'reits'").fetchone()
        assert row is not None
        assert float(row["weight"]) == pytest.approx(1.15, abs=1e-4)
    finally:
        conn.close()

    # 7. GET /api/feedback filtering
    r_list = client.get("/api/feedback?target_type=cluster&vote=not_useful")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert listed["count"] == 1
    assert listed["signals"][0]["topic_id"] == "cluster:1"


def test_markdown_and_json_digest_loaders(tmp_path: Path):
    db_path = tmp_path / "kb.sqlite"
    digests_dir = tmp_path / "digests"
    digests_dir.mkdir()

    md_file = digests_dir / "digest_2026-12-27.md"
    md_file.write_text(
        """# 每日学习简报 — 2026-12-27

今天聚焦加拿大退休税务账户配置与 A 股宽基估值。

## 来源与重点

- **RRSP 与 TFSA 提取顺序** (ep_tax.srt) [retirement_tax, etfs] — 避免退休后触发 OAS 回收线。
- **中证 500 估值分位** (ep_csi.srt) [china_a_shares] — 流动性改善带动中小盘弹性。
""",
        encoding="utf-8",
    )

    app = create_app(db_path=db_path, output_dir=tmp_path, digest_dir=digests_dir)
    client = TestClient(app)

    r_md = client.get("/api/digest/today?date=2026-12-27")
    assert r_md.status_code == 200
    d = r_md.json()
    assert d["status"] == "ok"
    assert d["source"] == "markdown:digest_2026-12-27.md"
    assert d["item_count"] == 2
    assert d["items"][0]["matched_tags"] == ["retirement_tax", "etfs"]

    # JSON digest takes priority over Markdown for the same date
    json_file = digests_dir / "digest_2026-12-28.json"
    json_file.write_text(
        json.dumps(
            {
                "digest_date": "2026-12-28",
                "brief_zh": "JSON 格式今日简报。",
                "items": [
                    {
                        "id": "j1",
                        "title": "市场微观结构与流动性",
                        "filename": "ep_ms.srt",
                        "matched_tags": ["market_structure"],
                        "why_it_matters": "做市商库存变化领先于波动率拐点。",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    r_js = client.get("/api/digest/today?date=2026-12-28")
    assert r_js.status_code == 200
    dj = r_js.json()
    assert dj["source"] == "json:digest_2026-12-28.json"
    assert dj["item_count"] == 1


def test_nested_clusters_json_and_sqlite_fallback(tmp_path: Path):
    db_path = tmp_path / "kb.sqlite"
    nested_json = tmp_path / "nested_clusters.json"
    nested_json.write_text(
        json.dumps(
            {
                "algorithm": "umap_hdbscan",
                "clusters": [
                    {
                        "id": 0,
                        "name": "税务规划",
                        "top_terms": ["rrsp", "tfsa"],
                        "points": [
                            {"id": "n1", "coords": [0.5, 0.9], "title": "TFSA 额度策略"},
                            {"id": "n2", "coords": [0.7, 1.1], "title": "RRSP 供款时机"},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    app = create_app(db_path=db_path, output_dir=tmp_path, clusters_path=nested_json)
    client = TestClient(app)
    r = client.get("/api/clusters")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["point_count"] == 2
    assert data["cluster_count"] == 1
    assert data["clusters"][0]["label"] == "税务规划"
    assert "rrsp" in data["clusters"][0]["keywords"]


def test_weight_math_clamping_decay_and_validation(tmp_path: Path):
    # Clamping
    p = WeightParams(base_weight=1.0, useful_step=0.15, not_useful_step=0.20, min_weight=0.4, max_weight=2.0)
    assert compute_weight(50, 0, p) == 2.0
    assert compute_weight(0, 50, p) == 0.4

    # Bayesian shrinkage toward base_weight
    p_bayes = WeightParams(base_weight=1.0, useful_step=0.20, not_useful_step=0.20, prior_strength=2.0)
    # 1 useful vote -> raw 1.2, shrunk by 1/(1+2) = 1/3 -> 1.0667
    assert compute_weight(1, 0, p_bayes) == pytest.approx(1.0667, abs=1e-3)

    # Recency decay
    now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=14)).isoformat()
    assert decay_factor(old_ts, now, half_life_days=14.0) == pytest.approx(0.5, abs=1e-3)

    sigs = [
        {"topic_id": "etfs", "vote": "useful", "created_at": now.isoformat()},
        {"topic_id": "etfs", "vote": "useful", "created_at": old_ts},
    ]
    w_decayed = weights_from_signals(sigs, params=WeightParams(half_life_days=14.0), now=now)
    # 1.0 + 0.15 * (1.0 + 0.5) = 1.225
    assert w_decayed["etfs"]["weight"] == pytest.approx(1.225, abs=1e-3)

    # API validation errors
    app = create_app(db_path=tmp_path / "kb.sqlite", output_dir=tmp_path)
    client = TestClient(app)
    assert client.post("/api/feedback", json={"target_type": "topic", "target_id": "etfs", "vote": "meh"}).status_code == 422
    assert client.post("/api/feedback", json={"target_type": "invalid", "target_id": "1", "vote": "useful"}).status_code == 422
    assert client.post("/api/feedback", json={"target_type": "topic", "vote": "useful"}).status_code == 422
