#!/usr/bin/env python3
"""Tests for weekly_rollup.py cross-episode Chinese consensus aggregation."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config_loader import load_config
from db import get_connection
from llm_client import LLMError
import weekly_rollup as wr


@pytest.fixture
def rollup_cfg(tmp_path: Path):
    cfg = load_config()
    cfg["paths"]["output_dir"] = str(tmp_path / "kb_output")
    cfg["paths"]["db_path"] = str(tmp_path / "kb_output" / "podcast_kb.sqlite")
    return cfg


def _seed_clustered_episodes(conn):
    now = datetime.now(timezone.utc)
    recent_1 = (now - timedelta(days=1)).isoformat()
    recent_2 = (now - timedelta(days=3)).isoformat()
    old_ts = (now - timedelta(days=40)).isoformat()

    def add_ep(fn, title, ts):
        return int(conn.execute(
            "INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path) VALUES (?, ?, ?, ?, ?, ?)",
            (fn, title, "", "", ts, f"/media/{fn}"),
        ).lastrowid)

    def add_clustered_chunk(ep_id, fn, title, sec, text, cid, clabel):
        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        ch_id = int(conn.execute(
            "INSERT INTO chunks (episode_id, chunk_index, section_title, text, embedding) VALUES (?, 0, ?, ?, ?)",
            (ep_id, sec, text, vec),
        ).lastrowid)
        conn.execute(
            """
            INSERT INTO chunk_clusters
                (chunk_id, episode_id, filename, title, section_title, x, y, cluster_id, cluster_label, snippet, method, updated_at)
            VALUES (?, ?, ?, ?, ?, 0.1, 0.2, ?, ?, ?, 'umap_hdbscan', ?)
            """,
            (ch_id, ep_id, fn, title, sec, cid, clabel, text[:120], recent_1),
        )
        return ch_id

    # Cluster 0: 2 recent episodes (should be rolled up) + 1 old episode (excluded by days=7)
    e1 = add_ep("ep_jepi_1.srt", "JEPI 备兑策略拆解", recent_1)
    e2 = add_ep("ep_jepi_2.srt", "JEPQ 税务与现金流", recent_2)
    e_old = add_ep("ep_jepi_old.srt", "旧期备兑回顾", old_ts)
    add_clustered_chunk(e1, "ep_jepi_1.srt", "JEPI 备兑策略拆解", "封顶风险与现金流", "备兑看涨期权 ETF 在震荡市提供稳定分红，但牛市上行空间受限。", 0, "Covered Calls (备兑看涨期权)")
    add_clustered_chunk(e2, "ep_jepi_2.srt", "JEPQ 税务与现金流", "RRSP 账户税务优势", "加拿大投资者在 RRSP 中持有美股备兑 ETF 可豁免 15% 预扣税。", 0, "Covered Calls (备兑看涨期权)")
    add_clustered_chunk(e_old, "ep_jepi_old.srt", "旧期备兑回顾", "历史回测", "40 天前的历史回顾节目，不应进入 7 天周报。", 0, "Covered Calls (备兑看涨期权)")

    # Cluster 1: only 1 episode (skipped when min_episodes=2)
    e3 = add_ep("ep_reit_1.srt", "商业地产 REITs", recent_1)
    add_clustered_chunk(e3, "ep_reit_1.srt", "商业地产 REITs", "AFFO 指标", "关注 REITs 的 AFFO 派息率与租约期限。", 1, "REITs (房地产信托)")

    # Noise cluster -1: 2 episodes (excluded unless include_noise=True)
    e4 = add_ep("ep_noise_1.srt", "杂谈 1", recent_1)
    e5 = add_ep("ep_noise_2.srt", "杂谈 2", recent_2)
    add_clustered_chunk(e4, "ep_noise_1.srt", "杂谈 1", "闲聊", "无明确主题的杂谈片段。", -1, "Unclustered / Noise")
    add_clustered_chunk(e5, "ep_noise_2.srt", "杂谈 2", "闲聊", "另一期无明确主题的杂谈。", -1, "Unclustered / Noise")
    conn.commit()


def test_weekly_rollup_with_mocked_llm_and_idempotency(rollup_cfg):
    conn = get_connection(rollup_cfg["paths"]["db_path"])
    _seed_clustered_episodes(conn)

    prompts_seen = []
    def fake_llm(llm_cfg, prompt, system, temp):
        prompts_seen.append(prompt)
        return json.dumps({
            "consensus_summary": "两期节目（ep_jepi_1.srt、ep_jepi_2.srt）达成共识：备兑 ETF 适合补充现金流，且加拿大投资者优先在 RRSP 持有以节省 15% 预扣税。",
            "key_takeaways": ["震荡市现金流稳定但牛市上行受限", "RRSP 账户可免美股分红 15% 预扣税"],
            "disagreements": "一期强调收益封顶风险，另一期侧重跨境税务账户配置。",
        }, ensure_ascii=False)

    res = wr.run_weekly_cluster_rollup(rollup_cfg, conn=conn, llm_fn=fake_llm, days=7, min_episodes=2, week_label="2026-W52")
    assert res["status"] == "ok"
    assert len(res["rollups"]) == 1
    r = res["rollups"][0]
    assert r["topic_id"] == "cluster_0"
    assert r["episode_count"] == 2
    assert set(r["source_filenames"]) == {"ep_jepi_1.srt", "ep_jepi_2.srt"}
    assert "ep_jepi_old.srt" not in r["source_filenames"]
    assert r["used_fallback"] is False
    assert len(r["key_takeaways"]) == 2

    # Verify Markdown & JSON exports
    md_path = Path(res["markdown_path"])
    json_path = Path(res["json_path"])
    assert md_path.exists() and json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "2026-W52" in md_text and "ep_jepi_1.srt" in md_text and "关键要点" in md_text
    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_data["rollup_count"] == 1

    # Re-run same week -> idempotent (still 1 row in topic_rollups)
    wr.run_weekly_cluster_rollup(rollup_cfg, conn=conn, llm_fn=fake_llm, days=7, min_episodes=2, week_label="2026-W52")
    cnt = conn.execute("SELECT COUNT(*) FROM topic_rollups WHERE week_label = '2026-W52' AND topic_id = 'cluster_0'").fetchone()[0]
    assert cnt == 1
    conn.close()

    # Verify web.py GET /api/rollups returns our rollup seamlessly (if fastapi is installed)
    try:
        from fastapi.testclient import TestClient
        from web import create_app
        client = TestClient(create_app(rollup_cfg))
        api_res = client.get("/api/rollups")
        assert api_res.status_code == 200
        rollups = api_res.json()["rollups"]
        assert any(x["topic_id"] == "cluster_0" and x["week_label"] == "2026-W52" for x in rollups)
    except ImportError:
        pass


def test_weekly_rollup_extractive_fallback_when_llm_fails(rollup_cfg):
    conn = get_connection(rollup_cfg["paths"]["db_path"])
    _seed_clustered_episodes(conn)

    def failing_llm(llm_cfg, prompt, system, temp):
        raise LLMError("Ollama unreachable")

    res = wr.run_weekly_cluster_rollup(rollup_cfg, conn=conn, llm_fn=failing_llm, days=7, min_episodes=2, week_label="2026-W52")
    assert res["status"] == "ok"
    assert len(res["rollups"]) == 1
    r = res["rollups"][0]
    assert r["used_fallback"] is True
    assert r["model_used"] == "extractive_fallback"
    assert "Covered Calls" in r["consensus_summary"]
    assert len(r["key_takeaways"]) >= 2
    conn.close()


def test_weekly_rollup_cli_offline_fallback(rollup_cfg, capsys):
    conn = get_connection(rollup_cfg["paths"]["db_path"])
    _seed_clustered_episodes(conn)
    conn.close()

    rc = wr.main([
        "--db", rollup_cfg["paths"]["db_path"],
        "--output-dir", rollup_cfg["paths"]["output_dir"],
        "--days", "7",
        "--week", "2026-W52",
        "--offline-fallback",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["rollup_count"] == 1
    assert Path(out["markdown_path"]).exists()
    assert Path(out["json_path"]).exists()
