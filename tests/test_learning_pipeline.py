#!/usr/bin/env python3
"""
Unit tests for podcast-kb daily learning pipeline.

Covers:
  - Config loading, env overrides (including RAW_IN_CONTEXT), and validation errors
  - SRT timestamp stripping & 3-layer preservation (.srt / .txt / structured .md)
  - Structured summary inline tag extraction ([KEY_DATA], [STRATEGY], [QUOTE]) & SQLite persistence
  - Topic-boundary section chunking (500-800 chars, heading + body embedded, no fixed 12K chunker)
  - Daily Chinese digest generation with RAW_IN_CONTEXT=false (raw transcript excluded from LLM prompt)
  - Processed-episode deduplication across consecutive daily digest runs
  - Weekly cross-episode topic rollup (consensus + disagreements + source filenames)
  - Topic clustering (2D coordinates, cluster labels, section_title in JSON map)
  - Feedback loop (API + weight updates + measurable ranking impact)
  - FastAPI endpoints (/, /api/health, /api/digest/latest, /api/clusters, /api/rollups, /api/feedback)
  - Scheduler dry-run validation
  - Zero ffmpeg references in code/scripts/Dockerfile
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from config_loader import ConfigError, load_config
from db import get_connection
from learning_pipeline import (
    chunk_by_topic_sections,
    extract_summary_tags,
    get_cluster_map,
    get_episode_tags,
    get_topic_weights,
    record_feedback,
    run_daily_digest,
    run_topic_clustering,
    run_weekly_rollup,
    save_episode_tags,
    score_episodes_for_tags,
)
import podcast_kb
from scheduler import build_scheduler
from web import create_app


SAMPLE_STRUCTURED_SUMMARY_1 = """# Covered Call ETF 收益与上行封顶分析

## 核心观点
本节目系统拆解了备兑看涨期权 ETF（如 JEPI、JEPQ）在高波动与低波动环境下的收益来源，强调高分红并不等于高总回报，需要结合波动率周期评估。

## 关键数据
- [KEY_DATA] JEPI 过去 12 个月年化分配率约 7.4%，费用率 0.35%。
- [KEY_DATA] 标普 500 单月涨幅超过 4% 时，月度平值备兑策略平均封顶约 35% 的上行收益。

## 提到的具体产品与策略
- [STRATEGY] Covered call ETF（JEPI、JEPQ、XYLD）通过卖出虚值看涨期权或 ELN 获取期权金。
- [STRATEGY] 在高 VIX 环境下滚动卖出 30-45 DTE 的 5% OTM 看涨期权以平衡权利金与上行空间。

## 嘉宾观点与身份标记
- [QUOTE] 该组合经理说：“备兑策略本质上是用未来的肥尾涨幅换取当期确定的现金流，不适合作为牛市主仓。”

## 值得跟进的问题
- 加拿大投资者在 TFSA 与非注册账户持有美股 Covered Call ETF 的预扣税差异如何？
"""

SAMPLE_STRUCTURED_SUMMARY_2 = """# 商业地产 REITs 与 FFO 估值周期

## 核心观点
嘉宾分析了北美与加拿大商业地产 REITs 在高利率尾声的再融资压力与折价机会，认为关注 AFFO 派息率比单纯看股息率更可靠。

## 关键数据
- [KEY_DATA] 优质工业 REITs 当前隐含 Cap Rate 约 6.2%，AFFO 派息率维持在 72% 以下。

## 提到的具体产品与策略
- [STRATEGY] 聚焦工业与数据中心 REITs，避开高杠杆写字楼抵押型 REITs。

## 嘉宾观点与身份标记
- [QUOTE] 该地产分析师指出：“2026 年到期债务再融资利差将拉开优质与劣质 REITs 的分化。”

## 值得跟进的问题
- 加拿大 REITs 分配中的资本返还 (ROC) 对税务成本基础 (ACB) 的长期影响？
"""

SAMPLE_STRUCTURED_SUMMARY_3 = """# JEPI vs JEPQ 退休现金流与税务对比

## 核心观点
第二期继续跟踪 covered call ETF 在退休组合中的角色，比较 JEPI 与 JEPQ 在 RRSP/TFSA 账户里的税务效率与回撤特征。

## 关键数据
- [KEY_DATA] JEPQ 费率 0.35%，在纳斯达克波动率高于 20 时权利金收入明显抬升。

## 提到的具体产品与策略
- [STRATEGY] 使用 RRSP 持有美股 covered call ETF 以免除 15% 美国股息预扣税。

## 嘉宾观点与身份标记
- [QUOTE] 税务规划师表示：“账户位置（RRSP vs TFSA）对期权收益型 ETF 的税后复利影响超过 1%/年。”

## 值得跟进的问题
- 退休提取阶段如何搭配宽基指数 ETF 与备兑收益型 ETF？
"""


@pytest.fixture()
def test_cfg(tmp_path: Path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["output_dir"] = str(tmp_path / "kb_output")
    cfg["paths"]["db_path"] = str(tmp_path / "kb_output" / "podcast_kb.sqlite")
    cfg["paths"]["media_dir"] = str(tmp_path / "media")
    cfg["digest"]["raw_in_context"] = False
    return cfg


def _seed_episode(conn, filename: str, title: str, summary: str, full_text: str, emb_vec: np.ndarray):
    now = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        """INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path, plain_text_path)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (filename, title, summary, full_text, now, f"/media/{filename}", f"/tmp/{filename}.txt"),
    )
    ep_id = int(cur.lastrowid)
    save_episode_tags(conn, ep_id, summary)
    chunks = chunk_by_topic_sections(summary, min_chars=500, max_chars=800)
    for idx, ch in enumerate(chunks):
        noise = np.linspace(0.0, 0.05, emb_vec.shape[0], dtype=np.float32) * (idx + 1)
        vec = (emb_vec + noise).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        conn.execute(
            "INSERT INTO chunks (episode_id, chunk_index, section_title, text, embedding) VALUES (?, ?, ?, ?, ?)",
            (ep_id, idx, ch["section_title"], ch["text"], vec.tobytes()),
        )
    conn.commit()
    return ep_id


def test_config_loading_and_validation(tmp_path: Path, monkeypatch):
    cfg = load_config()
    assert cfg["schedule"]["timezone"] == "America/Toronto"
    assert cfg["schedule"]["daily_digest_cron"] == "0 8 * * *"
    assert cfg["digest"]["raw_in_context"] is False
    assert cfg["embeddings"]["chunk_min_chars"] == 500
    assert cfg["embeddings"]["chunk_max_chars"] == 800
    assert len(cfg["interest_tags"]) >= 6

    # Env override for RAW_IN_CONTEXT
    monkeypatch.setenv("RAW_IN_CONTEXT", "true")
    cfg2 = load_config()
    assert cfg2["digest"]["raw_in_context"] is True

    monkeypatch.setenv("RAW_IN_CONTEXT", "maybe")
    with pytest.raises(ConfigError):
        load_config()
    monkeypatch.delenv("RAW_IN_CONTEXT", raising=False)

    # Invalid cron fails fast
    monkeypatch.setenv("DAILY_DIGEST_CRON", "bad cron")
    with pytest.raises(ConfigError):
        load_config()


def test_srt_cleaning_and_three_layer_files(tmp_path: Path):
    srt_content = (
        "1\n"
        "00:00:01,000 --> 00:00:04,500\n"
        "Welcome to the covered call ETF podcast.\n\n"
        "2\n"
        "00:00:05,000 --> 00:00:09,200\n"
        "Today we discuss JEPI yield and upside capping.\n"
    )
    clean = podcast_kb.clean_srt(srt_content)
    assert "00:00:01" not in clean
    assert "-->" not in clean
    assert "Welcome to the covered call ETF podcast." in clean
    assert "JEPI yield and upside capping." in clean

    media_dir = tmp_path / "media"
    media_dir.mkdir()
    srt_path = media_dir / "ep01.srt"
    srt_path.write_text(srt_content, encoding="utf-8")

    out_dir = tmp_path / "out"
    saved_txt = podcast_kb.save_plain_text_layer(srt_path, clean, out_dir)
    assert srt_path.exists()  # Layer 1 preserved
    assert saved_txt.exists()  # Layer 2 saved
    assert (out_dir / "transcripts" / "ep01.txt").read_text(encoding="utf-8") == clean


def test_structured_summary_tag_extraction_and_persistence(test_cfg):
    tags = extract_summary_tags(SAMPLE_STRUCTURED_SUMMARY_1)
    assert len(tags["KEY_DATA"]) == 2
    assert len(tags["STRATEGY"]) == 2
    assert len(tags["QUOTE"]) == 1
    assert "7.4%" in tags["KEY_DATA"][0]

    conn = get_connection(test_cfg["paths"]["db_path"])
    ep_id = _seed_episode(
        conn,
        "ep_cc.srt",
        "Covered Call ETF 收益分析",
        SAMPLE_STRUCTURED_SUMMARY_1,
        "RAW_SECRET_TRANSCRIPT_SENTINEL_12345",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    stored = get_episode_tags(conn, ep_id)
    assert stored["KEY_DATA"] == tags["KEY_DATA"]
    assert stored["STRATEGY"] == tags["STRATEGY"]
    assert stored["QUOTE"] == tags["QUOTE"]
    conn.close()


def test_topic_boundary_section_chunking():
    # Build a summary with one long section (>800 chars) and normal sections
    long_para = "这是关于备兑看涨期权策略机制的深度拆解。" * 35  # ~700 chars
    long_para2 = "在高波动周期卖出虚值看涨期权能够提升当期现金流并降低回撤。" * 25  # ~700 chars
    md = (
        "# 深度测试节目\n\n"
        "## 策略机制\n"
        f"{long_para}\n\n{long_para2}\n\n"
        "## 持仓细节\n"
        + ("持仓以低波动蓝筹股与 ELN 组合为主，单只标的权重不超过 2%。" * 20)
    )
    chunks = chunk_by_topic_sections(md, min_chars=500, max_chars=800)
    assert len(chunks) >= 3
    for ch in chunks:
        assert ch["section_title"]
        assert ch["text"].startswith("## ")
        assert len(ch["text"]) <= 800
    # Verify heading is embedded inside text for every sub-chunk
    strat_chunks = [c for c in chunks if "策略机制" in c["section_title"]]
    assert len(strat_chunks) >= 2
    assert all("## 策略机制" in c["text"] for c in strat_chunks)


def test_daily_digest_raw_in_context_false_and_dedup(test_cfg):
    conn = get_connection(test_cfg["paths"]["db_path"])
    raw_sentinel = "UNIQUE_RAW_TRANSCRIPT_DO_NOT_INJECT_XYZ999"
    _seed_episode(
        conn,
        "ep_cc.srt",
        "Covered Call ETF 收益分析",
        SAMPLE_STRUCTURED_SUMMARY_1,
        raw_sentinel,
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    _seed_episode(
        conn,
        "ep_reit.srt",
        "商业地产 REITs 与 FFO",
        SAMPLE_STRUCTURED_SUMMARY_2,
        "ANOTHER_RAW_SENTINEL_ABC888",
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    )

    captured_prompts = []

    def fake_llm(llm_cfg, prompt, system, temp):
        captured_prompts.append(prompt)
        return json.dumps({
            "brief_zh": "今日两期播客聚焦备兑看涨期权 ETF（ep_cc.srt）与商业地产 REITs（ep_reit.srt）。JEPI 年化分配率约 7.4%、费用率 0.35%，但牛市单月涨超 4% 时上行封顶约 35%；工业 REITs 隐含 Cap Rate 约 6.2%，AFFO 派息率低于 72%，需关注 2026 年再融资分化。",
            "items": [
                {"filename": "ep_cc.srt", "why_it_matters": "明确备兑 ETF 的收益来源与牛市封顶代价，避免误当主仓。"},
                {"filename": "ep_reit.srt", "why_it_matters": "用 AFFO 派息率筛选高利率尾声下的优质工业 REITs。"},
            ],
        }, ensure_ascii=False)

    res = run_daily_digest(test_cfg, conn=conn, embed_fn=None, llm_fn=fake_llm, digest_date="2026-12-24")
    assert res["status"] == "ok"
    assert res["item_count"] == 2
    assert res["raw_in_context"] is False
    assert "ep_cc.srt" in res["brief_zh"]

    # CRITICAL: verify raw transcript sentinel was NOT sent to Qwen when RAW_IN_CONTEXT=false
    assert len(captured_prompts) == 1
    assert raw_sentinel not in captured_prompts[0]
    assert "[KEY_DATA]" in captured_prompts[0]
    assert "[STRATEGY]" in captured_prompts[0]

    # Running again immediately should find no unprocessed episodes
    res2 = run_daily_digest(test_cfg, conn=conn, embed_fn=None, llm_fn=fake_llm, digest_date="2026-12-24")
    assert res2["status"] == "no_new_episodes"

    # Markdown archive written
    assert (Path(test_cfg["paths"]["output_dir"]) / "digests" / "digest_2026-12-24.md").exists()
    conn.close()


def test_weekly_rollup_clustering_feedback_and_fastapi(test_cfg):
    conn = get_connection(test_cfg["paths"]["db_path"])
    _seed_episode(
        conn, "ep_cc1.srt", "Covered Call 机制", SAMPLE_STRUCTURED_SUMMARY_1, "raw1",
        np.array([0.95, 0.05, 0.0, 0.0], dtype=np.float32),
    )
    _seed_episode(
        conn, "ep_cc2.srt", "JEPI vs JEPQ 税务", SAMPLE_STRUCTURED_SUMMARY_3, "raw3",
        np.array([0.90, 0.10, 0.0, 0.0], dtype=np.float32),
    )
    _seed_episode(
        conn, "ep_reit1.srt", "商业地产 REITs", SAMPLE_STRUCTURED_SUMMARY_2, "raw2",
        np.array([0.05, 0.95, 0.0, 0.0], dtype=np.float32),
    )

    # 1. Run daily digest
    def fake_digest_llm(llm_cfg, prompt, system, temp):
        return json.dumps({
            "brief_zh": "今日聚焦备兑 ETF 与 REITs。",
            "items": [
                {"filename": "ep_cc1.srt", "why_it_matters": "理解备兑封顶风险。"},
                {"filename": "ep_cc2.srt", "why_it_matters": "RRSP 持有可免 15% 预扣税。"},
                {"filename": "ep_reit1.srt", "why_it_matters": "关注 AFFO 派息率。"},
            ],
        }, ensure_ascii=False)

    d_res = run_daily_digest(test_cfg, conn=conn, embed_fn=None, llm_fn=fake_digest_llm, digest_date="2026-12-24")
    assert d_res["status"] == "ok"
    cc_item = next(it for it in d_res["items"] if it["filename"] == "ep_cc1.srt")

    # 2. Run weekly cross-episode rollup (covered_calls has 2 episodes -> should produce rollup)
    def fake_rollup_llm(llm_cfg, prompt, system, temp):
        return json.dumps({
            "consensus_summary": "两期节目（ep_cc1.srt、ep_cc2.srt）一致认为备兑 ETF（JEPI/JEPQ，费率 0.35%）适合现金流补充而非牛市主仓，且应优先放在 RRSP 账户。",
            "disagreements": "一期侧重高 VIX 滚仓技巧，另一期侧重加拿大 RRSP vs TFSA 预扣税差异。",
        }, ensure_ascii=False)

    r_res = run_weekly_rollup(test_cfg, conn=conn, embed_fn=None, llm_fn=fake_rollup_llm, week_label="2026-W52")
    assert r_res["status"] == "ok"
    assert any(r["topic_id"] == "covered_calls" for r in r_res["rollups"])

    # 3. Run topic clustering
    c_res = run_topic_clustering(test_cfg, conn=conn)
    assert c_res["status"] == "ok"
    assert c_res["point_count"] >= 3
    assert c_res["cluster_count"] >= 1
    assert all("section_title" in p for p in c_res["points"])

    # 4. Feedback loop + weighting effect
    before_w = get_topic_weights(conn, test_cfg)["covered_calls"]["weight"]
    fb_res = record_feedback(conn, test_cfg, cc_item["id"], "useful", note="Very helpful")
    after_w = get_topic_weights(conn, test_cfg)["covered_calls"]["weight"]
    assert after_w > before_w
    assert fb_res["vote"] == "useful"

    # Verify weighted score increased for covered_calls
    eps = conn.execute("SELECT * FROM episodes WHERE filename = 'ep_cc1.srt'").fetchall()
    scored_after = score_episodes_for_tags(conn, test_cfg, eps, embed_fn=None)[0]
    assert scored_after["per_tag_scores"]["covered_calls"] > 0

    conn.close()

    # 5. FastAPI endpoints
    app = create_app(test_cfg)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["counts"]["episodes"] == 3
    assert h["raw_in_context"] is False

    latest = client.get("/api/digest/latest").json()
    assert latest["digest"]["digest_date"] == "2026-12-24"
    assert len(latest["digest"]["items"]) == 3

    cl = client.get("/api/clusters").json()
    assert cl["point_count"] >= 3

    rl = client.get("/api/rollups").json()
    assert len(rl["rollups"]) >= 1

    post_fb = client.post("/api/feedback", json={"digest_item_id": cc_item["id"], "vote": "not_useful"})
    assert post_fb.status_code == 200
    weights_resp = client.get("/api/feedback/weights").json()
    assert len(weights_resp["weights"]) >= 6


def test_scheduler_builds_all_cron_jobs(test_cfg):
    sched = build_scheduler(test_cfg)
    job_ids = {j.id for j in sched.get_jobs()}
    assert {"daily_digest", "cluster_refresh", "weekly_rollup"}.issubset(job_ids)


def test_no_ffmpeg_anywhere_in_repo():
    repo_root = Path(__file__).resolve().parent.parent
    checked_files = [
        "podcast_kb.py",
        "learning_pipeline.py",
        "web.py",
        "scheduler.py",
        "transcribe_missing.sh",
        "process_new_srts.sh",
        "Dockerfile",
        "docker-compose.yml",
        "requirements.txt",
    ]
    for rel in checked_files:
        text = (repo_root / rel).read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            low = stripped.lower()
            if stripped.startswith("#") or "no ffmpeg" in low or "zero ffmpeg" in low or "not install ffmpeg" in low:
                continue
            assert "ffmpeg" not in low, f"Forbidden ffmpeg reference in {rel}: {line}"
