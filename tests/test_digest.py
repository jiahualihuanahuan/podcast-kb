"""Unit tests for the daily learning digest (digest.py). Qwen HTTP calls are mocked."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import digest  # noqa: E402


EPISODES_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT UNIQUE,
    title TEXT,
    summary TEXT,
    full_text TEXT,
    processed_at TEXT,
    source_path TEXT
);
"""

LEGACY_DIGEST_SQL = """
CREATE TABLE IF NOT EXISTS daily_digests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    brief_zh TEXT NOT NULL,
    item_count INTEGER NOT NULL DEFAULT 0,
    episode_ids_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS digest_processed_episodes (
    episode_id INTEGER PRIMARY KEY,
    first_digest_id INTEGER,
    included INTEGER NOT NULL DEFAULT 1,
    processed_at TEXT NOT NULL
);
"""

NOW_ISO = datetime.now(timezone.utc).isoformat()


def make_db(path: Path, episodes, legacy=True) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(EPISODES_SQL)
    if legacy:
        conn.executescript(LEGACY_DIGEST_SQL)
    for fn, title, summary in episodes:
        conn.execute(
            "INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path) VALUES (?, ?, ?, ?, ?, ?)",
            (fn, title, summary, "RAW TRANSCRIPT TEXT", NOW_ISO, ""),
        )
    conn.commit()
    conn.close()


SAMPLE = [
    ("ep_covered_calls.srt", "Covered call income", "## 备兑\n卖出备兑看涨期权可以增强收益，但上行被封顶。"),
    ("ep_reits.srt", "REIT yields", "## REITs\n房地产信托的 FFO 与资本化率决定估值。"),
    ("ep_cooking.srt", "Pasta night", "## 烹饪\n今天讨论意大利面的做法。"),
]


class FakeQwen:
    """Mock LLM: classifies by filename hints and returns a brief JSON."""

    def __init__(self, classify=None, brief=None, fail_classify=False, fail_brief=False):
        self.classify = classify
        self.brief = brief
        self.fail_classify = fail_classify
        self.fail_brief = fail_brief
        self.calls = []

    def __call__(self, qwen, prompt, system):
        self.calls.append((prompt, system))
        if system == digest.CLASSIFY_SYSTEM:
            if self.fail_classify:
                raise digest.DigestLLMError("down")
            if self.classify is not None:
                return self.classify
            results = []
            for line in prompt.splitlines():
                if line.startswith("### id: "):
                    results.append({"id": int(line.split(":")[1]), "_fn": ""})
                elif line.startswith("文件名: ") and results:
                    results[-1]["_fn"] = line.split(": ", 1)[1]
            out = []
            for r in results:
                fn = r["_fn"]
                if "covered" in fn:
                    m = [{"tag_id": "covered_calls", "relevance": 0.9}]
                elif "reits" in fn:
                    m = [{"tag_id": "REITs", "relevance": 0.8}]
                else:
                    m = []
                out.append({"id": r["id"], "matches": m, "reason": "test"})
            return "```json\n" + json.dumps({"results": out}) + "\n```"
        if self.fail_brief:
            raise digest.DigestLLMError("down")
        if self.brief is not None:
            return self.brief
        body = "今日要点：" + "备兑看涨期权可以增强组合现金流，但会限制上行空间；" * 8
        return json.dumps({
            "brief_zh": body,
            "why_it_matters": "帮助判断收益型产品是否适合长期现金流需求。",
            "items": [{"filename": "ep_covered_calls.srt", "why_it_matters": "理解备兑策略的收益与风险。"}],
        }, ensure_ascii=False)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    for k in ("DIGEST_CONFIG_PATH", "PODCAST_KB_DB", "PODCAST_DB", "PODCAST_OUTPUT_DIR", "DIGEST_OUTPUT_DIR",
              "QWEN_API_BASE", "QWEN_BASE_URL", "LLM_BASE_URL", "QWEN_API_TYPE", "LLM_API_TYPE", "QWEN_MODEL",
              "LLM_MODEL", "DAILY_DIGEST_CRON", "TZ", "RAW_IN_CONTEXT"):
        monkeypatch.delenv(k, raising=False)
    c = digest.load_digest_config(ROOT / "digest_config.yaml")
    c["paths"]["db_path"] = str(tmp_path / "kb.sqlite")
    c["paths"]["output_dir"] = str(tmp_path / "digests")
    return c


def rows(db, sql):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql).fetchall()]
    finally:
        conn.close()


# --- config -----------------------------------------------------------------

def test_config_defaults(cfg):
    assert cfg["schedule"] == {"cron": "0 8 * * *", "timezone": "America/Toronto"}
    assert [t["label"] for t in cfg["interest_tags"]] == [
        "covered calls", "REITs", "ETFs", "retirement/tax", "China A-shares", "market structure"
    ]
    assert cfg["qwen"]["model"] == "qwen3.5:9b"


def test_config_env_overrides(monkeypatch, tmp_path):
    for k in ("QWEN_BASE_URL", "LLM_BASE_URL", "LLM_API_TYPE", "LLM_MODEL", "PODCAST_DB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DIGEST_CONFIG_PATH", str(ROOT / "digest_config.yaml"))
    monkeypatch.setenv("QWEN_API_BASE", "http://qwen-host:8000/")
    monkeypatch.setenv("QWEN_API_TYPE", "openai")
    monkeypatch.setenv("QWEN_MODEL", "qwen3.5-9b")
    monkeypatch.setenv("PODCAST_KB_DB", str(tmp_path / "x.sqlite"))
    monkeypatch.setenv("DAILY_DIGEST_CRON", "30 7 * * *")
    monkeypatch.setenv("TZ", "UTC")
    c = digest.load_digest_config()
    assert c["qwen"]["base_url"] == "http://qwen-host:8000"
    assert c["qwen"]["api_type"] == "openai"
    assert c["qwen"]["model"] == "qwen3.5-9b"
    assert c["paths"]["db_path"] == str(tmp_path / "x.sqlite")
    assert c["schedule"] == {"cron": "30 7 * * *", "timezone": "UTC"}


def test_cron_validation():
    assert digest.validate_cron("0  8 * * *") == "0 8 * * *"
    assert digest.validate_cron("*/15 8-10 * * 1,5") == "*/15 8-10 * * 1,5"
    for bad in ("0 8 * *", "61 8 * * *", "0 25 * * *", "abc", "0 8 * * * *"):
        with pytest.raises(digest.DigestConfigError):
            digest.validate_cron(bad)


def test_bad_timezone_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text((ROOT / "digest_config.yaml").read_text(encoding="utf-8").replace(
        'timezone: "America/Toronto"', 'timezone: "Mars/Base"'), encoding="utf-8")
    with pytest.raises(digest.DigestConfigError):
        digest.load_digest_config(p)


def test_check_config_cli(capsys, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.delenv("DAILY_DIGEST_CRON", raising=False)
    assert digest.main(["--check-config", "--config", str(ROOT / "digest_config.yaml")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cron"] == "0 8 * * *" and out["timezone"] == "America/Toronto"


# --- Qwen HTTP ---------------------------------------------------------------

class Resp:
    def __init__(self, payload, status=200):
        self._p = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")

    def json(self):
        return self._p


def test_openai_compatible_endpoint(cfg, monkeypatch):
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["payload"] = json
        return Resp({"choices": [{"message": {"content": "<think>x</think>{\"ok\": 1}"}}]})

    monkeypatch.setattr(digest.requests, "post", fake_post)
    q = dict(cfg["qwen"], api_type="openai", base_url="http://qwen-host:8000")
    assert digest.call_qwen(q, "p", "s", json_mode=True) == '{"ok": 1}'
    assert seen["url"] == "http://qwen-host:8000/v1/chat/completions"
    assert seen["payload"]["messages"][0]["role"] == "system"


def test_ollama_endpoint(cfg, monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen["url"] = url
        return Resp({"response": "hello"})

    monkeypatch.setattr(digest.requests, "post", fake_post)
    assert digest.call_qwen(cfg["qwen"], "p") == "hello"
    assert seen["url"].endswith("/api/generate")


def test_extract_json_variants():
    assert digest.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert digest.extract_json('结果如下：{"a": [1]} 谢谢') == {"a": [1]}
    with pytest.raises(ValueError):
        digest.extract_json("not json")


# --- filtering ---------------------------------------------------------------

def test_semantic_filtering_six_tags(cfg):
    items = [
        {"episode_id": i + 1, "filename": f"f{i}.srt", "title": t, "summary": s, "full_text": ""}
        for i, (t, s) in enumerate([
            ("covered calls", ""), ("REITs", ""), ("ETFs", ""), ("retirement/tax", ""),
            ("China A-shares", ""), ("market structure", ""), ("cooking", ""),
        ])
    ]
    tag_ids = [t["id"] for t in cfg["interest_tags"]]
    results = [{"id": i + 1, "matches": [{"tag_id": tag_ids[i], "relevance": 0.85}]} for i in range(6)]
    results.append({"id": 7, "matches": [{"tag_id": "etfs", "relevance": 0.1}]})  # below threshold
    fake = FakeQwen(classify=json.dumps({"results": results}))
    out = digest.classify_items(items, cfg, llm=fake)
    assert [o["matched_tags"] for o in out] == [[t] for t in tag_ids] + [[]]
    assert all(o["method"] == "qwen" for o in out)


def test_classification_fallback_on_bad_json(cfg):
    items = [{"episode_id": 1, "filename": "a.srt", "title": "REITs", "summary": "房地产信托 FFO", "full_text": ""},
             {"episode_id": 2, "filename": "b.srt", "title": "Pasta", "summary": "意大利面", "full_text": ""}]
    out = digest.classify_items(items, cfg, llm=FakeQwen(classify="totally not json"))
    assert out[0]["method"] == "keyword_fallback" and "reits" in out[0]["matched_tags"]
    assert out[1]["matched_tags"] == []
    out2 = digest.classify_items(items, cfg, llm=FakeQwen(fail_classify=True))
    assert "reits" in out2[0]["matched_tags"]


def test_raw_transcript_not_sent_by_default(cfg):
    fake = FakeQwen()
    item = {"episode_id": 1, "filename": "a.srt", "title": "t", "summary": "摘要内容", "full_text": "RAW TRANSCRIPT TEXT"}
    digest.classify_items([item], cfg, llm=fake)
    assert "RAW TRANSCRIPT TEXT" not in fake.calls[0][0]


# --- digest cycle ------------------------------------------------------------

def test_digest_saved_with_sources_and_why(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE)
    res = digest.run_digest(cfg, llm=FakeQwen())
    assert res["status"] == "ok"
    assert res["item_count"] == 2
    assert set(res["source_files"]) == {"ep_covered_calls.srt", "ep_reits.srt"}
    content = res["content_zh"]
    for fn in res["source_files"]:
        assert fn in content
    assert "为什么重要：帮助判断收益型产品是否适合长期现金流需求。" in content
    assert 150 <= digest.count_zh_chars(content) <= 520

    saved = rows(db, "SELECT * FROM daily_digests")
    assert len(saved) == 1
    row = saved[0]
    assert row["brief_zh"] == content and row["content_zh"] == content
    assert row["status"] == "ok" and row["item_count"] == 2
    assert json.loads(row["source_files"]) == res["source_files"]
    assert set(json.loads(row["matched_tags"])) == {"covered_calls", "reits"}
    assert row["why_it_matters"]
    items = rows(db, "SELECT * FROM digest_items ORDER BY id")
    assert len(items) == 2 and items[0]["why_it_matters"]
    proc = {r["source_file"]: r["matched"] for r in rows(db, "SELECT * FROM digest_processed_items")}
    assert proc == {"ep_covered_calls.srt": 1, "ep_reits.srt": 1, "ep_cooking.srt": 0}
    assert len(rows(db, "SELECT * FROM digest_processed_episodes")) == 3
    assert Path(res["markdown_path"]).read_text(encoding="utf-8").count("为什么重要") >= 1


def test_idempotent_second_run(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE)
    digest.run_digest(cfg, llm=FakeQwen())
    res2 = digest.run_digest(cfg, llm=FakeQwen())
    assert res2["status"] == "no_new_items"
    assert len(rows(db, "SELECT * FROM daily_digests")) == 1


def test_legacy_processed_episodes_respected(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE)
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO digest_processed_episodes (episode_id, included, processed_at) VALUES (1, 1, ?)", (NOW_ISO,))
    conn.commit()
    conn.close()
    res = digest.run_digest(cfg, llm=FakeQwen())
    assert res["source_files"] == ["ep_reits.srt"]


def test_dry_run_writes_nothing(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE)
    res = digest.run_digest(cfg, dry_run=True, llm=FakeQwen())
    assert res["status"] == "ok" and res["dry_run"] is True
    assert rows(db, "SELECT * FROM daily_digests") == []
    conn = sqlite3.connect(db)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    if "digest_processed_items" in names:
        assert rows(db, "SELECT * FROM digest_processed_items") == []
    assert not Path(cfg["paths"]["output_dir"]).exists()
    # Still unprocessed afterwards.
    assert digest.run_digest(cfg, llm=FakeQwen())["item_count"] == 2


def test_no_new_items(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, [])
    fake = FakeQwen()
    res = digest.run_digest(cfg, llm=fake)
    assert res["status"] == "no_new_items" and res["item_count"] == 0
    assert fake.calls == []
    assert rows(db, "SELECT * FROM daily_digests") == []


def test_missing_db(cfg):
    assert digest.run_digest(cfg, llm=FakeQwen())["status"] == "no_new_items"
    assert not Path(cfg["paths"]["db_path"]).exists()


def test_no_matched_items(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, [SAMPLE[2]])
    res = digest.run_digest(cfg, llm=FakeQwen())
    assert res["status"] == "no_matched_items" and res["item_count"] == 0
    assert rows(db, "SELECT * FROM daily_digests") == []
    assert rows(db, "SELECT matched FROM digest_processed_items") == [{"matched": 0}]
    assert digest.run_digest(cfg, llm=FakeQwen())["status"] == "no_new_items"


def test_brief_fallback_and_missing_sources(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE[:2])
    res = digest.run_digest(cfg, llm=FakeQwen(fail_brief=True))
    assert res["status"] == "ok"
    for fn in ("ep_covered_calls.srt", "ep_reits.srt"):
        assert fn in res["content_zh"]
    assert "为什么重要：" in res["content_zh"]

    cfg["paths"]["db_path"] = str(db.parent / "kb2.sqlite")
    make_db(Path(cfg["paths"]["db_path"]), SAMPLE[:2])
    res2 = digest.run_digest(cfg, llm=FakeQwen(brief=json.dumps({"brief_zh": "简报没有写文件名。"}, ensure_ascii=False)))
    assert "来源文件名：" in res2["content_zh"]
    assert "ep_reits.srt" in res2["content_zh"] and "为什么重要：" in res2["content_zh"]


def test_fresh_db_without_legacy_tables(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE, legacy=False)
    res = digest.run_digest(cfg, llm=FakeQwen())
    assert res["status"] == "ok" and res["item_count"] == 2


def test_schema_idempotent(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE)
    conn = digest.connect(str(db))
    digest.ensure_schema(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(daily_digests)")}
    conn.close()
    assert {"id", "digest_date", "created_at", "brief_zh", "matched_tags", "source_files",
            "content_zh", "why_it_matters", "item_count", "status"} <= cols


def test_deferred_matches_beyond_max_items(cfg):
    db = Path(cfg["paths"]["db_path"])
    make_db(db, SAMPLE[:2])
    cfg["digest"]["max_items"] = 1
    r1 = digest.run_digest(cfg, llm=FakeQwen())
    assert r1["source_files"] == ["ep_covered_calls.srt"]
    r2 = digest.run_digest(cfg, llm=FakeQwen())
    assert r2["source_files"] == ["ep_reits.srt"]


# --- scheduler ---------------------------------------------------------------

def test_daemon_reads_schedule_from_config(tmp_path, monkeypatch):
    for k in ("TZ", "DAILY_DIGEST_CRON"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "digest_config.yaml"
    p.write_text((ROOT / "digest_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    digest.run_daemon(str(p), poll_seconds=0, max_loops=0)  # starts and stops cleanly
    c = digest.load_digest_config(p)
    from apscheduler.triggers.cron import CronTrigger
    from zoneinfo import ZoneInfo
    trig = CronTrigger.from_crontab(c["schedule"]["cron"], timezone=ZoneInfo(c["schedule"]["timezone"]))
    nxt = trig.get_next_fire_time(None, datetime(2026, 12, 28, 0, 0, tzinfo=ZoneInfo("America/Toronto")))
    assert (nxt.hour, nxt.minute) == (8, 0)
