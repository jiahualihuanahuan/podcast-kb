#!/usr/bin/env python3
"""
podcast-kb daily learning digest.

Pulls recent, not-yet-digested episode summaries from SQLite, asks the local
Qwen model to classify each one against the configured interest tags, and asks
Qwen to write a ~300-character Chinese learning brief that names the source
files and ends with a "为什么重要" line. Results are stored in SQLite
(daily_digests / digest_items / digest_processed_*) for the web UI.

All tunables live in digest_config.yaml (override path with DIGEST_CONFIG_PATH).

Usage:
  python3 digest.py --once       # run one digest cycle now
  python3 digest.py --dry-run    # classify and print, write nothing
  python3 digest.py --daemon     # run on the cron schedule from the config
  python3 digest.py --check-config
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
import yaml

log = logging.getLogger("podcast-kb-digest")

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "digest_config.yaml"

LLMFn = Callable[[Dict[str, Any], str, str], str]


class DigestConfigError(ValueError):
    """Raised when digest_config.yaml or an environment override is invalid."""


class DigestLLMError(RuntimeError):
    """Raised when the local Qwen endpoint fails."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def validate_cron(expr: str) -> str:
    """Validate a standard 5-field crontab expression and return it normalized."""
    expr = " ".join(str(expr or "").split())
    fields = expr.split(" ")
    if len(fields) != 5:
        raise DigestConfigError(
            f"cron must have 5 fields (minute hour day month weekday), got {expr!r}"
        )
    try:
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        CronTrigger = None  # type: ignore[assignment]
    if CronTrigger is not None:
        try:
            CronTrigger.from_crontab(expr)
        except ValueError as exc:
            raise DigestConfigError(f"invalid cron expression {expr!r}: {exc}") from exc
        return expr
    ranges = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
    for field, (lo, hi) in zip(fields, ranges):
        for part in field.split(","):
            m = re.fullmatch(r"(\*|\d+)(?:-(\d+))?(?:/(\d+))?", part)
            if not m:
                raise DigestConfigError(f"invalid cron field {field!r} in {expr!r}")
            for g in (m.group(1), m.group(2)):
                if g and g != "*" and not (lo <= int(g) <= hi):
                    raise DigestConfigError(f"cron value {g} out of range in {expr!r}")
    return expr


def _env(*names: str) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v is not None and v.strip() != "":
            return v.strip()
    return None


def _resolve(raw: str, base: Path) -> str:
    p = Path(raw).expanduser()
    return str(p if p.is_absolute() else (base / p).resolve())


def load_digest_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path or _env("DIGEST_CONFIG_PATH") or DEFAULT_CONFIG)
    if not cfg_path.is_file():
        raise DigestConfigError(f"digest config not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise DigestConfigError(f"invalid YAML in {cfg_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DigestConfigError(f"{cfg_path} must contain a YAML mapping")
    base = cfg_path.resolve().parent

    sched = dict(raw.get("schedule") or {})
    sched["cron"] = validate_cron(_env("DAILY_DIGEST_CRON") or sched.get("cron") or "0 8 * * *")
    tz = _env("TZ") or str(sched.get("timezone") or "America/Toronto")
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise DigestConfigError(f"unknown timezone {tz!r}") from exc
    sched["timezone"] = tz

    qwen = dict(raw.get("qwen") or {})
    qwen["api_type"] = (_env("QWEN_API_TYPE", "LLM_API_TYPE") or str(qwen.get("api_type") or "ollama")).lower()
    if qwen["api_type"] not in ("ollama", "openai"):
        raise DigestConfigError(f"qwen.api_type must be 'ollama' or 'openai', got {qwen['api_type']!r}")
    qwen["base_url"] = (
        _env("QWEN_API_BASE", "QWEN_BASE_URL", "LLM_BASE_URL") or str(qwen.get("base_url") or "")
    ).rstrip("/")
    if not qwen["base_url"]:
        raise DigestConfigError("qwen.base_url is empty")
    qwen["model"] = _env("QWEN_MODEL", "LLM_MODEL") or str(qwen.get("model") or "")
    if not qwen["model"]:
        raise DigestConfigError("qwen.model is empty")
    qwen["api_key"] = _env("LLM_API_KEY", "QWEN_API_KEY") or str(qwen.get("api_key") or "")
    qwen["temperature"] = float(qwen.get("temperature", 0.2))
    qwen["timeout_sec"] = int(qwen.get("timeout_sec", 600))
    qwen["num_ctx"] = int(qwen.get("num_ctx", 32768))

    paths = dict(raw.get("paths") or {})
    db_path = _env("PODCAST_KB_DB", "PODCAST_DB") or str(paths.get("db_path") or "./kb_output/podcast_kb.sqlite")
    out_dir = _env("DIGEST_OUTPUT_DIR") or str(paths.get("output_dir") or "")
    if not out_dir:
        root = _env("PODCAST_OUTPUT_DIR") or "./kb_output"
        out_dir = str(Path(root) / "digests")
    paths = {
        "db_path": _resolve(db_path, base),
        "output_dir": _resolve(out_dir, base),
        "write_markdown": bool(paths.get("write_markdown", True)),
    }

    d = dict(raw.get("digest") or {})
    env_raw = _env("RAW_IN_CONTEXT")
    digest = {
        "target_chars": int(d.get("target_chars", 300)),
        "max_items": int(d.get("max_items", 6)),
        "lookback_days": int(d.get("lookback_days", 7)),
        "max_candidates": int(d.get("max_candidates", 40)),
        "min_relevance": float(d.get("min_relevance", 0.5)),
        "max_context_chars": int(d.get("max_context_chars", 2500)),
        "raw_in_context": (env_raw.lower() in ("1", "true", "yes")) if env_raw else bool(d.get("raw_in_context", False)),
    }

    tags_raw = raw.get("interest_tags")
    if not isinstance(tags_raw, list) or not tags_raw:
        raise DigestConfigError("interest_tags must be a non-empty list")
    tags: List[Dict[str, Any]] = []
    seen = set()
    for i, t in enumerate(tags_raw):
        if isinstance(t, str):
            t = {"id": re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_") or f"tag_{i}", "label": t}
        if not isinstance(t, dict) or not (t.get("id") or t.get("label")):
            raise DigestConfigError(f"interest_tags[{i}] must be a mapping with id/label or a string")
        tid = str(t.get("id") or t.get("label")).strip()
        if tid in seen:
            raise DigestConfigError(f"duplicate interest tag id {tid!r}")
        seen.add(tid)
        tags.append({
            "id": tid,
            "label": str(t.get("label") or tid),
            "label_zh": str(t.get("label_zh") or t.get("label") or tid),
            "description": str(t.get("description") or ""),
            "keywords": [str(k) for k in (t.get("keywords") or [])],
        })

    return {
        "config_path": str(cfg_path),
        "schedule": sched,
        "qwen": qwen,
        "paths": paths,
        "digest": digest,
        "interest_tags": tags,
    }


# ---------------------------------------------------------------------------
# Qwen client (Ollama native or OpenAI-compatible)
# ---------------------------------------------------------------------------

def call_qwen(qwen: Dict[str, Any], prompt: str, system: str = "", json_mode: bool = False) -> str:
    base = qwen["base_url"].rstrip("/")
    timeout = int(qwen.get("timeout_sec", 600))
    if qwen["api_type"] == "ollama":
        url = f"{base}/api/generate"
        payload: Dict[str, Any] = {
            "model": qwen["model"],
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": qwen.get("temperature", 0.2), "num_ctx": int(qwen.get("num_ctx", 32768))},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            text = (resp.json().get("response") or "").strip()
        except Exception as exc:
            raise DigestLLMError(f"Qwen (ollama) request failed: {type(exc).__name__}") from exc
    else:
        if base.endswith("/v1/chat/completions"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        payload = {"model": qwen["model"], "messages": messages, "temperature": qwen.get("temperature", 0.2)}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if qwen.get("api_key"):
            headers["Authorization"] = f"Bearer {qwen['api_key']}"
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 400 and json_mode:
                payload.pop("response_format", None)
                resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            choices = resp.json().get("choices") or []
            text = (((choices[0] or {}).get("message") or {}).get("content") or "").strip() if choices else ""
        except Exception as exc:
            raise DigestLLMError(f"Qwen (openai-compatible) request failed: {type(exc).__name__}") from exc
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise DigestLLMError("Qwen returned an empty response")
    return text


def extract_json(raw: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and surrounding prose."""
    s = (raw or "").strip()
    fence = chr(96) * 3
    if s.startswith(fence):
        s = s[len(fence):]
        if s[:4].lower() == "json":
            s = s[4:]
        if s.rstrip().endswith(fence):
            s = s.rstrip()[: -len(fence)]
        s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = s.find(opener), s.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(s[start:end + 1])
            except Exception:
                continue
    raise ValueError("no JSON object found in model output")


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

DIGEST_SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_digests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    brief_zh TEXT NOT NULL,
    item_count INTEGER NOT NULL DEFAULT 0,
    episode_ids_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT NOT NULL DEFAULT ''
);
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
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS digest_processed_episodes (
    episode_id INTEGER PRIMARY KEY,
    first_digest_id INTEGER,
    included INTEGER NOT NULL DEFAULT 1,
    processed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS digest_processed_items (
    item_key TEXT PRIMARY KEY,
    episode_id INTEGER,
    source_file TEXT NOT NULL DEFAULT '',
    processed_at TEXT NOT NULL,
    matched INTEGER NOT NULL DEFAULT 0,
    matched_tags TEXT NOT NULL DEFAULT '[]',
    digest_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_digest_processed_items_ep ON digest_processed_items(episode_id);
"""

# Additive columns: existing readers keep using brief_zh; new readers can use these.
DIGEST_EXTRA_COLUMNS = {
    "matched_tags": "TEXT NOT NULL DEFAULT '[]'",
    "source_files": "TEXT NOT NULL DEFAULT '[]'",
    "content_zh": "TEXT NOT NULL DEFAULT ''",
    "why_it_matters": "TEXT NOT NULL DEFAULT ''",
    "status": "TEXT NOT NULL DEFAULT 'ok'",
}


def _columns(conn: sqlite3.Connection, table: str) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create digest tables if missing and add digest columns without touching existing data."""
    conn.executescript(DIGEST_SCHEMA)
    cols = _columns(conn, "daily_digests")
    for name, decl in DIGEST_EXTRA_COLUMNS.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE daily_digests ADD COLUMN {name} {decl}")
    conn.commit()


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    ensure_schema(conn)
    return conn


def fetch_unprocessed(
    conn: sqlite3.Connection, cfg: Dict[str, Any], now: Optional[datetime] = None
) -> List[Dict[str, Any]]:
    """Recent episodes that neither this digest nor the earlier pipeline digest has evaluated."""
    if not _table_exists(conn, "episodes"):
        return []
    ep_cols = _columns(conn, "episodes")
    d = cfg["digest"]
    where = ["dpi.item_key IS NULL"]
    params: List[Any] = []
    legacy = _table_exists(conn, "digest_processed_episodes")
    join_legacy = "LEFT JOIN digest_processed_episodes dpe ON dpe.episode_id = e.id" if legacy else ""
    if legacy:
        where.append("dpe.episode_id IS NULL")
    if "summary" in ep_cols and "full_text" in ep_cols:
        where.append("(COALESCE(e.summary, '') <> '' OR COALESCE(e.full_text, '') <> '')")
    elif "summary" in ep_cols:
        where.append("COALESCE(e.summary, '') <> ''")
    if d["lookback_days"] > 0 and "processed_at" in ep_cols:
        cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=d["lookback_days"])).isoformat()
        where.append("(e.processed_at IS NULL OR e.processed_at = '' OR substr(e.processed_at, 1, 19) >= ?)")
        params.append(cutoff[:19])
    order = "e.processed_at DESC, e.id DESC" if "processed_at" in ep_cols else "e.id DESC"
    sql = f"""
        SELECT e.* FROM episodes e
        LEFT JOIN digest_processed_items dpi ON dpi.item_key = 'episode:' || e.id
        {join_legacy}
        WHERE {' AND '.join(where)}
        ORDER BY {order}
        LIMIT ?
    """
    params.append(int(d["max_candidates"]))
    out = []
    for r in conn.execute(sql, params).fetchall():
        keys = r.keys()

        def col(name: str) -> str:
            return (r[name] if name in keys else "") or ""

        filename = col("filename") or f"episode-{r['id']}"
        out.append({
            "episode_id": int(r["id"]),
            "filename": filename,
            "title": col("title") or filename,
            "summary": col("summary"),
            "full_text": col("full_text"),
            "processed_at": col("processed_at"),
        })
    return out


# ---------------------------------------------------------------------------
# Semantic filtering with Qwen
# ---------------------------------------------------------------------------

CLASSIFY_SYSTEM = """你是投资学习资料的语义分类助手。判断给定的播客摘要在语义上是否与兴趣标签相关（看含义，不要只看字面关键词）。
只输出合法 JSON，格式如下：
{"results": [{"id": <节目id>, "matches": [{"tag_id": "<标签id>", "relevance": <0到1的小数>}], "reason": "<一句简短中文理由>"}]}
matches 只列出确实相关的标签；都不相关时 matches 为空数组。tag_id 必须来自给定标签列表。"""


def _item_context(item: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    limit = cfg["digest"]["max_context_chars"]
    body = item.get("summary") or ""
    full = item.get("full_text") or ""
    if cfg["digest"]["raw_in_context"] and full:
        body = (body + "\n" + full).strip()
    if not body and full:
        # No summary yet: use a short leading excerpt rather than the whole transcript.
        body = full[:limit]
    return body[:limit]


def keyword_classify(item: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    text = (item["title"] + " " + _item_context(item, cfg)).lower()
    matches = []
    for tag in cfg["interest_tags"]:
        kws = [k.lower() for k in tag["keywords"] if k.strip()] + [tag["label"].lower()]
        hits = 0
        for kw in set(kws):
            if re.search(r"[a-z]", kw) and " " not in kw and len(kw) <= 5:
                hits += 1 if re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", text) else 0
            elif kw and kw in text:
                hits += 1
        if hits:
            matches.append({"tag_id": tag["id"], "relevance": round(min(1.0, 0.5 + 0.15 * hits), 3)})
    matches.sort(key=lambda m: m["relevance"], reverse=True)
    return {
        "matched_tags": [m["tag_id"] for m in matches],
        "relevance": matches[0]["relevance"] if matches else 0.0,
        "reason": "关键词回退匹配" if matches else "",
        "method": "keyword_fallback",
    }


def classify_items(
    items: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    llm: Optional[LLMFn] = None,
) -> List[Dict[str, Any]]:
    """Ask Qwen which interest tags each item matches; fall back to keywords on failure."""
    if not items:
        return []
    tags = cfg["interest_tags"]
    alias: Dict[str, str] = {}
    for t in tags:
        for a in (t["id"], t["label"], t["label_zh"]):
            alias[str(a).strip().lower()] = t["id"]
    tag_lines = "\n".join(f"- {t['id']}: {t['label']} / {t['label_zh']} — {t['description']}" for t in tags)
    blocks = [
        f"### id: {it['episode_id']}\n文件名: {it['filename']}\n标题: {it['title']}\n摘要:\n{_item_context(it, cfg)}"
        for it in items
    ]
    prompt = f"兴趣标签列表：\n{tag_lines}\n\n待判断的节目（共 {len(items)} 个）：\n\n" + "\n\n".join(blocks)

    parsed_by_id: Dict[int, Dict[str, Any]] = {}
    try:
        raw = llm(cfg["qwen"], prompt, CLASSIFY_SYSTEM) if llm else call_qwen(
            cfg["qwen"], prompt, CLASSIFY_SYSTEM, json_mode=True
        )
        data = extract_json(raw)
        results = data.get("results") if isinstance(data, dict) else data
        if not isinstance(results, list):
            raise ValueError("classification JSON has no results list")
        for r in results:
            if not isinstance(r, dict):
                continue
            try:
                rid = int(r.get("id"))
            except (TypeError, ValueError):
                continue
            parsed_by_id[rid] = r
        if not parsed_by_id:
            raise ValueError("classification JSON contained no usable results")
    except Exception as exc:
        log.warning("Qwen semantic classification failed (%s); using keyword fallback", exc)
        parsed_by_id = {}

    min_rel = cfg["digest"]["min_relevance"]
    out = []
    for it in items:
        r = parsed_by_id.get(it["episode_id"])
        if r is None:
            res = keyword_classify(it, cfg)
        else:
            scored: Dict[str, float] = {}
            for m in r.get("matches") or []:
                if isinstance(m, str):
                    tid, rel = m, 1.0
                elif isinstance(m, dict):
                    tid = m.get("tag_id") or m.get("tag") or ""
                    try:
                        rel = float(m.get("relevance", m.get("score", 1.0)))
                    except (TypeError, ValueError):
                        rel = 1.0
                else:
                    continue
                canon = alias.get(str(tid).strip().lower())
                if canon and rel >= min_rel:
                    scored[canon] = max(scored.get(canon, 0.0), round(rel, 3))
            ordered = sorted(scored, key=lambda k: scored[k], reverse=True)
            res = {
                "matched_tags": ordered,
                "relevance": scored[ordered[0]] if ordered else 0.0,
                "reason": str(r.get("reason") or ""),
                "method": "qwen",
            }
        out.append({**it, **res})
    return out


# ---------------------------------------------------------------------------
# Brief generation
# ---------------------------------------------------------------------------

BRIEF_SYSTEM = """你是私人投研学习助手。请根据给出的播客结构化摘要，用简体中文写一份每日学习简报。
只输出合法 JSON：
{"brief_zh": "<简报正文>", "why_it_matters": "<一句话说明这些内容为什么对长期投资决策重要>", "items": [{"filename": "<原样复制文件名>", "why_it_matters": "<一句话>"}]}
要求：
1. brief_zh 约 300 字，信息密度高，不编造输入中没有的数字或观点。
2. brief_zh 中必须出现每个来源文件名。
3. why_it_matters 是一句完整的中文。"""


def count_zh_chars(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def _fallback_brief(selected: Sequence[Dict[str, Any]], cfg: Dict[str, Any]) -> str:
    labels = {t["id"]: t["label_zh"] for t in cfg["interest_tags"]}
    parts = []
    for s in selected:
        snippet = re.sub(r"[#*`>\-]+", " ", s.get("summary") or "").replace("\n", " ")
        snippet = re.sub(r"\s+", " ", snippet).strip()[:90]
        tag_zh = "、".join(labels.get(t, t) for t in s["matched_tags"])
        parts.append(f"《{s['title']}》（来源：{s['filename']}）涉及{tag_zh}：{snippet}")
    return "今日学习要点：" + "；".join(parts)


def build_brief(
    selected: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    today: str,
    llm: Optional[LLMFn] = None,
) -> Dict[str, Any]:
    labels = {t["id"]: t["label_zh"] for t in cfg["interest_tags"]}
    blocks = [
        f"### 文件名: {s['filename']}\n标题: {s['title']}\n匹配标签: "
        f"{', '.join(labels.get(t, t) for t in s['matched_tags'])}\n摘要:\n{_item_context(s, cfg)}"
        for s in selected
    ]
    prompt = (
        f"日期: {today}\n目标长度: 约 {cfg['digest']['target_chars']} 字\n\n"
        + "\n\n---\n\n".join(blocks)
    )
    brief, why, item_why, method = "", "", {}, "qwen"
    try:
        raw = llm(cfg["qwen"], prompt, BRIEF_SYSTEM) if llm else call_qwen(
            cfg["qwen"], prompt, BRIEF_SYSTEM, json_mode=True
        )
        try:
            data = extract_json(raw)
        except ValueError:
            data = {"brief_zh": raw.strip()}
        if isinstance(data, dict):
            brief = str(data.get("brief_zh") or data.get("brief") or "").strip()
            why = str(data.get("why_it_matters") or "").strip()
            for it in data.get("items") or []:
                if isinstance(it, dict) and it.get("filename") and it.get("why_it_matters"):
                    item_why[str(it["filename"]).strip()] = str(it["why_it_matters"]).strip()
        if not brief:
            raise ValueError("empty brief")
    except Exception as exc:
        log.warning("Qwen brief generation failed (%s); using extractive fallback brief", exc)
        brief, method = _fallback_brief(selected, cfg), "fallback"

    target = cfg["digest"]["target_chars"]
    body = brief
    if count_zh_chars(body) > int(target * 1.6):
        cut = body[: int(target * 1.6)]
        m = max(cut.rfind("。"), cut.rfind("；"), cut.rfind("\n"))
        body = (cut[: m + 1] if m > target * 0.6 else cut).rstrip()

    if any(s["filename"] not in body for s in selected):
        body = body.rstrip() + "\n来源文件名：" + "、".join(s["filename"] for s in selected)

    if not why:
        why = next(iter(item_why.values()), "")
    if not why:
        tags_zh: List[str] = []
        for s in selected:
            for t in s["matched_tags"]:
                if labels.get(t, t) not in tags_zh:
                    tags_zh.append(labels.get(t, t))
        why = f"这些内容与你关注的{'、'.join(tags_zh)}直接相关，有助于检验和更新长期配置判断。"
    why = re.sub(r"^为什么重要[:：]\s*", "", why).strip()
    # Drop a why line the model may already have put in the body, to avoid duplicates.
    body = re.sub(r"\n*为什么重要[:：].*$", "", body, flags=re.S).rstrip()

    content = f"{body}\n\n为什么重要：{why}"
    per_item = {
        s["filename"]: item_why.get(s["filename"])
        or f"涉及关注主题：{'、'.join(labels.get(t, t) for t in s['matched_tags'])}。"
        for s in selected
    }
    return {
        "content_zh": content,
        "brief_body": body,
        "why_it_matters": why,
        "item_why": per_item,
        "method": method,
    }


# ---------------------------------------------------------------------------
# Digest cycle
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect_dry_run(db_path: str) -> sqlite3.Connection:
    """Dry-run connection. Read-only once digest tables exist, so nothing is written."""
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    if _table_exists(conn, "digest_processed_items"):
        return conn
    conn.close()
    # Digest tables not created yet: create the (empty) digest tables only.
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    ensure_schema(conn)
    return conn


def run_digest(
    cfg: Dict[str, Any],
    dry_run: bool = False,
    llm: Optional[LLMFn] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    tz = ZoneInfo(cfg["schedule"]["timezone"])
    today = (now or datetime.now(tz)).astimezone(tz).strftime("%Y-%m-%d")
    db_path = cfg["paths"]["db_path"]
    empty = {"digest_date": today, "digest_id": None, "item_count": 0, "items": [], "dry_run": dry_run}
    if not Path(db_path).exists():
        log.info("Database %s does not exist yet; nothing to digest.", db_path)
        return {"status": "no_new_items", **empty}

    conn = _connect_dry_run(db_path) if dry_run else connect(db_path)
    try:
        candidates = fetch_unprocessed(conn, cfg, now=now)
        log.info("Digest %s: %d unprocessed candidate episode(s)", today, len(candidates))
        if not candidates:
            return {"status": "no_new_items", **empty}

        classified = classify_items(candidates, cfg, llm=llm)
        matched = sorted((c for c in classified if c["matched_tags"]), key=lambda c: c["relevance"], reverse=True)
        selected = matched[: cfg["digest"]["max_items"]]
        selected_ids = {s["episode_id"] for s in selected}
        # Matched items beyond max_items stay unprocessed so they can appear in a later digest.
        deferred_ids = {m["episode_id"] for m in matched[cfg["digest"]["max_items"]: ]}

        for c in classified:
            log.info("  %s -> %s (%s, %.2f)", c["filename"], c["matched_tags"] or "no match", c["method"], c["relevance"])

        brief = build_brief(selected, cfg, today, llm=llm) if selected else None
        all_tags: List[str] = []
        for s in selected:
            for t in s["matched_tags"]:
                if t not in all_tags:
                    all_tags.append(t)

        result: Dict[str, Any] = {
            "status": "ok" if selected else "no_matched_items",
            "digest_date": today,
            "digest_id": None,
            "item_count": len(selected),
            "evaluated_count": len(classified),
            "matched_tags": all_tags,
            "source_files": [s["filename"] for s in selected],
            "content_zh": brief["content_zh"] if brief else "",
            "why_it_matters": brief["why_it_matters"] if brief else "",
            "items": [
                {
                    "episode_id": s["episode_id"],
                    "filename": s["filename"],
                    "title": s["title"],
                    "matched_tags": s["matched_tags"],
                    "relevance": s["relevance"],
                    "why_it_matters": brief["item_why"].get(s["filename"], "") if brief else "",
                }
                for s in selected
            ],
            "dry_run": dry_run,
        }
        if dry_run:
            log.info("Dry run: nothing written, no items marked processed.")
            return result

        ts = _now_iso()
        digest_id = None
        if selected and brief:
            cols = _columns(conn, "daily_digests")
            row = {
                "digest_date": today,
                "created_at": ts,
                "brief_zh": brief["content_zh"],
                "item_count": len(selected),
                "episode_ids_json": json.dumps([s["episode_id"] for s in selected]),
                "model_used": cfg["qwen"]["model"],
                "matched_tags": json.dumps(all_tags, ensure_ascii=False),
                "source_files": json.dumps(result["source_files"], ensure_ascii=False),
                "content_zh": brief["content_zh"],
                "why_it_matters": brief["why_it_matters"],
                "status": "ok",
            }
            use = [k for k in row if k in cols]
            cur = conn.execute(
                f"INSERT INTO daily_digests ({', '.join(use)}) VALUES ({', '.join('?' for _ in use)})",
                [row[k] for k in use],
            )
            digest_id = int(cur.lastrowid)
            for s in selected:
                conn.execute(
                    """INSERT INTO digest_items (digest_id, episode_id, filename, title, matched_tags_json,
                           relevance_score, why_it_matters, snippet, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        digest_id, s["episode_id"], s["filename"], s["title"],
                        json.dumps(s["matched_tags"], ensure_ascii=False), float(s["relevance"]),
                        brief["item_why"].get(s["filename"], ""),
                        re.sub(r"\s+", " ", s.get("summary") or "").strip()[:240], ts,
                    ),
                )

        legacy = _table_exists(conn, "digest_processed_episodes")
        for c in classified:
            if c["episode_id"] in deferred_ids:
                continue
            inc = c["episode_id"] in selected_ids
            conn.execute(
                """INSERT OR IGNORE INTO digest_processed_items
                   (item_key, episode_id, source_file, processed_at, matched, matched_tags, digest_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"episode:{c['episode_id']}", c["episode_id"], c["filename"], ts, 1 if inc else 0,
                    json.dumps(c["matched_tags"], ensure_ascii=False), digest_id if inc else None,
                ),
            )
            if legacy:
                conn.execute(
                    """INSERT OR IGNORE INTO digest_processed_episodes
                       (episode_id, first_digest_id, included, processed_at) VALUES (?, ?, ?, ?)""",
                    (c["episode_id"], digest_id if inc else None, 1 if inc else 0, ts),
                )
        conn.commit()
        result["digest_id"] = digest_id

        if selected and brief and cfg["paths"]["write_markdown"]:
            out_dir = Path(cfg["paths"]["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            lines = [f"# 每日学习简报 — {today}", "", brief["content_zh"], "", "## 来源与重点", ""]
            for it in result["items"]:
                lines.append(
                    f"- {it['title']} ({it['filename']}) [{', '.join(it['matched_tags'])}] — {it['why_it_matters']}"
                )
            md = out_dir / f"digest_{today}.md"
            if md.exists():
                md = out_dir / f"digest_{today}_{digest_id}.md"
            md.write_text("\n".join(lines) + "\n", encoding="utf-8")
            result["markdown_path"] = str(md)
        log.info("Daily digest %s: status=%s items=%d", today, result["status"], result["item_count"])
        return result
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Scheduler (daemon): schedule comes from digest_config.yaml, reloaded on change
# ---------------------------------------------------------------------------

def run_daemon(config_path: Optional[str], poll_seconds: float = 30, max_loops: Optional[int] = None) -> None:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger

    cfg = load_digest_config(config_path)
    path = Path(cfg["config_path"])

    def job() -> None:
        try:
            res = run_digest(load_digest_config(str(path)))
            log.info(
                "Daily digest finished: status=%s items=%s digest_id=%s",
                res.get("status"), res.get("item_count"), res.get("digest_id"),
            )
        except Exception:
            log.exception("Daily digest run failed")

    def trigger_for(c: Dict[str, Any]):
        tz = ZoneInfo(c["schedule"]["timezone"])
        return CronTrigger.from_crontab(c["schedule"]["cron"], timezone=tz)

    sched = BackgroundScheduler(timezone=ZoneInfo(cfg["schedule"]["timezone"]))
    sched.add_job(job, trigger_for(cfg), id="daily_digest", misfire_grace_time=3600, coalesce=True)
    sched.start()
    active = (cfg["schedule"]["cron"], cfg["schedule"]["timezone"])
    log.info("Digest scheduler started: cron=%r timezone=%s config=%s", active[0], active[1], path)
    job_obj = sched.get_job("daily_digest")
    if job_obj is not None:
        log.info("Next run: %s", job_obj.next_run_time)
    mtime = path.stat().st_mtime
    loops = 0
    try:
        while max_loops is None or loops < max_loops:
            loops += 1
            time.sleep(poll_seconds)
            try:
                new_mtime = path.stat().st_mtime
            except OSError:
                continue
            if new_mtime == mtime:
                continue
            mtime = new_mtime
            try:
                new_cfg = load_digest_config(str(path))
            except DigestConfigError as exc:
                log.error("Config reload failed, keeping previous schedule: %s", exc)
                continue
            new_sched = (new_cfg["schedule"]["cron"], new_cfg["schedule"]["timezone"])
            if new_sched != active:
                sched.reschedule_job("daily_digest", trigger=trigger_for(new_cfg))
                active = new_sched
                log.info("Schedule reloaded: cron=%r timezone=%s", active[0], active[1])
            else:
                log.info("Config reloaded (schedule unchanged)")
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        sched.shutdown(wait=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="podcast-kb daily learning digest")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="run one digest cycle now")
    mode.add_argument("--dry-run", action="store_true", help="classify and print without writing or marking processed")
    mode.add_argument("--daemon", action="store_true", help="run on the cron schedule from the config file")
    mode.add_argument("--check-config", action="store_true", help="validate the config and print the schedule")
    parser.add_argument("--config", help="path to digest config (default: DIGEST_CONFIG_PATH or digest_config.yaml)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)

    if args.daemon:
        run_daemon(args.config)
        return 0
    try:
        cfg = load_digest_config(args.config)
    except DigestConfigError as exc:
        log.error("Config error: %s", exc)
        return 2
    if args.check_config:
        print(json.dumps({
            "cron": cfg["schedule"]["cron"],
            "timezone": cfg["schedule"]["timezone"],
            "qwen_api_type": cfg["qwen"]["api_type"],
            "model": cfg["qwen"]["model"],
            "interest_tags": [t["id"] for t in cfg["interest_tags"]],
        }, ensure_ascii=False, indent=2))
        return 0
    try:
        res = run_digest(cfg, dry_run=args.dry_run)
    except Exception:
        log.exception("Digest run failed")
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res.get("content_zh"):
        print("\n" + res["content_zh"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
