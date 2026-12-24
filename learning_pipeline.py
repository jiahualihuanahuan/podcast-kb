#!/usr/bin/env python3
"""
Daily Learning Pipeline for Podcast Knowledge Base.

Implements:
  1. Structured summary inline tag extraction ([KEY_DATA], [STRATEGY], [QUOTE])
  2. Topic-boundary Markdown section chunking (500-800 chars, heading + body embedded)
  3. Feedback-weighted semantic filtering against configured interest tags
  4. Daily ~300-word Chinese learning digest (respecting RAW_IN_CONTEXT=false)
  5. Weekly cross-episode topic rollup (consensus & disagreements)
  6. UMAP + HDBSCAN topic clustering (with deterministic SVD + K-Means fallback)
  7. Feedback loop (useful / not_useful) persisted in SQLite
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from db import get_connection
from llm_client import LLMError, generate_text


EmbedFn = Callable[[List[str]], np.ndarray]
LLMGenerateFn = Callable[[Dict[str, Any], str, str, Optional[float]], str]

TAG_PATTERN = re.compile(r"\[(KEY_DATA|STRATEGY|QUOTE)\]\s*(.+)")
SECTION_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s+")


# ---------------------------------------------------------------------------
# Helpers: time, tag extraction & topic-boundary chunking
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_today_str(tz_name: str = "America/Toronto") -> str:
    return datetime.now(ZoneInfo(tz_name)).strftime("%Y-%m-%d")


def local_week_label(tz_name: str = "America/Toronto") -> str:
    iso = datetime.now(ZoneInfo(tz_name)).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def extract_summary_tags(summary_md: str) -> Dict[str, List[str]]:
    """Extract [KEY_DATA], [STRATEGY], and [QUOTE] tagged items from structured Markdown."""
    extracted: Dict[str, List[str]] = {"KEY_DATA": [], "STRATEGY": [], "QUOTE": []}
    if not summary_md:
        return extracted
    for raw_line in summary_md.splitlines():
        line = raw_line.strip().lstrip("-*• ").strip()
        m = TAG_PATTERN.search(line)
        if m:
            tag_type = m.group(1)
            content = m.group(2).strip()
            if content and content not in extracted[tag_type]:
                extracted[tag_type].append(content)
    return extracted


def _split_body_to_max(body: str, max_body_chars: int) -> List[str]:
    """Split a long section body cleanly on paragraph/sentence boundaries."""
    body = body.strip()
    if len(body) <= max_body_chars:
        return [body] if body else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces: List[str] = []
    current = ""

    def flush():
        nonlocal current
        if current.strip():
            pieces.append(current.strip())
        current = ""

    for para in paragraphs:
        if len(para) <= max_body_chars:
            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= max_body_chars:
                current = candidate
            else:
                flush()
                current = para
            continue

        # Paragraph itself exceeds max_body_chars: split by sentence or line
        flush()
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
        if len(sentences) == 1:
            # Fallback to line or hard slice if no sentence punctuation
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            sentences = lines if len(lines) > 1 else [para[i:i + max_body_chars] for i in range(0, len(para), max_body_chars)]
        for sent in sentences:
            if len(sent) > max_body_chars:
                flush()
                for i in range(0, len(sent), max_body_chars):
                    pieces.append(sent[i:i + max_body_chars].strip())
                continue
            candidate = f"{current} {sent}" if current else sent
            if len(candidate) <= max_body_chars:
                current = candidate
            else:
                flush()
                current = sent
        flush()
    flush()
    return pieces


def chunk_by_topic_sections(
    summary_md: str,
    min_chars: int = 500,
    max_chars: int = 800,
) -> List[Dict[str, str]]:
    """
    Chunk a structured Markdown summary along its topic section headings (## ...),
    targeting min_chars..max_chars per chunk.

    Rules:
      - Each ## heading starts a new topic boundary.
      - If a section exceeds max_chars, it is split cleanly on paragraph/sentence
        boundaries while preserving the section heading prefix on every sub-chunk.
      - Adjacent very short sections (< min_chars // 2) are merged ONLY when the
        combined length stays <= max_chars, preserving both headings.
      - Both section_title and body text are included in 'text' so the embedding
        model always embeds heading + body together.
    """
    if not summary_md or not summary_md.strip():
        return []

    raw_sections: List[Dict[str, str]] = []
    current_title = "概览"
    current_lines: List[str] = []

    for line in summary_md.splitlines():
        m = SECTION_HEADING_RE.match(line.strip())
        if m:
            body = "\n".join(current_lines).strip()
            if body:
                raw_sections.append({"section_title": current_title, "body": body})
            current_title = m.group(1).strip()
            current_lines = []
        else:
            # Skip top-level # Title line when capturing intro
            if line.strip().startswith("# ") and current_title == "概览" and not current_lines:
                current_title = line.strip().lstrip("# ").strip() or "概览"
                continue
            current_lines.append(line)

    tail_body = "\n".join(current_lines).strip()
    if tail_body:
        raw_sections.append({"section_title": current_title, "body": tail_body})

    if not raw_sections:
        text = summary_md.strip()
        return [{"section_title": "概览", "text": f"## 概览\n{text}"}]

    # Split oversized sections while keeping heading on each sub-chunk
    chunks: List[Dict[str, str]] = []
    for sec in raw_sections:
        title = sec["section_title"]
        prefix = f"## {title}\n"
        budget = max(120, max_chars - len(prefix))
        parts = _split_body_to_max(sec["body"], budget)
        for idx, part in enumerate(parts):
            sub_title = title if len(parts) == 1 else f"{title} ({idx + 1}/{len(parts)})"
            full_text = f"## {sub_title}\n{part}"
            chunks.append({"section_title": sub_title, "text": full_text})

    # Gracefully merge very short adjacent chunks if combined length <= max_chars
    merged: List[Dict[str, str]] = []
    short_threshold = max(100, min_chars // 2)
    for ch in chunks:
        if (
            merged
            and len(merged[-1]["text"]) < short_threshold
            and len(merged[-1]["text"]) + 2 + len(ch["text"]) <= max_chars
        ):
            prev = merged[-1]
            merged[-1] = {
                "section_title": f"{prev['section_title']} / {ch['section_title']}",
                "text": f"{prev['text']}\n\n{ch['text']}",
            }
        else:
            merged.append(ch)
    return merged


def save_episode_tags(conn: sqlite3.Connection, episode_id: int, summary_md: str) -> Dict[str, List[str]]:
    """Extract and persist [KEY_DATA], [STRATEGY], [QUOTE] tags for an episode."""
    tags = extract_summary_tags(summary_md)
    now = utc_now_iso()
    conn.execute("DELETE FROM episode_tags WHERE episode_id = ?", (episode_id,))
    for tag_type, items in tags.items():
        for item in items:
            conn.execute(
                "INSERT INTO episode_tags (episode_id, tag_type, content, created_at) VALUES (?, ?, ?, ?)",
                (episode_id, tag_type, item, now),
            )
    conn.execute(
        "UPDATE episodes SET summary_tags_json = ? WHERE id = ?",
        (json.dumps(tags, ensure_ascii=False), episode_id),
    )
    conn.commit()
    return tags


def get_episode_tags(conn: sqlite3.Connection, episode_id: int) -> Dict[str, List[str]]:
    rows = conn.execute(
        "SELECT tag_type, content FROM episode_tags WHERE episode_id = ? ORDER BY id ASC",
        (episode_id,),
    ).fetchall()
    tags: Dict[str, List[str]] = {"KEY_DATA": [], "STRATEGY": [], "QUOTE": []}
    for r in rows:
        tags[r["tag_type"]].append(r["content"])
    return tags


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    fence = "```"
    if text.startswith(fence):
        text = re.sub(r"^" + re.escape(fence) + r"(?:json)?\s*", "", text)
        text = re.sub(r"\s*" + re.escape(fence) + r"$", "", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Feedback Loop & Topic Weights
# ---------------------------------------------------------------------------
def recompute_topic_weights(conn: sqlite3.Connection, cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Recompute per-topic weights from feedback table and persist in topic_weights."""
    fb_cfg = cfg["feedback"]
    base_w = float(fb_cfg["base_weight"])
    up_step = float(fb_cfg["useful_step"])
    down_step = float(fb_cfg["not_useful_step"])
    min_w = float(fb_cfg["min_weight"])
    max_w = float(fb_cfg["max_weight"])

    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"useful": 0, "not_useful": 0})
    for row in conn.execute("SELECT topic_id, vote, COUNT(*) AS cnt FROM feedback GROUP BY topic_id, vote").fetchall():
        counts[row["topic_id"]][row["vote"]] = int(row["cnt"])

    now = utc_now_iso()
    result: Dict[str, Dict[str, Any]] = {}
    configured_ids = [t["id"] for t in cfg["interest_tags"]]
    all_ids = list(dict.fromkeys(configured_ids + list(counts.keys())))

    for tid in all_ids:
        u = counts[tid]["useful"]
        nu = counts[tid]["not_useful"]
        raw_w = base_w + (u * up_step) - (nu * down_step)
        weight = round(max(min_w, min(max_w, raw_w)), 4)
        conn.execute(
            """
            INSERT INTO topic_weights (topic_id, useful_count, not_useful_count, weight, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(topic_id) DO UPDATE SET
                useful_count = excluded.useful_count,
                not_useful_count = excluded.not_useful_count,
                weight = excluded.weight,
                updated_at = excluded.updated_at
            """,
            (tid, u, nu, weight, now),
        )
        result[tid] = {
            "topic_id": tid,
            "useful_count": u,
            "not_useful_count": nu,
            "weight": weight,
            "updated_at": now,
        }
    conn.commit()
    return result


def get_topic_weights(conn: sqlite3.Connection, cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return current feedback weights for all configured interest tags."""
    rows = {r["topic_id"]: dict(r) for r in conn.execute("SELECT * FROM topic_weights").fetchall()}
    base_w = float(cfg["feedback"]["base_weight"])
    tag_meta = {t["id"]: t for t in cfg["interest_tags"]}

    out: Dict[str, Dict[str, Any]] = {}
    for tid, meta in tag_meta.items():
        r = rows.get(tid)
        out[tid] = {
            "topic_id": tid,
            "label": meta["label"],
            "label_zh": meta["label_zh"],
            "useful_count": int(r["useful_count"]) if r else 0,
            "not_useful_count": int(r["not_useful_count"]) if r else 0,
            "weight": float(r["weight"]) if r else base_w,
            "updated_at": r["updated_at"] if r else "",
        }
    return out


def record_feedback(
    conn: sqlite3.Connection,
    cfg: Dict[str, Any],
    digest_item_id: int,
    vote: str,
    note: str = "",
    topic_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Record a useful / not_useful vote for a digest item and update topic weights."""
    vote = vote.strip().lower()
    if vote not in ("useful", "not_useful"):
        raise ValueError(f"Invalid vote {vote!r}; expected 'useful' or 'not_useful'.")

    item = conn.execute("SELECT * FROM digest_items WHERE id = ?", (digest_item_id,)).fetchone()
    if not item:
        raise ValueError(f"Digest item id={digest_item_id} not found.")

    if topic_id:
        topics = [topic_id.strip()]
    else:
        matched = json.loads(item["matched_tags_json"] or "[]")
        topics = [t for t in matched if t] or ["general"]

    now = utc_now_iso()
    inserted_ids: List[int] = []
    for tid in topics:
        cur = conn.execute(
            "INSERT INTO feedback (digest_item_id, topic_id, vote, note, created_at) VALUES (?, ?, ?, ?, ?)",
            (digest_item_id, tid, vote, note.strip(), now),
        )
        inserted_ids.append(int(cur.lastrowid))
    conn.commit()

    weights = recompute_topic_weights(conn, cfg)
    return {
        "feedback_ids": inserted_ids,
        "digest_item_id": digest_item_id,
        "vote": vote,
        "topics": topics,
        "updated_weights": {t: weights[t] for t in topics if t in weights},
    }


# ---------------------------------------------------------------------------
# Semantic Filtering & Scoring
# ---------------------------------------------------------------------------
def _try_default_embedder(cfg: Dict[str, Any]) -> Optional[EmbedFn]:
    """Return a SentenceTransformer embed function if installed, else None."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    model = SentenceTransformer(cfg["embeddings"]["model"], device="cpu")
    return lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def _keyword_tag_score(text_lower: str, tag: Dict[str, Any]) -> float:
    """Deterministic keyword + description overlap fallback score in [0, 1]."""
    if not text_lower:
        return 0.0
    keywords = tag.get("keywords") or []
    hits = 0.0
    for kw in keywords:
        kw_l = kw.lower().strip()
        if not kw_l:
            continue
        if kw_l in text_lower:
            hits += 1.5 if (" " in kw_l or any(ord(ch) > 127 for ch in kw_l)) else 1.0
    desc_tokens = [w for w in re.findall(r"[a-z0-9]{3,}", (tag.get("description") or "").lower())]
    if desc_tokens:
        overlap = sum(1 for tok in set(desc_tokens) if tok in text_lower)
        hits += 0.25 * min(overlap, 4)
    if hits <= 0:
        return 0.0
    return round(1.0 - math.exp(-hits / 2.0), 4)


def score_episodes_for_tags(
    conn: sqlite3.Connection,
    cfg: Dict[str, Any],
    episodes: Sequence[sqlite3.Row],
    embed_fn: Optional[EmbedFn] = None,
) -> List[Dict[str, Any]]:
    """Score episodes against configured interest tags, weighted by feedback."""
    tags = cfg["interest_tags"]
    weights = get_topic_weights(conn, cfg)
    raw_in_context = bool(cfg["digest"].get("raw_in_context", False))

    tag_queries = [
        f"{t['label']} {t['label_zh']} {t['description']} {' '.join(t['keywords'])}"
        for t in tags
    ]
    tag_embs: Optional[np.ndarray] = None
    if embed_fn is not None:
        try:
            tag_embs = np.asarray(embed_fn(tag_queries), dtype=np.float32)
            norms = np.linalg.norm(tag_embs, axis=1, keepdims=True)
            tag_embs = tag_embs / np.maximum(norms, 1e-8)
        except Exception:
            tag_embs = None

    scored: List[Dict[str, Any]] = []
    for ep in episodes:
        ep_id = int(ep["id"])
        ep_tags = get_episode_tags(conn, ep_id)
        if not any(ep_tags.values()) and ep["summary"]:
            ep_tags = extract_summary_tags(ep["summary"])

        # Respect RAW_IN_CONTEXT: by default score textual fallback on title + summary + extracted tags
        text_parts = [ep["title"] or "", ep["summary"] or ""]
        for vals in ep_tags.values():
            text_parts.extend(vals)
        if raw_in_context and ep["full_text"]:
            text_parts.append(ep["full_text"][:4000])
        text_lower = " ".join(text_parts).lower()

        ep_chunk_embs: Optional[np.ndarray] = None
        if tag_embs is not None:
            c_rows = conn.execute(
                "SELECT embedding FROM chunks WHERE episode_id = ? AND embedding IS NOT NULL",
                (ep_id,),
            ).fetchall()
            if c_rows:
                arrs = [np.frombuffer(r["embedding"], dtype=np.float32) for r in c_rows]
                if arrs and arrs[0].shape[0] == tag_embs.shape[1]:
                    mat = np.stack(arrs)
                    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
                    ep_chunk_embs = mat

        per_tag_scores: Dict[str, float] = {}
        matched_tags: List[str] = []
        for idx, tag in enumerate(tags):
            tid = tag["id"]
            kw_score = _keyword_tag_score(text_lower, tag)
            if ep_chunk_embs is not None and tag_embs is not None:
                sims = ep_chunk_embs @ tag_embs[idx]
                sem_score = float(max(0.0, float(np.max(sims))))
                raw_score = 0.7 * sem_score + 0.3 * kw_score
            else:
                raw_score = kw_score

            w = float(weights.get(tid, {}).get("weight", 1.0))
            weighted_score = round(raw_score * w, 4)
            per_tag_scores[tid] = weighted_score
            if raw_score >= float(cfg["digest"]["min_relevance_score"]):
                matched_tags.append(tid)

        matched_tags.sort(key=lambda tid: per_tag_scores[tid], reverse=True)
        top_score = max(per_tag_scores.values()) if per_tag_scores else 0.0

        scored.append({
            "episode_id": ep_id,
            "filename": ep["filename"],
            "title": ep["title"] or ep["filename"],
            "summary": ep["summary"] or "",
            "full_text": ep["full_text"] or "",
            "processed_at": ep["processed_at"] or "",
            "extracted_tags": ep_tags,
            "per_tag_scores": per_tag_scores,
            "matched_tags": matched_tags,
            "relevance_score": round(top_score, 4),
        })

    scored.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# Daily Digest Job (~300-word Chinese learning brief)
# ---------------------------------------------------------------------------
DAILY_DIGEST_SYSTEM = """你是 Jenny 的私人投研学习助手。请根据提供的播客结构化摘要（以及提取的 [KEY_DATA]、[STRATEGY]、[QUOTE] 标记），用简体中文撰写一份精炼的每日学习简报。

严格要求：
1. 输出必须是合法的 JSON 对象，不要包含额外解释文字：
{
  "brief_zh": "约300字的简体中文学习简报，提炼今日核心观点、关键数据、具体策略/产品名，并在括号内自然引用来源文件名",
  "items": [
    {
      "filename": "原样复制输入中的 filename",
      "why_it_matters": "一句话中文说明为什么这条内容对长期投资/税务/组合配置重要（不超过40字）"
    }
  ]
}
2. brief_zh 控制在 260-360 字左右，信息密度高、不废话、不编造输入里没有的数字或观点。
3. 每个入选播客必须在 items 里有一条对应的 why_it_matters。
"""


def _build_episode_context_block(item: Dict[str, Any], raw_in_context: bool) -> str:
    """Build LLM context for one episode. Never includes raw transcript when raw_in_context=False."""
    lines = [
        f"### 文件名: {item['filename']}",
        f"标题: {item['title']}",
        f"匹配标签: {', '.join(item['matched_tags']) or 'none'} (相关度: {item['relevance_score']:.2f})",
        "结构化摘要:",
        (item["summary"] or "(无摘要)")[:2500],
    ]
    et = item.get("extracted_tags") or {}
    for tag_type in ("KEY_DATA", "STRATEGY", "QUOTE"):
        vals = et.get(tag_type) or []
        if vals:
            lines.append(f"[{tag_type}]: " + " | ".join(vals[:6]))
    if raw_in_context and item.get("full_text"):
        lines.append("原始转写节选 (RAW_IN_CONTEXT=true):")
        lines.append(item["full_text"][:2000])
    return "\n".join(lines)


def run_daily_digest(
    cfg: Dict[str, Any],
    conn: Optional[sqlite3.Connection] = None,
    embed_fn: Optional[EmbedFn] = None,
    llm_fn: LLMGenerateFn = generate_text,
    digest_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the daily ~300-word Chinese learning digest job."""
    own_conn = conn is None
    if conn is None:
        conn = get_connection(cfg["paths"]["db_path"])

    try:
        tz_name = cfg["schedule"]["timezone"]
        today = digest_date or local_today_str(tz_name)
        lookback_days = int(cfg["digest"]["lookback_days"])
        max_items = int(cfg["digest"]["max_items"])
        min_score = float(cfg["digest"]["min_relevance_score"])
        target_words = int(cfg["digest"]["target_words"])
        raw_in_context = bool(cfg["digest"].get("raw_in_context", False))

        if lookback_days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
            candidates = conn.execute(
                """
                SELECT e.* FROM episodes e
                LEFT JOIN digest_processed_episodes dpe ON e.id = dpe.episode_id
                WHERE dpe.episode_id IS NULL
                  AND (e.processed_at IS NULL OR e.processed_at >= ?)
                ORDER BY e.processed_at DESC, e.id DESC
                """,
                (cutoff,),
            ).fetchall()
        else:
            candidates = conn.execute(
                """
                SELECT e.* FROM episodes e
                LEFT JOIN digest_processed_episodes dpe ON e.id = dpe.episode_id
                WHERE dpe.episode_id IS NULL
                ORDER BY e.processed_at DESC, e.id DESC
                """
            ).fetchall()

        if not candidates:
            return {
                "status": "no_new_episodes",
                "digest_date": today,
                "digest_id": None,
                "item_count": 0,
                "brief_zh": "",
                "items": [],
            }

        if embed_fn is None:
            embed_fn = _try_default_embedder(cfg)

        scored = score_episodes_for_tags(conn, cfg, candidates, embed_fn=embed_fn)
        selected = [s for s in scored if s["matched_tags"] and s["relevance_score"] >= min_score][:max_items]
        now = utc_now_iso()

        if not selected:
            for s in scored:
                conn.execute(
                    "INSERT OR IGNORE INTO digest_processed_episodes (episode_id, first_digest_id, included, processed_at) VALUES (?, NULL, 0, ?)",
                    (s["episode_id"], now),
                )
            conn.commit()
            return {
                "status": "no_matching_episodes",
                "digest_date": today,
                "digest_id": None,
                "item_count": 0,
                "evaluated_count": len(scored),
                "brief_zh": "",
                "items": [],
            }

        tag_labels = ", ".join(f"{t['label']} ({t['label_zh']})" for t in cfg["interest_tags"])
        blocks = [_build_episode_context_block(s, raw_in_context=raw_in_context) for s in selected]
        prompt = (
            f"日期: {today}\n"
            f"目标字数: 约 {target_words} 字简体中文\n"
            f"关注标签: {tag_labels}\n\n"
            f"以下是今日筛选出的 {len(selected)} 期播客内容：\n\n"
            + "\n\n---\n\n".join(blocks)
        )

        raw_response = llm_fn(cfg["llm"], prompt, DAILY_DIGEST_SYSTEM, 0.3)
        why_map: Dict[str, str] = {}
        brief_zh = ""
        try:
            parsed = json.loads(_strip_json_fences(raw_response))
            brief_zh = str(parsed.get("brief_zh") or "").strip()
            for it in parsed.get("items") or []:
                fn = str(it.get("filename") or "").strip()
                why = str(it.get("why_it_matters") or "").strip()
                if fn and why:
                    why_map[fn] = why
        except Exception:
            brief_zh = raw_response.strip()

        if not brief_zh:
            raise LLMError("Daily digest LLM output was empty.")

        cur = conn.execute(
            """
            INSERT INTO daily_digests (digest_date, created_at, brief_zh, item_count, episode_ids_json, model_used)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                today,
                now,
                brief_zh,
                len(selected),
                json.dumps([s["episode_id"] for s in selected]),
                cfg["llm"]["model"],
            ),
        )
        digest_id = int(cur.lastrowid)

        saved_items: List[Dict[str, Any]] = []
        selected_ids = set()
        for s in selected:
            selected_ids.add(s["episode_id"])
            why = why_map.get(s["filename"]) or f"涉及关注主题：{', '.join(s['matched_tags'])}"
            snippet = (s["summary"] or "").replace("\n", " ").strip()[:240]
            ic = conn.execute(
                """
                INSERT INTO digest_items
                    (digest_id, episode_id, filename, title, matched_tags_json, relevance_score, why_it_matters, snippet, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    digest_id,
                    s["episode_id"],
                    s["filename"],
                    s["title"],
                    json.dumps(s["matched_tags"]),
                    s["relevance_score"],
                    why,
                    snippet,
                    now,
                ),
            )
            saved_items.append({
                "id": int(ic.lastrowid),
                "digest_id": digest_id,
                "episode_id": s["episode_id"],
                "filename": s["filename"],
                "title": s["title"],
                "matched_tags": s["matched_tags"],
                "relevance_score": s["relevance_score"],
                "why_it_matters": why,
                "snippet": snippet,
            })

        for s in scored:
            inc = 1 if s["episode_id"] in selected_ids else 0
            conn.execute(
                """
                INSERT OR IGNORE INTO digest_processed_episodes
                    (episode_id, first_digest_id, included, processed_at)
                VALUES (?, ?, ?, ?)
                """,
                (s["episode_id"], digest_id if inc else None, inc, now),
            )
        conn.commit()

        digest_dir = Path(cfg["paths"]["output_dir"]) / "digests"
        digest_dir.mkdir(parents=True, exist_ok=True)
        md_lines = [
            f"# 每日学习简报 — {today}",
            "",
            brief_zh,
            "",
            "## 来源与重点",
            "",
        ]
        for it in saved_items:
            tags_str = ", ".join(it["matched_tags"])
            md_lines.append(
                "- **" + it["title"] + "** (" + it["filename"] + ") [" + tags_str + "] — " + it["why_it_matters"]
            )
        (digest_dir / f"digest_{today}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return {
            "status": "ok",
            "digest_id": digest_id,
            "digest_date": today,
            "brief_zh": brief_zh,
            "item_count": len(saved_items),
            "items": saved_items,
            "raw_in_context": raw_in_context,
        }
    finally:
        if own_conn:
            conn.close()


# ---------------------------------------------------------------------------
# Weekly Cross-Episode Topic Rollup
# ---------------------------------------------------------------------------
ROLLUP_SYSTEM = """你是投研知识库整理助手。请将同一主题下的多期播客结构化摘要合并为一份跨期主题汇总。

严格输出合法 JSON：
{
  "consensus_summary": "150-250字简体中文，提炼多期节目之间的核心共识、反复出现的数据与策略，并注明来源文件名",
  "disagreements": "80-150字简体中文，指出不同节目间的分歧、前提条件差异或风险提醒；若无明显分歧则写明共同前提"
}
"""


def run_weekly_rollup(
    cfg: Dict[str, Any],
    conn: Optional[sqlite3.Connection] = None,
    embed_fn: Optional[EmbedFn] = None,
    llm_fn: LLMGenerateFn = generate_text,
    week_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate cross-episode consensus per interest tag and persist in topic_rollups."""
    own_conn = conn is None
    if conn is None:
        conn = get_connection(cfg["paths"]["db_path"])

    try:
        tz_name = cfg["schedule"]["timezone"]
        wk = week_label or local_week_label(tz_name)
        lookback_days = int(cfg["rollup"]["lookback_days"])
        min_eps = int(cfg["rollup"]["min_episodes_per_topic"])
        raw_in_context = bool(cfg["digest"].get("raw_in_context", False))

        if lookback_days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
            episodes = conn.execute(
                "SELECT * FROM episodes WHERE processed_at IS NULL OR processed_at >= ? ORDER BY processed_at DESC",
                (cutoff,),
            ).fetchall()
        else:
            episodes = conn.execute("SELECT * FROM episodes ORDER BY processed_at DESC").fetchall()

        if not episodes:
            return {"status": "no_episodes", "week_label": wk, "rollups": []}

        if embed_fn is None:
            embed_fn = _try_default_embedder(cfg)

        scored = score_episodes_for_tags(conn, cfg, episodes, embed_fn=embed_fn)
        tag_meta = {t["id"]: t for t in cfg["interest_tags"]}

        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in scored:
            for tid in s["matched_tags"]:
                grouped[tid].append(s)

        now = utc_now_iso()
        saved_rollups: List[Dict[str, Any]] = []
        for tid, items in grouped.items():
            if len(items) < min_eps:
                continue
            meta = tag_meta.get(tid, {"label": tid, "label_zh": tid})
            topic_label = f"{meta['label']} / {meta['label_zh']}"
            blocks = [_build_episode_context_block(it, raw_in_context=raw_in_context) for it in items[:10]]
            prompt = (
                f"周次: {wk}\n"
                f"主题: {topic_label}\n"
                f"共 {len(items)} 期相关节目：\n\n"
                + "\n\n---\n\n".join(blocks)
            )
            raw_resp = llm_fn(cfg["llm"], prompt, ROLLUP_SYSTEM, 0.25)
            consensus = ""
            disagreements = ""
            try:
                parsed = json.loads(_strip_json_fences(raw_resp))
                consensus = str(parsed.get("consensus_summary") or "").strip()
                disagreements = str(parsed.get("disagreements") or "").strip()
            except Exception:
                consensus = raw_resp.strip()

            if not consensus:
                raise LLMError(f"Empty rollup response for topic {tid!r}.")

            source_files = [it["filename"] for it in items]
            conn.execute(
                "DELETE FROM topic_rollups WHERE week_label = ? AND topic_id = ?",
                (wk, tid),
            )
            cur = conn.execute(
                """
                INSERT INTO topic_rollups
                    (week_label, topic_id, topic_label, episode_count, source_filenames_json,
                     consensus_summary, disagreements, created_at, model_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wk,
                    tid,
                    topic_label,
                    len(items),
                    json.dumps(source_files, ensure_ascii=False),
                    consensus,
                    disagreements,
                    now,
                    cfg["llm"]["model"],
                ),
            )
            saved_rollups.append({
                "id": int(cur.lastrowid),
                "week_label": wk,
                "topic_id": tid,
                "topic_label": topic_label,
                "episode_count": len(items),
                "source_filenames": source_files,
                "consensus_summary": consensus,
                "disagreements": disagreements,
                "created_at": now,
            })

        conn.commit()

        if saved_rollups:
            rollup_dir = Path(cfg["paths"]["output_dir"]) / "rollups"
            rollup_dir.mkdir(parents=True, exist_ok=True)
            lines = [f"# 每周跨期主题汇总 — {wk}", ""]
            for r in saved_rollups:
                lines.append(f"## {r['topic_label']} ({r['episode_count']} 期)")
                lines.append(f"- **来源文件**: {', '.join(r['source_filenames'])}")
                lines.append(f"- **跨期共识**: {r['consensus_summary']}")
                if r["disagreements"]:
                    lines.append(f"- **分歧与补充**: {r['disagreements']}")
                lines.append("")
            (rollup_dir / f"rollup_{wk}.md").write_text("\n".join(lines), encoding="utf-8")

        return {"status": "ok", "week_label": wk, "rollups": saved_rollups}
    finally:
        if own_conn:
            conn.close()


# ---------------------------------------------------------------------------
# Topic Clustering (UMAP + HDBSCAN with deterministic SVD + K-Means fallback)
# ---------------------------------------------------------------------------
def _svd_2d(embeddings: np.ndarray) -> np.ndarray:
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    if centered.shape[0] < 2:
        return np.zeros((centered.shape[0], 2), dtype=np.float32)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 1), dtype=coords.dtype)])
    return coords.astype(np.float32)


def _numpy_kmeans(embeddings: np.ndarray, k: int, seed: int = 42, iters: int = 25) -> np.ndarray:
    n = embeddings.shape[0]
    k = max(1, min(k, n))
    normed = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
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


def _label_cluster(texts: Sequence[str], interest_tags: Sequence[Dict[str, Any]], cluster_id: int) -> str:
    if cluster_id == -1:
        return "Unclustered / Noise"
    combined = " ".join(texts).lower()
    best_label = ""
    best_score = 0.0
    for tag in interest_tags:
        sc = _keyword_tag_score(combined, tag)
        if sc > best_score:
            best_score = sc
            best_label = f"{tag['label']} ({tag['label_zh']})"
    if best_score >= 0.25:
        return best_label
    stop = {"the", "and", "that", "this", "with", "from", "have", "about", "they", "what", "your", "into", "more"}
    words = [w for w in re.findall(r"[a-z]{4,}", combined) if w not in stop]
    top = [w for w, _ in Counter(words).most_common(3)]
    return f"Cluster {cluster_id}: {' / '.join(top)}" if top else f"Cluster {cluster_id}"


def run_topic_clustering(
    cfg: Dict[str, Any],
    conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    """Cluster transcript chunk embeddings using UMAP + HDBSCAN (or SVD+KMeans fallback)."""
    own_conn = conn is None
    if conn is None:
        conn = get_connection(cfg["paths"]["db_path"])

    try:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.episode_id, c.section_title, c.text, c.embedding, e.filename, e.title
            FROM chunks c
            JOIN episodes e ON c.episode_id = e.id
            WHERE c.embedding IS NOT NULL
            ORDER BY c.id ASC
            """
        ).fetchall()

        if len(rows) < 2:
            return {
                "status": "insufficient_chunks",
                "method": "none",
                "point_count": len(rows),
                "cluster_count": 0,
                "clusters": [],
                "points": [],
            }

        embeddings = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        c_cfg = cfg["clustering"]
        seed = int(c_cfg["random_state"])
        method = "svd_kmeans_fallback"

        coords: Optional[np.ndarray] = None
        labels: Optional[np.ndarray] = None

        if c_cfg.get("method", "umap_hdbscan") == "umap_hdbscan" and len(rows) >= 6:
            try:
                import umap  # type: ignore
                import hdbscan  # type: ignore

                n_neighbors = min(int(c_cfg["umap_n_neighbors"]), max(2, len(rows) - 1))
                reducer = umap.UMAP(
                    n_components=2,
                    n_neighbors=n_neighbors,
                    min_dist=float(c_cfg["umap_min_dist"]),
                    metric="cosine",
                    random_state=seed,
                )
                coords = np.asarray(reducer.fit_transform(embeddings), dtype=np.float32)
                min_cs = min(int(c_cfg["hdbscan_min_cluster_size"]), max(2, len(rows) // 2))
                clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cs, metric="euclidean")
                labels = np.asarray(clusterer.fit_predict(coords), dtype=np.int32)
                method = "umap_hdbscan"
            except ImportError:
                coords = None
                labels = None

        if coords is None or labels is None:
            coords = _svd_2d(embeddings)
            k = min(int(c_cfg["fallback_n_clusters"]), max(2, len(rows) // 2))
            labels = _numpy_kmeans(embeddings, k=k, seed=seed)
            method = "svd_kmeans_fallback"

        cluster_texts: Dict[int, List[str]] = defaultdict(list)
        for row, cid in zip(rows, labels):
            cluster_texts[int(cid)].append(f"{row['title'] or ''} {row['section_title'] or ''} {row['text'] or ''}")

        label_map = {
            cid: _label_cluster(texts, cfg["interest_tags"], cid)
            for cid, texts in cluster_texts.items()
        }

        now = utc_now_iso()
        conn.execute("DELETE FROM chunk_clusters")
        for row, (x, y), cid in zip(rows, coords, labels):
            cid_i = int(cid)
            snippet = (row["text"] or "").replace("\n", " ").strip()[:240]
            conn.execute(
                """
                INSERT INTO chunk_clusters
                    (chunk_id, episode_id, filename, title, section_title, x, y, cluster_id, cluster_label, snippet, method, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(row["chunk_id"]),
                    int(row["episode_id"]),
                    row["filename"],
                    row["title"] or row["filename"],
                    row["section_title"] or "",
                    round(float(x), 5),
                    round(float(y), 5),
                    cid_i,
                    label_map[cid_i],
                    snippet,
                    method,
                    now,
                ),
            )
        conn.commit()
        return get_cluster_map(conn)
    finally:
        if own_conn:
            conn.close()


def get_cluster_map(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Read stored 2D topic clusters from SQLite as a JSON-serializable map."""
    rows = conn.execute(
        """
        SELECT chunk_id, episode_id, filename, title, section_title, x, y, cluster_id, cluster_label, snippet, method, updated_at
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
            "clusters": [],
            "points": [],
        }

    cluster_summary: Dict[int, Dict[str, Any]] = {}
    points: List[Dict[str, Any]] = []
    for r in rows:
        cid = int(r["cluster_id"])
        if cid not in cluster_summary:
            cluster_summary[cid] = {
                "cluster_id": cid,
                "cluster_label": r["cluster_label"],
                "point_count": 0,
                "episodes": set(),
            }
        cluster_summary[cid]["point_count"] += 1
        cluster_summary[cid]["episodes"].add(r["filename"])
        points.append({
            "chunk_id": int(r["chunk_id"]),
            "episode_id": int(r["episode_id"]),
            "filename": r["filename"],
            "title": r["title"],
            "section_title": r["section_title"],
            "x": float(r["x"]),
            "y": float(r["y"]),
            "cluster_id": cid,
            "cluster_label": r["cluster_label"],
            "snippet": r["snippet"],
        })

    clusters_list = [
        {
            "cluster_id": c["cluster_id"],
            "cluster_label": c["cluster_label"],
            "point_count": c["point_count"],
            "episode_count": len(c["episodes"]),
        }
        for c in sorted(cluster_summary.values(), key=lambda x: x["cluster_id"])
    ]
    return {
        "status": "ok",
        "method": rows[0]["method"],
        "updated_at": rows[0]["updated_at"],
        "point_count": len(points),
        "cluster_count": len(clusters_list),
        "clusters": clusters_list,
        "points": points,
    }
