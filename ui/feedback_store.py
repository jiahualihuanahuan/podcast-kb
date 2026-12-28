#!/usr/bin/env python3
"""
Feedback storage and topic-weight computation for the podcast-kb UI.

Design
------
* Uses the shared knowledge-base SQLite (paths.db_path in config.yaml,
  default ./kb_output/podcast_kb.sqlite), opened in WAL mode.
* Votes on digest items that exist in the pipeline's digest_items table are
  written to the pipeline's own feedback table (same columns as
  learning_pipeline.record_feedback), so the digest ranking picks them up.
* Votes on topics / clusters (or on digest items that only exist in a digest
  file) are written to an additive table ui_feedback created by this module.
  Existing tables are never altered.
* Topic weights are always recomputed from the raw signals (both tables), so
  they stay correct even if another component rewrites the cached
  topic_weights table. The cache is refreshed best-effort after each vote.
"""

from __future__ import annotations

import math
import os
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_VOTES = ("useful", "not_useful")
VALID_TARGET_TYPES = ("digest_item", "topic", "cluster")


@dataclass(frozen=True)
class WeightParams:
    base_weight: float = 1.0
    useful_step: float = 0.15
    not_useful_step: float = 0.20
    min_weight: float = 0.4
    max_weight: float = 2.0
    half_life_days: float = 0.0  # 0 disables recency decay
    prior_strength: float = 0.0  # optional Bayesian shrinkage toward 0 net signal

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _env_float(name: str) -> Optional[float]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def load_weight_params(config_path: Optional[str] = None) -> WeightParams:
    """Read feedback: from config.yaml when available; env vars override."""
    values: Dict[str, float] = {}
    path = Path(config_path or os.getenv("PODCAST_KB_CONFIG") or (REPO_ROOT / "config.yaml"))
    if path.exists():
        try:
            import yaml  # optional dependency

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            fb = data.get("feedback") or {}
            for key in ("base_weight", "useful_step", "not_useful_step", "min_weight", "max_weight"):
                if key in fb:
                    values[key] = float(fb[key])
        except Exception:
            values = {}
    for key, env in (
        ("base_weight", "FEEDBACK_BASE_WEIGHT"),
        ("useful_step", "FEEDBACK_USEFUL_STEP"),
        ("not_useful_step", "FEEDBACK_NOT_USEFUL_STEP"),
        ("min_weight", "FEEDBACK_MIN_WEIGHT"),
        ("max_weight", "FEEDBACK_MAX_WEIGHT"),
        ("half_life_days", "FEEDBACK_HALF_LIFE_DAYS"),
        ("prior_strength", "FEEDBACK_PRIOR_STRENGTH"),
    ):
        v = _env_float(env)
        if v is not None:
            values[key] = v
    params = WeightParams(**values)
    if params.min_weight <= 0 or params.min_weight > params.max_weight:
        params = WeightParams(**{**values, "min_weight": 0.4, "max_weight": max(2.0, params.min_weight)})
    return params


def compute_weight(
    useful: float,
    not_useful: float,
    params: Optional[WeightParams] = None,
) -> float:
    """Deterministic topic weight.

    raw    = base + useful_step * U - not_useful_step * N
    if prior_strength k > 0:  raw = base + (raw - base) * (U + N) / (U + N + k)
    weight = clamp(raw, min_weight, max_weight)

    U and N are (optionally recency-decayed) signal counts. With defaults this
    is exactly the pipeline formula: 1.0 + 0.15*U - 0.20*N, clamped to [0.4, 2.0].
    """
    p = params or WeightParams()
    raw = p.base_weight + p.useful_step * useful - p.not_useful_step * not_useful
    total = useful + not_useful
    if p.prior_strength > 0 and total > 0:
        raw = p.base_weight + (raw - p.base_weight) * total / (total + p.prior_strength)
    return round(max(p.min_weight, min(p.max_weight, raw)), 4)


def _parse_ts(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def decay_factor(created_at: str, now: datetime, half_life_days: float) -> float:
    if not half_life_days or half_life_days <= 0:
        return 1.0
    dt = _parse_ts(created_at)
    if dt is None:
        return 1.0
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    return math.pow(0.5, age_days / half_life_days)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------
UI_FEEDBACK_SQL = """
CREATE TABLE IF NOT EXISTS ui_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL DEFAULT '',
    topic_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    vote TEXT NOT NULL CHECK (vote IN ('useful', 'not_useful')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ui_feedback_topic ON ui_feedback(topic_id);
CREATE INDEX IF NOT EXISTS idx_ui_feedback_target ON ui_feedback(target_type, target_id);
"""


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.executescript(UI_FEEDBACK_SQL)
    conn.commit()
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _pipeline_feedback_usable(conn: sqlite3.Connection) -> bool:
    if not table_exists(conn, "feedback"):
        return False
    return {"digest_item_id", "topic_id", "vote", "created_at"}.issubset(_columns(conn, "feedback"))


def load_signals(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """All feedback signals from the pipeline table and the UI table."""
    signals: List[Dict[str, Any]] = []
    if _pipeline_feedback_usable(conn):
        note_col = "note" if "note" in _columns(conn, "feedback") else "'' AS note"
        for r in conn.execute(
            f"SELECT id, digest_item_id, topic_id, vote, {note_col}, created_at FROM feedback"
        ).fetchall():
            signals.append({
                "source": "pipeline",
                "id": int(r["id"]),
                "target_type": "digest_item",
                "target_id": str(r["digest_item_id"]),
                "topic_id": r["topic_id"],
                "title": "",
                "vote": r["vote"],
                "note": r["note"] or "",
                "created_at": r["created_at"],
            })
    for r in conn.execute(
        "SELECT id, target_type, target_id, topic_id, title, vote, note, created_at FROM ui_feedback"
    ).fetchall():
        signals.append({
            "source": "ui",
            "id": int(r["id"]),
            "target_type": r["target_type"],
            "target_id": r["target_id"],
            "topic_id": r["topic_id"],
            "title": r["title"] or "",
            "vote": r["vote"],
            "note": r["note"] or "",
            "created_at": r["created_at"],
        })
    return signals


def aggregate_topic_counts(
    signals: Iterable[Dict[str, Any]],
    params: WeightParams,
    now: Optional[datetime] = None,
) -> Dict[str, Dict[str, float]]:
    now = now or datetime.now(timezone.utc)
    out: Dict[str, Dict[str, float]] = {}
    for s in signals:
        tid = s.get("topic_id") or "general"
        c = out.setdefault(tid, {"useful": 0, "not_useful": 0, "useful_effective": 0.0, "not_useful_effective": 0.0})
        if s["vote"] not in VALID_VOTES:
            continue
        c[s["vote"]] += 1
        c[s["vote"] + "_effective"] += decay_factor(s.get("created_at", ""), now, params.half_life_days)
    return out


def target_counts(signals: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Counts keyed by "<target_type>:<target_id>", deduplicating multi-topic votes from one click."""
    out: Dict[str, Dict[str, int]] = {}
    seen_events: set[tuple] = set()
    for s in signals:
        key = f"{s['target_type']}:{s['target_id']}"
        vote = s.get("vote")
        if vote not in VALID_VOTES:
            continue
        event_key = (key, vote, s.get("created_at") or s.get("id"))
        if event_key in seen_events:
            continue
        seen_events.add(event_key)
        c = out.setdefault(key, {"useful": 0, "not_useful": 0})
        c[vote] += 1
    return out


def weights_from_signals(
    signals: List[Dict[str, Any]],
    params: WeightParams,
    configured_topics: Optional[Iterable[str]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Dict[str, Any]]:
    counts = aggregate_topic_counts(signals, params, now=now)
    ids = list(dict.fromkeys(list(configured_topics or []) + sorted(counts.keys())))
    result: Dict[str, Dict[str, Any]] = {}
    for tid in ids:
        c = counts.get(tid, {"useful": 0, "not_useful": 0, "useful_effective": 0.0, "not_useful_effective": 0.0})
        result[tid] = {
            "topic_id": tid,
            "useful_count": int(c["useful"]),
            "not_useful_count": int(c["not_useful"]),
            "weight": compute_weight(c["useful_effective"], c["not_useful_effective"], params),
        }
    return result


def compute_topic_weights(
    db_path: str | Path,
    params: Optional[WeightParams] = None,
    configured_topics: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Reusable helper for topic-selection pipelines.

    Returns {topic_id: {"topic_id", "useful_count", "not_useful_count", "weight"}}.
    Topics without feedback get the baseline weight.
    """
    p = params or load_weight_params()
    conn = connect(db_path)
    try:
        signals = load_signals(conn)
    finally:
        conn.close()
    return weights_from_signals(signals, p, configured_topics)


def topic_weight_map(db_path: str | Path, params: Optional[WeightParams] = None) -> Dict[str, float]:
    """Convenience: {topic_id: weight} for multiplying candidate scores."""
    return {tid: v["weight"] for tid, v in compute_topic_weights(db_path, params).items()}


def refresh_topic_weights_cache(conn: sqlite3.Connection, weights: Dict[str, Dict[str, Any]]) -> None:
    """Best-effort refresh of the pipeline's cached topic_weights table."""
    if not table_exists(conn, "topic_weights"):
        return
    if not {"topic_id", "useful_count", "not_useful_count", "weight", "updated_at"}.issubset(_columns(conn, "topic_weights")):
        return
    now = utc_now_iso()
    try:
        for tid, w in weights.items():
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
                (tid, w["useful_count"], w["not_useful_count"], w["weight"], now),
            )
        conn.commit()
    except sqlite3.Error:
        conn.rollback()


def record_signal(
    conn: sqlite3.Connection,
    *,
    target_type: str,
    target_id: str,
    topic_ids: List[str],
    vote: str,
    title: str = "",
    note: str = "",
) -> Dict[str, Any]:
    """Persist one vote per topic. Digest items in digest_items go to feedback."""
    now = utc_now_iso()
    use_pipeline = False
    item_pk: Optional[int] = None
    if (
        target_type == "digest_item"
        and target_id
        and _pipeline_feedback_usable(conn)
        and table_exists(conn, "digest_items")
    ):
        try:
            item_pk = int(target_id)
        except ValueError:
            item_pk = None
        if item_pk is not None:
            use_pipeline = conn.execute("SELECT 1 FROM digest_items WHERE id = ?", (item_pk,)).fetchone() is not None

    ids: List[int] = []
    fb_cols = _columns(conn, "feedback") if use_pipeline else set()
    for tid in topic_ids:
        if use_pipeline:
            if "note" in fb_cols:
                cur = conn.execute(
                    "INSERT INTO feedback (digest_item_id, topic_id, vote, note, created_at) VALUES (?, ?, ?, ?, ?)",
                    (item_pk, tid, vote, note, now),
                )
            else:
                cur = conn.execute(
                    "INSERT INTO feedback (digest_item_id, topic_id, vote, created_at) VALUES (?, ?, ?, ?)",
                    (item_pk, tid, vote, now),
                )
        else:
            cur = conn.execute(
                """INSERT INTO ui_feedback (target_type, target_id, topic_id, title, vote, note, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (target_type, target_id, tid, title, vote, note, now),
            )
        ids.append(int(cur.lastrowid))
    conn.commit()
    return {"ids": ids, "stored_in": "feedback" if use_pipeline else "ui_feedback", "created_at": now}
def resolve_db_path(db_path: Optional[str | Path] = None) -> Path:
    """Resolve the shared SQLite path from argument, env vars, or repo default."""
    if db_path:
        return Path(db_path)
    for env_key in ("FEEDBACK_DB_PATH", "PODCAST_DB", "PODCAST_KB_DB"):
        val = os.getenv(env_key)
        if val and val.strip():
            return Path(val.strip())
    data_dir = os.getenv("DATA_DIR") or os.getenv("PODCAST_OUTPUT_DIR")
    if data_dir and data_dir.strip():
        return Path(data_dir.strip()) / "podcast_kb.sqlite"
    return REPO_ROOT / "kb_output" / "podcast_kb.sqlite"


def list_signals(
    conn: sqlite3.Connection,
    *,
    target_type: Optional[str] = None,
    topic_id: Optional[str] = None,
    vote: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Return recent feedback signals (newest first) across feedback and ui_feedback."""
    signals = load_signals(conn)
    filtered: List[Dict[str, Any]] = []
    for sig in signals:
        if target_type and sig.get("target_type") != target_type:
            continue
        if topic_id and sig.get("topic_id") != topic_id:
            continue
        if vote and sig.get("vote") != vote:
            continue
        filtered.append(sig)
    filtered.sort(key=lambda s: (s.get("created_at") or "", int(s.get("id") or 0)), reverse=True)
    return filtered[: max(1, min(int(limit), 500))]
