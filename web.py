#!/usr/bin/env python3
"""
FastAPI Web UI & JSON API for Podcast Knowledge Base Daily Learning Pipeline.

Endpoints:
  GET  /                         Northyard-styled minimal learning dashboard
  GET  /api/health               Health check + DB counts + active config summary
  GET  /api/digest/latest        Latest daily digest with items and feedback counts
  GET  /api/digests              Recent digests list (?limit=14)
  GET  /api/digests/{digest_id}  Specific digest by id
  GET  /api/clusters             2D UMAP + HDBSCAN topic cluster JSON map
  GET  /api/rollups              Weekly cross-episode topic rollups
  POST /api/feedback             Submit useful / not_useful vote on a digest item
  GET  /api/feedback/weights     Current feedback-adjusted interest tag weights
  GET  /api/config/tags          Configured interest tags from config.yaml
  POST /api/jobs/daily-digest    Trigger daily digest on demand
  POST /api/jobs/rollup          Trigger weekly topic rollup on demand
  POST /api/jobs/cluster         Trigger topic clustering refresh on demand
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from config_loader import load_config
from db import get_connection
from learning_pipeline import (
    get_cluster_map,
    get_topic_weights,
    record_feedback,
    run_daily_digest,
    run_topic_clustering,
    run_weekly_rollup,
)
from llm_client import LLMError


STATIC_INDEX = Path(__file__).with_name("static") / "index.html"


class FeedbackRequest(BaseModel):
    digest_item_id: int = Field(..., ge=1)
    vote: str = Field(..., pattern="^(useful|not_useful)$")
    note: str = ""
    topic_id: Optional[str] = None


def create_app(cfg: Optional[Dict[str, Any]] = None) -> FastAPI:
    app_cfg = cfg or load_config()
    application = FastAPI(title="Podcast KB · Daily Learning Pipeline", version="1.0.0")
    application.state.cfg = app_cfg

    def _conn():
        return get_connection(application.state.cfg["paths"]["db_path"])

    def _hydrate_digest(conn, row) -> Dict[str, Any]:
        items_rows = conn.execute(
            "SELECT * FROM digest_items WHERE digest_id = ? ORDER BY relevance_score DESC, id ASC",
            (row["id"],),
        ).fetchall()
        items: List[Dict[str, Any]] = []
        for it in items_rows:
            fb_rows = conn.execute(
                "SELECT vote, COUNT(*) AS cnt FROM feedback WHERE digest_item_id = ? GROUP BY vote",
                (it["id"],),
            ).fetchall()
            fb_counts = {"useful": 0, "not_useful": 0}
            for fbr in fb_rows:
                fb_counts[fbr["vote"]] = int(fbr["cnt"])
            items.append({
                "id": int(it["id"]),
                "digest_id": int(it["digest_id"]),
                "episode_id": int(it["episode_id"]),
                "filename": it["filename"],
                "title": it["title"],
                "matched_tags": json.loads(it["matched_tags_json"] or "[]"),
                "relevance_score": float(it["relevance_score"]),
                "why_it_matters": it["why_it_matters"],
                "snippet": it["snippet"],
                "feedback": fb_counts,
                "created_at": it["created_at"],
            })
        return {
            "id": int(row["id"]),
            "digest_date": row["digest_date"],
            "created_at": row["created_at"],
            "brief_zh": row["brief_zh"],
            "item_count": int(row["item_count"]),
            "model_used": row["model_used"],
            "items": items,
        }

    @application.get("/", response_class=HTMLResponse)
    def index():
        if not STATIC_INDEX.exists():
            raise HTTPException(status_code=500, detail="UI template static/index.html not found.")
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health():
        conn = _conn()
        try:
            counts = {
                "episodes": conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
                "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                "digests": conn.execute("SELECT COUNT(*) FROM daily_digests").fetchone()[0],
                "rollups": conn.execute("SELECT COUNT(*) FROM topic_rollups").fetchone()[0],
                "cluster_points": conn.execute("SELECT COUNT(*) FROM chunk_clusters").fetchone()[0],
                "feedback_votes": conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0],
            }
            latest = conn.execute("SELECT digest_date FROM daily_digests ORDER BY digest_date DESC, id DESC LIMIT 1").fetchone()
            return {
                "status": "ok",
                "counts": counts,
                "latest_digest_date": latest["digest_date"] if latest else None,
                "timezone": application.state.cfg["schedule"]["timezone"],
                "daily_digest_cron": application.state.cfg["schedule"]["daily_digest_cron"],
                "llm_api_type": application.state.cfg["llm"]["api_type"],
                "llm_model": application.state.cfg["llm"]["model"],
                "raw_in_context": application.state.cfg["digest"]["raw_in_context"],
            }
        finally:
            conn.close()

    @application.get("/api/digest/latest")
    def latest_digest():
        conn = _conn()
        try:
            row = conn.execute(
                "SELECT * FROM daily_digests ORDER BY digest_date DESC, id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return {"digest": None}
            return {"digest": _hydrate_digest(conn, row)}
        finally:
            conn.close()

    @application.get("/api/digests")
    def list_digests(limit: int = Query(14, ge=1, le=90)):
        conn = _conn()
        try:
            rows = conn.execute(
                "SELECT id, digest_date, created_at, item_count, model_used FROM daily_digests ORDER BY digest_date DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return {"digests": [dict(r) for r in rows]}
        finally:
            conn.close()

    @application.get("/api/digests/{digest_id}")
    def get_digest(digest_id: int):
        conn = _conn()
        try:
            row = conn.execute("SELECT * FROM daily_digests WHERE id = ?", (digest_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Digest {digest_id} not found")
            return {"digest": _hydrate_digest(conn, row)}
        finally:
            conn.close()

    @application.get("/api/clusters")
    def clusters():
        conn = _conn()
        try:
            return get_cluster_map(conn)
        finally:
            conn.close()

    @application.get("/api/rollups")
    def rollups(limit: int = Query(20, ge=1, le=100)):
        conn = _conn()
        try:
            rows = conn.execute(
                "SELECT * FROM topic_rollups ORDER BY week_label DESC, episode_count DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            items = []
            for r in rows:
                items.append({
                    "id": int(r["id"]),
                    "week_label": r["week_label"],
                    "topic_id": r["topic_id"],
                    "topic_label": r["topic_label"],
                    "episode_count": int(r["episode_count"]),
                    "source_filenames": json.loads(r["source_filenames_json"] or "[]"),
                    "consensus_summary": r["consensus_summary"],
                    "disagreements": r["disagreements"],
                    "created_at": r["created_at"],
                    "model_used": r["model_used"],
                })
            return {"rollups": items}
        finally:
            conn.close()

    @application.post("/api/feedback")
    def submit_feedback(payload: FeedbackRequest):
        conn = _conn()
        try:
            result = record_feedback(
                conn,
                application.state.cfg,
                digest_item_id=payload.digest_item_id,
                vote=payload.vote,
                note=payload.note,
                topic_id=payload.topic_id,
            )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        finally:
            conn.close()

    @application.get("/api/feedback/weights")
    def feedback_weights():
        conn = _conn()
        try:
            return {"weights": list(get_topic_weights(conn, application.state.cfg).values())}
        finally:
            conn.close()

    @application.get("/api/config/tags")
    def config_tags():
        return {"interest_tags": application.state.cfg["interest_tags"]}

    @application.post("/api/jobs/daily-digest")
    def trigger_daily_digest():
        try:
            return run_daily_digest(application.state.cfg)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/api/jobs/rollup")
    def trigger_rollup():
        try:
            return run_weekly_rollup(application.state.cfg)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/api/jobs/cluster")
    def trigger_cluster():
        return run_topic_clustering(application.state.cfg)

    return application


app = create_app()
