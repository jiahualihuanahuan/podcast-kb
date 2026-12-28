#!/usr/bin/env python3
"""
Northyard-styled FastAPI UI and SQLite Feedback API for podcast-kb.

Endpoints:
  GET  /                  Northyard-styled single-page dashboard
  GET  /health            Service & database health check
  GET  /api/health        Alias for /health
  GET  /api/digest/today  Today's (or latest) daily digest + feedback & weights
  GET  /api/clusters      UMAP/HDBSCAN topic cluster map + feedback & weights
  POST /api/feedback      Record useful / not_useful signal into SQLite
  GET  /api/feedback      List recent feedback signals (filterable)
  GET  /api/weights       Computed topic selection weights from SQLite signals
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ui.data_loaders import load_cluster_map, load_interest_tags, load_today_digest, resolve_output_dir
from ui.feedback_store import (
    VALID_TARGET_TYPES,
    VALID_VOTES,
    WeightParams,
    compute_topic_weights,
    connect,
    list_signals,
    load_signals,
    load_weight_params,
    record_signal,
    refresh_topic_weights_cache,
    resolve_db_path,
    target_counts,
    weights_from_signals,
)

UI_DIR = Path(__file__).resolve().parent
STATIC_DIR = UI_DIR / "static"


class FeedbackRequest(BaseModel):
    vote: str = Field(..., description="'useful' or 'not_useful'")
    target_type: str = Field(default="digest_item", description="'digest_item', 'cluster', or 'topic'")
    target_id: Optional[str] = Field(default=None, description="ID of digest item, cluster, or topic")
    digest_item_id: Optional[str | int] = Field(default=None, description="Alias for target_id on digest items")
    topic_id: Optional[str] = Field(default=None, description="Single topic id to weight")
    topic_ids: List[str] = Field(default_factory=list, description="List of topic ids to weight")
    title: str = Field(default="", description="Optional human-readable item/cluster title")
    note: str = Field(default="", description="Optional short feedback note")


def _extract_topic_ids(req: FeedbackRequest, resolved_target_id: str) -> List[str]:
    ids: List[str] = []
    for t in req.topic_ids:
        s = str(t).strip()
        if s and s not in ids:
            ids.append(s)
    if req.topic_id and req.topic_id.strip() and req.topic_id.strip() not in ids:
        ids.append(req.topic_id.strip())
    if not ids:
        if req.target_type == "cluster":
            ids.append(resolved_target_id if resolved_target_id.startswith("cluster:") else f"cluster:{resolved_target_id}")
        elif req.target_type == "topic":
            ids.append(resolved_target_id)
        else:
            ids.append("general")
    return ids


def create_app(
    *,
    db_path: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    digest_path: Optional[str | Path] = None,
    digest_dir: Optional[str | Path] = None,
    clusters_path: Optional[str | Path] = None,
    clusters_dir: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
    weight_params: Optional[WeightParams] = None,
) -> FastAPI:
    application = FastAPI(
        title="podcast-kb · Learning Digest & Topic Map",
        version="1.0.0",
        description="Northyard-styled FastAPI UI and SQLite feedback weighting API for podcast-kb.",
    )

    resolved_db = resolve_db_path(db_path)
    resolved_out = resolve_output_dir(output_dir)
    params = weight_params or load_weight_params(str(config_path) if config_path else None)

    application.state.db_path = resolved_db
    application.state.output_dir = resolved_out
    application.state.digest_path = digest_path
    application.state.digest_dir = digest_dir
    application.state.clusters_path = clusters_path
    application.state.clusters_dir = clusters_dir
    application.state.config_path = config_path
    application.state.weight_params = params

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _conn():
        return connect(application.state.db_path)

    def _weights_payload(conn) -> Dict[str, Any]:
        tags_meta = load_interest_tags(application.state.config_path)
        signals = load_signals(conn)
        weights = weights_from_signals(signals, params=application.state.weight_params)
        items: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for tid, meta in tags_meta.items():
            w = weights.get(tid) or {
                "topic_id": tid,
                "useful_count": 0,
                "not_useful_count": 0,
                "useful_decayed": 0.0,
                "not_useful_decayed": 0.0,
                "weight": round(application.state.weight_params.base_weight, 4),
            }
            items.append({**w, "label": meta["label"], "label_zh": meta["label_zh"]})
            seen.add(tid)
        for tid in sorted(weights.keys()):
            if tid in seen:
                continue
            w = weights[tid]
            items.append({**w, "label": tid, "label_zh": tid})
        items.sort(key=lambda x: (-float(x["weight"]), x["topic_id"]))
        return {
            "params": application.state.weight_params.to_dict(),
            "weights": {it["topic_id"]: it for it in items},
            "items": items,
        }

    @application.get("/", response_class=HTMLResponse)
    def index():
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=500, detail="UI template ui/static/index.html not found.")
        return HTMLResponse(index_html.read_text(encoding="utf-8"))

    @application.get("/health")
    @application.get("/api/health")
    def health():
        conn = _conn()
        try:
            signals = load_signals(conn)
            digest = load_today_digest(
                conn,
                digest_path=application.state.digest_path,
                digest_dir=application.state.digest_dir,
                output_dir=application.state.output_dir,
            )
            clusters = load_cluster_map(
                conn,
                clusters_path=application.state.clusters_path,
                clusters_dir=application.state.clusters_dir,
                output_dir=application.state.output_dir,
            )
            return {
                "status": "ok",
                "service": "podcast-kb-ui",
                "feedback_signals": len(signals),
                "digest_status": digest["status"],
                "digest_date": digest["digest_date"],
                "cluster_status": clusters["status"],
                "cluster_points": clusters["point_count"],
            }
        finally:
            conn.close()

    @application.get("/api/digest/today")
    def get_today_digest(date: Optional[str] = Query(default=None, description="Optional YYYY-MM-DD override")):
        conn = _conn()
        try:
            digest = load_today_digest(
                conn,
                requested_date=date,
                digest_path=application.state.digest_path,
                digest_dir=application.state.digest_dir,
                output_dir=application.state.output_dir,
            )
            signals = load_signals(conn)
            t_counts = target_counts(signals)
            w_map = weights_from_signals(signals, params=application.state.weight_params)
            tags_meta = load_interest_tags(application.state.config_path)

            for item in digest["items"]:
                key = f"digest_item:{item['id']}"
                item["feedback"] = t_counts.get(key, {"useful": 0, "not_useful": 0})
                item_weights = {}
                for tid in item.get("matched_tags") or []:
                    item_weights[tid] = w_map.get(tid, {}).get(
                        "weight", round(application.state.weight_params.base_weight, 4)
                    )
                item["topic_weights"] = item_weights

            digest["tags_meta"] = tags_meta
            digest["weights"] = {k: v["weight"] for k, v in w_map.items()}
            return digest
        finally:
            conn.close()

    @application.get("/api/clusters")
    def get_clusters():
        conn = _conn()
        try:
            cmap = load_cluster_map(
                conn,
                clusters_path=application.state.clusters_path,
                clusters_dir=application.state.clusters_dir,
                output_dir=application.state.output_dir,
            )
            signals = load_signals(conn)
            t_counts = target_counts(signals)
            w_map = weights_from_signals(signals, params=application.state.weight_params)
            base_w = round(application.state.weight_params.base_weight, 4)

            for c in cmap["clusters"]:
                cid_str = str(c["cluster_id"])
                tid = c["topic_id"]
                fb = t_counts.get(f"cluster:{cid_str}") or t_counts.get(f"cluster:{tid}") or {
                    "useful": 0,
                    "not_useful": 0,
                }
                c["feedback"] = fb
                c["weight"] = w_map.get(tid, {}).get("weight", base_w)

            cmap["weights"] = {k: v["weight"] for k, v in w_map.items()}
            return cmap
        finally:
            conn.close()

    @application.post("/api/feedback")
    def post_feedback(req: FeedbackRequest):
        vote = req.vote.strip().lower()
        if vote not in VALID_VOTES:
            raise HTTPException(
                status_code=422,
                detail=f"vote must be one of {VALID_VOTES}, got {req.vote!r}",
            )
        target_type = req.target_type.strip().lower()
        if target_type not in VALID_TARGET_TYPES:
            raise HTTPException(
                status_code=422,
                detail=f"target_type must be one of {VALID_TARGET_TYPES}, got {req.target_type!r}",
            )
        resolved_target_id = (
            str(req.target_id).strip()
            if req.target_id is not None and str(req.target_id).strip() != ""
            else (str(req.digest_item_id).strip() if req.digest_item_id is not None else "")
        )
        if not resolved_target_id:
            raise HTTPException(status_code=422, detail="target_id (or digest_item_id) is required")

        topic_ids = _extract_topic_ids(req, resolved_target_id)
        conn = _conn()
        try:
            saved = record_signal(
                conn,
                target_type=target_type,
                target_id=resolved_target_id,
                topic_ids=topic_ids,
                vote=vote,
                title=req.title.strip(),
                note=req.note.strip(),
            )
            signals = load_signals(conn)
            all_weights = weights_from_signals(signals, params=application.state.weight_params)
            refresh_topic_weights_cache(conn, all_weights)
            t_counts = target_counts(signals)
            target_key = f"{target_type}:{resolved_target_id}"
            updated_weights = {tid: all_weights[tid] for tid in topic_ids if tid in all_weights}
            return {
                "status": "ok",
                "stored_in": saved["stored_in"],
                "signal_ids": saved["ids"],
                "created_at": saved["created_at"],
                "target_type": target_type,
                "target_id": resolved_target_id,
                "topic_ids": topic_ids,
                "vote": vote,
                "target_feedback": t_counts.get(target_key, {"useful": 0, "not_useful": 0}),
                "updated_weights": updated_weights,
            }
        finally:
            conn.close()

    @application.get("/api/feedback")
    def get_feedback(
        target_type: Optional[str] = Query(default=None),
        topic_id: Optional[str] = Query(default=None),
        vote: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ):
        if target_type and target_type not in VALID_TARGET_TYPES:
            raise HTTPException(status_code=422, detail=f"Invalid target_type: {target_type}")
        if vote and vote not in VALID_VOTES:
            raise HTTPException(status_code=422, detail=f"Invalid vote: {vote}")
        conn = _conn()
        try:
            items = list_signals(conn, target_type=target_type, topic_id=topic_id, vote=vote, limit=limit)
            return {"count": len(items), "signals": items}
        finally:
            conn.close()

    @application.get("/api/weights")
    def get_weights():
        conn = _conn()
        try:
            return _weights_payload(conn)
        finally:
            conn.close()

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("UI_PORT", "8087"))
    uvicorn.run("ui.app:app", host="0.0.0.0", port=port)
