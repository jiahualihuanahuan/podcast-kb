#!/usr/bin/env python3
"""
Data loaders for the podcast-kb FastAPI UI.

Reads:
  1. Interest tag metadata from digest_config.yaml / config.yaml (if present).
  2. Daily digests from DIGEST_PATH, SQLite (daily_digests + digest_items),
     or DIGEST_DIR / DIGEST_OUTPUT_DIR (JSON or Markdown files).
  3. UMAP/HDBSCAN topic cluster maps from CLUSTERS_JSON_PATH, CLUSTERS_DIR
     (Coder-Cluster JSON output with flexible field normalization), or
     SQLite (chunk_clusters table).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from ui.feedback_store import REPO_ROOT, table_exists

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
MD_ITEM_RE = re.compile(
    r"^-\s+\*\*(?P<title>.+?)\*\*"
    r"(?:\s*\((?P<filename>[^)]+)\))?"
    r"(?:\s*\[(?P<tags>[^\]]*)\])?"
    r"(?:\s*(?:—|--|-|:)\s*(?P<why>.+))?$"
)


def local_today_str(tz_name: Optional[str] = None) -> str:
    zone = tz_name or os.getenv("TZ") or "America/Toronto"
    try:
        return datetime.now(ZoneInfo(zone)).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def resolve_output_dir(output_dir: Optional[str | Path] = None) -> Path:
    if output_dir:
        return Path(output_dir)
    for key in ("DATA_DIR", "PODCAST_OUTPUT_DIR"):
        val = os.getenv(key)
        if val and val.strip():
            return Path(val.strip())
    return REPO_ROOT / "kb_output"


def load_interest_tags(config_path: Optional[str | Path] = None) -> Dict[str, Dict[str, str]]:
    """Load interest tag labels from digest_config.yaml or config.yaml."""
    candidates: List[Path] = []
    if config_path:
        candidates.append(Path(config_path))
    for env_key in ("DIGEST_CONFIG_PATH", "PODCAST_KB_CONFIG"):
        val = os.getenv(env_key)
        if val and val.strip():
            candidates.append(Path(val.strip()))
    candidates.extend([REPO_ROOT / "digest_config.yaml", REPO_ROOT / "config.yaml"])

    tags: Dict[str, Dict[str, str]] = {}
    try:
        import yaml
    except Exception:
        return tags

    for path in candidates:
        if not path.exists():
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for entry in raw.get("interest_tags") or []:
                tid = str(entry.get("id") or "").strip()
                if not tid or tid in tags:
                    continue
                tags[tid] = {
                    "id": tid,
                    "label": str(entry.get("label") or tid),
                    "label_zh": str(entry.get("label_zh") or entry.get("label") or tid),
                    "description": str(entry.get("description") or ""),
                }
        except Exception:
            continue
    return tags


# ---------------------------------------------------------------------------
# Daily Digest Loader
# ---------------------------------------------------------------------------

def _stable_item_id(digest_date: str, title: str, filename: str, index: int) -> str:
    seed = f"{digest_date}|{filename}|{title}|{index}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10]
    return f"file:{digest_date}:{digest}"


def _parse_markdown_digest(path: Path, fallback_date: str) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    m_date = DATE_RE.search(path.name)
    digest_date = m_date.group(1) if m_date else fallback_date

    brief_lines: List[str] = []
    items: List[Dict[str, Any]] = []
    in_sources = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            m_hdr = DATE_RE.search(stripped)
            if m_hdr:
                digest_date = m_hdr.group(1)
            continue
        if stripped.startswith("## "):
            in_sources = True
            continue
        if not in_sources:
            if stripped:
                brief_lines.append(stripped)
        else:
            m_item = MD_ITEM_RE.match(stripped)
            if m_item:
                title = m_item.group("title").strip()
                filename = (m_item.group("filename") or "").strip()
                tags_raw = (m_item.group("tags") or "").strip()
                matched_tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
                why = (m_item.group("why") or "").strip()
                items.append({
                    "id": _stable_item_id(digest_date, title, filename, len(items)),
                    "episode_id": None,
                    "filename": filename,
                    "title": title,
                    "matched_tags": matched_tags,
                    "relevance_score": 0.0,
                    "why_it_matters": why,
                    "snippet": "",
                })
            elif stripped.startswith("- "):
                body = stripped[2:].strip()
                items.append({
                    "id": _stable_item_id(digest_date, body[:60], "", len(items)),
                    "episode_id": None,
                    "filename": "",
                    "title": body[:120],
                    "matched_tags": [],
                    "relevance_score": 0.0,
                    "why_it_matters": body,
                    "snippet": "",
                })

    return {
        "status": "ok",
        "source": f"markdown:{path.name}",
        "digest_date": digest_date,
        "created_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
        "brief_zh": "\n\n".join(brief_lines).strip(),
        "model_used": "",
        "item_count": len(items),
        "items": items,
    }


def _parse_json_digest(path: Path, fallback_date: str) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw = {"items": raw}
    m_date = DATE_RE.search(path.name)
    digest_date = str(
        raw.get("digest_date") or raw.get("date") or (m_date.group(1) if m_date else fallback_date)
    )
    raw_items = raw.get("items") or raw.get("episodes") or raw.get("entries") or []
    items: List[Dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        if not isinstance(it, dict):
            continue
        title = str(it.get("title") or it.get("episode_title") or it.get("filename") or f"Item {idx + 1}")
        filename = str(it.get("filename") or it.get("source") or "")
        tags = it.get("matched_tags") or it.get("tags") or it.get("topics") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        else:
            tags = [str(t).strip() for t in tags if str(t).strip()]
        item_id = it.get("id")
        if item_id is None or str(item_id).strip() == "":
            item_id = _stable_item_id(digest_date, title, filename, idx)
        items.append({
            "id": str(item_id),
            "episode_id": it.get("episode_id"),
            "filename": filename,
            "title": title,
            "matched_tags": tags,
            "relevance_score": float(it.get("relevance_score") or it.get("score") or 0.0),
            "why_it_matters": str(it.get("why_it_matters") or it.get("summary") or it.get("reason") or ""),
            "snippet": str(it.get("snippet") or it.get("excerpt") or ""),
        })

    return {
        "status": "ok",
        "source": f"json:{path.name}",
        "digest_date": digest_date,
        "created_at": str(
            raw.get("created_at")
            or datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        ),
        "brief_zh": str(raw.get("brief_zh") or raw.get("brief") or raw.get("summary") or ""),
        "model_used": str(raw.get("model_used") or raw.get("model") or ""),
        "item_count": len(items),
        "items": items,
    }


def _load_digest_file(path: Path, fallback_date: str) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        if path.suffix.lower() == ".json":
            return _parse_json_digest(path, fallback_date)
        return _parse_markdown_digest(path, fallback_date)
    except Exception:
        return None


def _load_digest_from_sqlite(
    conn: sqlite3.Connection,
    requested_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not table_exists(conn, "daily_digests"):
        return None
    if requested_date:
        row = conn.execute(
            "SELECT * FROM daily_digests WHERE digest_date = ? ORDER BY id DESC LIMIT 1",
            (requested_date,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM daily_digests ORDER BY digest_date DESC, id DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None

    items: List[Dict[str, Any]] = []
    if table_exists(conn, "digest_items"):
        item_rows = conn.execute(
            "SELECT * FROM digest_items WHERE digest_id = ? ORDER BY relevance_score DESC, id ASC",
            (row["id"],),
        ).fetchall()
        for it in item_rows:
            try:
                matched_tags = json.loads(it["matched_tags_json"] or "[]")
            except Exception:
                matched_tags = []
            items.append({
                "id": str(it["id"]),
                "episode_id": it["episode_id"],
                "filename": str(it["filename"] or ""),
                "title": str(it["title"] or it["filename"] or f"Item {it['id']}"),
                "matched_tags": [str(t) for t in matched_tags if str(t).strip()],
                "relevance_score": float(it["relevance_score"] or 0.0),
                "why_it_matters": str(it["why_it_matters"] or ""),
                "snippet": str(it["snippet"] or ""),
            })

    return {
        "status": "ok",
        "source": "sqlite",
        "digest_id": int(row["id"]),
        "digest_date": str(row["digest_date"]),
        "created_at": str(row["created_at"] or ""),
        "brief_zh": str(row["brief_zh"] or ""),
        "model_used": str(row["model_used"] or ""),
        "item_count": len(items),
        "items": items,
    }


def _digest_search_dirs(digest_dir: Optional[str | Path], output_dir: Path) -> List[Path]:
    dirs: List[Path] = []
    if digest_dir:
        dirs.append(Path(digest_dir))
    for key in ("DIGEST_DIR", "DIGEST_OUTPUT_DIR"):
        val = os.getenv(key)
        if val and val.strip():
            dirs.append(Path(val.strip()))
    dirs.extend([output_dir / "digests", output_dir])
    seen: set[str] = set()
    unique: List[Path] = []
    for d in dirs:
        s = str(d)
        if s not in seen:
            seen.add(s)
            unique.append(d)
    return unique


def _find_digest_file(dirs: List[Path], target_date: Optional[str]) -> Optional[Path]:
    if target_date:
        names = (
            f"digest_{target_date}.json",
            f"{target_date}.json",
            f"digest_{target_date}.md",
            f"{target_date}.md",
        )
        for d in dirs:
            if not d.exists():
                continue
            for name in names:
                p = d / name
                if p.is_file():
                    return p
        return None

    # Latest available file across candidate dirs
    candidates: List[Tuple[str, float, Path]] = []
    for d in dirs:
        if not d.exists():
            continue
        for p in d.iterdir():
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".json", ".md"):
                continue
            if not (p.name.startswith("digest") or p.name == "latest.json" or DATE_RE.search(p.name)):
                continue
            m = DATE_RE.search(p.name)
            sort_date = m.group(1) if m else "0000-00-00"
            candidates.append((sort_date, p.stat().st_mtime, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def load_today_digest(
    conn: sqlite3.Connection,
    *,
    requested_date: Optional[str] = None,
    digest_path: Optional[str | Path] = None,
    digest_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load today's (or requested date's, or latest available) daily digest."""
    today = requested_date or local_today_str()
    out_dir = resolve_output_dir(output_dir)

    explicit = digest_path or os.getenv("DIGEST_PATH")
    if explicit:
        loaded = _load_digest_file(Path(explicit), today)
        if loaded is not None:
            loaded["requested_date"] = today
            loaded["is_today"] = loaded["digest_date"] == today
            return loaded

    # 1. Exact date in SQLite
    loaded = _load_digest_from_sqlite(conn, requested_date=today)
    if loaded is not None:
        loaded["requested_date"] = today
        loaded["is_today"] = True
        return loaded

    # 2. Exact date file in DIGEST_DIR / output_dir
    dirs = _digest_search_dirs(digest_dir, out_dir)
    exact_file = _find_digest_file(dirs, target_date=today)
    if exact_file is not None:
        loaded = _load_digest_file(exact_file, today)
        if loaded is not None:
            loaded["requested_date"] = today
            loaded["is_today"] = True
            return loaded

    # 3. If caller asked for a specific date and it wasn't found, return empty
    if requested_date:
        return {
            "status": "empty",
            "source": "none",
            "requested_date": today,
            "digest_date": today,
            "is_today": False,
            "created_at": "",
            "brief_zh": "",
            "model_used": "",
            "item_count": 0,
            "items": [],
        }

    # 4. Fallback to latest digest in SQLite or latest digest file
    loaded = _load_digest_from_sqlite(conn, requested_date=None)
    if loaded is not None:
        loaded["requested_date"] = today
        loaded["is_today"] = loaded["digest_date"] == today
        return loaded

    latest_file = _find_digest_file(dirs, target_date=None)
    if latest_file is not None:
        loaded = _load_digest_file(latest_file, today)
        if loaded is not None:
            loaded["requested_date"] = today
            loaded["is_today"] = loaded["digest_date"] == today
            return loaded

    return {
        "status": "empty",
        "source": "none",
        "requested_date": today,
        "digest_date": today,
        "is_today": False,
        "created_at": "",
        "brief_zh": "",
        "model_used": "",
        "item_count": 0,
        "items": [],
    }


# ---------------------------------------------------------------------------
# UMAP / HDBSCAN Topic Cluster Map Loader
# ---------------------------------------------------------------------------

def _extract_xy(item: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    for xk, yk in (("x", "y"), ("umap_x", "umap_y"), ("x_coord", "y_coord")):
        if xk in item and yk in item:
            try:
                return float(item[xk]), float(item[yk])
            except (TypeError, ValueError):
                pass
    for ck in ("umap", "coords", "coordinates", "position", "pos"):
        val = item.get(ck)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            try:
                return float(val[0]), float(val[1])
            except (TypeError, ValueError):
                pass
        if isinstance(val, dict) and "x" in val and "y" in val:
            try:
                return float(val["x"]), float(val["y"])
            except (TypeError, ValueError):
                pass
    return None, None


def _extract_cluster_id(item: Dict[str, Any], default: int = -1) -> int:
    for key in ("cluster_id", "cluster", "hdbscan_cluster", "label_id", "id"):
        if key in item and item[key] is not None:
            try:
                return int(item[key])
            except (TypeError, ValueError):
                pass
    return default


def _normalize_cluster_payload(raw: Any, source: str) -> Dict[str, Any]:
    if isinstance(raw, list):
        raw = {"points": raw}
    if not isinstance(raw, dict):
        return _empty_cluster_map()

    raw_points = (
        raw.get("points")
        or raw.get("items")
        or raw.get("episodes")
        or raw.get("chunks")
        or raw.get("nodes")
        or []
    )
    raw_clusters = raw.get("clusters") or raw.get("topics") or []

    # Build metadata map from pre-computed cluster summaries (if present)
    cluster_meta: Dict[int, Dict[str, Any]] = {}
    nested_points: List[Dict[str, Any]] = []
    for idx, c in enumerate(raw_clusters):
        if not isinstance(c, dict):
            continue
        cid = _extract_cluster_id(c, default=idx)
        label = str(
            c.get("cluster_label")
            or c.get("label")
            or c.get("topic")
            or c.get("topic_label")
            or c.get("name")
            or ("噪声 / 离群" if cid == -1 else f"Topic {cid}")
        )
        kw = c.get("keywords") or c.get("top_terms") or c.get("tags") or []
        if isinstance(kw, str):
            kw = [k.strip() for k in kw.split(",") if k.strip()]
        else:
            kw = [str(k).strip() for k in kw if str(k).strip()]
        topic_id = str(c.get("topic_id") or (f"cluster:{cid}" if cid >= 0 else "cluster:noise"))
        cluster_meta[cid] = {
            "cluster_id": cid,
            "topic_id": topic_id,
            "label": label,
            "keywords": kw,
            "is_noise": cid == -1,
        }
        # Support nested points inside each cluster object
        c_pts = c.get("points") or c.get("items") or c.get("members") or []
        if isinstance(c_pts, list) and c_pts and not raw_points:
            for p in c_pts:
                if isinstance(p, dict):
                    merged = dict(p)
                    merged.setdefault("cluster_id", cid)
                    merged.setdefault("cluster_label", label)
                    nested_points.append(merged)

    if not raw_points and nested_points:
        raw_points = nested_points

    points: List[Dict[str, Any]] = []
    grouped: Dict[int, Dict[str, Any]] = {}

    for idx, pt in enumerate(raw_points):
        if not isinstance(pt, dict):
            continue
        x, y = _extract_xy(pt)
        if x is None or y is None:
            continue
        cid = _extract_cluster_id(pt, default=-1)
        meta = cluster_meta.get(cid, {})
        label = str(
            pt.get("cluster_label")
            or pt.get("topic_label")
            or pt.get("topic")
            or meta.get("label")
            or ("噪声 / 离群" if cid == -1 else f"Topic {cid}")
        )
        tags = pt.get("tags") or pt.get("matched_tags") or pt.get("keywords") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        else:
            tags = [str(t).strip() for t in tags if str(t).strip()]

        norm_pt = {
            "id": str(pt.get("chunk_id") or pt.get("id") or f"pt-{idx}"),
            "episode_id": pt.get("episode_id"),
            "x": round(x, 5),
            "y": round(y, 5),
            "cluster_id": cid,
            "cluster_label": label,
            "is_noise": cid == -1,
            "title": str(pt.get("title") or pt.get("episode_title") or pt.get("filename") or f"Point {idx + 1}"),
            "section_title": str(pt.get("section_title") or pt.get("section") or ""),
            "filename": str(pt.get("filename") or pt.get("source") or ""),
            "snippet": str(pt.get("snippet") or pt.get("excerpt") or pt.get("text") or "")[:360],
            "tags": tags,
        }
        points.append(norm_pt)

        if cid not in grouped:
            grouped[cid] = {
                "cluster_id": cid,
                "topic_id": meta.get("topic_id") or (f"cluster:{cid}" if cid >= 0 else "cluster:noise"),
                "label": label,
                "is_noise": cid == -1,
                "keywords": list(meta.get("keywords") or []),
                "point_count": 0,
                "episodes": set(),
                "sum_x": 0.0,
                "sum_y": 0.0,
                "sample_titles": [],
            }
        g = grouped[cid]
        g["point_count"] += 1
        g["sum_x"] += x
        g["sum_y"] += y
        if norm_pt["filename"]:
            g["episodes"].add(norm_pt["filename"])
        if norm_pt["title"] and norm_pt["title"] not in g["sample_titles"] and len(g["sample_titles"]) < 4:
            g["sample_titles"].append(norm_pt["title"])
        for t in tags:
            if t not in g["keywords"] and len(g["keywords"]) < 8:
                g["keywords"].append(t)

    clusters_list: List[Dict[str, Any]] = []
    for cid in sorted(grouped.keys(), key=lambda k: (k == -1, k)):
        g = grouped[cid]
        cnt = max(1, g["point_count"])
        clusters_list.append({
            "cluster_id": cid,
            "topic_id": g["topic_id"],
            "label": g["label"],
            "is_noise": g["is_noise"],
            "keywords": g["keywords"],
            "point_count": g["point_count"],
            "episode_count": len(g["episodes"]),
            "episodes": sorted(g["episodes"]),
            "sample_titles": g["sample_titles"],
            "centroid": {"x": round(g["sum_x"] / cnt, 5), "y": round(g["sum_y"] / cnt, 5)},
        })

    noise_count = sum(1 for p in points if p["is_noise"])
    non_noise_clusters = sum(1 for c in clusters_list if not c["is_noise"])

    return {
        "status": "ok" if points else "empty",
        "source": source,
        "method": str(raw.get("method") or raw.get("algorithm") or "umap_hdbscan"),
        "updated_at": str(raw.get("updated_at") or raw.get("generated_at") or ""),
        "point_count": len(points),
        "cluster_count": non_noise_clusters,
        "noise_count": noise_count,
        "clusters": clusters_list,
        "points": points,
    }


def _empty_cluster_map() -> Dict[str, Any]:
    return {
        "status": "empty",
        "source": "none",
        "method": "",
        "updated_at": "",
        "point_count": 0,
        "cluster_count": 0,
        "noise_count": 0,
        "clusters": [],
        "points": [],
    }


def _find_cluster_json(clusters_path: Optional[str | Path], clusters_dir: Optional[str | Path], output_dir: Path) -> Optional[Path]:
    explicit = clusters_path or os.getenv("CLUSTERS_JSON_PATH") or os.getenv("CLUSTER_MAP_PATH")
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None

    search_dirs: List[Path] = []
    if clusters_dir:
        search_dirs.append(Path(clusters_dir))
    env_dir = os.getenv("CLUSTERS_DIR")
    if env_dir and env_dir.strip():
        search_dirs.append(Path(env_dir.strip()))
    search_dirs.extend([output_dir / "clusters", output_dir])

    filenames = (
        "clusters.json",
        "topic_clusters.json",
        "umap_hdbscan.json",
        "cluster_map.json",
        "latest_clusters.json",
    )
    for d in search_dirs:
        if not d.exists():
            continue
        for name in filenames:
            p = d / name
            if p.is_file():
                return p
    return None


def _load_clusters_from_sqlite(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
    if not table_exists(conn, "chunk_clusters"):
        return None
    rows = conn.execute(
        """
        SELECT chunk_id, episode_id, filename, title, section_title,
               x, y, cluster_id, cluster_label, snippet, method, updated_at
        FROM chunk_clusters
        ORDER BY cluster_id ASC, chunk_id ASC
        """
    ).fetchall()
    if not rows:
        return None
    payload = {
        "method": rows[0]["method"] or "umap_hdbscan",
        "updated_at": rows[0]["updated_at"] or "",
        "points": [dict(r) for r in rows],
    }
    return _normalize_cluster_payload(payload, source="sqlite")


def load_cluster_map(
    conn: sqlite3.Connection,
    *,
    clusters_path: Optional[str | Path] = None,
    clusters_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load UMAP/HDBSCAN cluster map from Coder-Cluster JSON or SQLite chunk_clusters."""
    out_dir = resolve_output_dir(output_dir)
    json_file = _find_cluster_json(clusters_path, clusters_dir, out_dir)
    if json_file is not None:
        try:
            raw = json.loads(json_file.read_text(encoding="utf-8"))
            return _normalize_cluster_payload(raw, source=f"json:{json_file.name}")
        except Exception:
            pass

    from_db = _load_clusters_from_sqlite(conn)
    if from_db is not None:
        return from_db

    return _empty_cluster_map()
