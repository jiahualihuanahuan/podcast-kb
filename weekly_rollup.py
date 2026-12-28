#!/usr/bin/env python3
"""
Weekly cross-episode topic consensus rollup for podcast-kb.

Aggregates headed topic chunks belonging to the same discovered topic cluster
(from chunk_clusters) across multiple episodes over the past N days (default 7),
synthesizes a structured Chinese consensus summary via the configured LLM
(with an automatic extractive fallback when offline), persists results to
SQLite topic_rollups (aligned with web.py /api/rollups), and exports both
Markdown and JSON reports.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

from config_loader import load_config
from db import get_connection
from llm_client import LLMError, generate_text


LLMGenerateFn = Callable[[Dict[str, Any], str, str, Optional[float]], str]

CLUSTER_ROLLUP_SYSTEM = """你是专业中文投资与技术学习播客研究编辑。
你会收到同一个主题聚类（Topic Cluster）下、来自多期不同播客节目的主题切片（带小节标题与核心内容）。
请严格输出一个合法 JSON 对象，不要输出任何额外说明或 Markdown 代码块：
{
  "consensus_summary": "150-260字简体中文，总结多期节目在该主题上的核心共识、反复出现的数据/策略，并明确标注来源文件名",
  "key_takeaways": ["3-5条简明中文要点，每条不超过50字"],
  "disagreements": "80-150字简体中文，指出不同节目间的分歧、适用前提差异或风险提示；若无明显分歧则说明共同前提"
}
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def local_week_label(tz_name: str = "America/Toronto") -> str:
    iso = datetime.now(ZoneInfo(tz_name)).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _resolve_llm_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Allow OLLAMA_BASE_URL to act as an alias for LLM_BASE_URL when configured."""
    llm_cfg = dict(cfg.get("llm", {}))
    if os.environ.get("OLLAMA_BASE_URL") and not os.environ.get("LLM_BASE_URL"):
        llm_cfg["base_url"] = os.environ["OLLAMA_BASE_URL"].strip()
    return llm_cfg


def _extractive_chinese_rollup(
    topic_label: str,
    episode_groups: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic Chinese extractive consensus summary used when LLM is unavailable."""
    ep_list = list(episode_groups.values())
    filenames = [ep["filename"] for ep in ep_list]
    sections: List[str] = []
    takeaways: List[str] = []

    for ep in ep_list[:6]:
        for ch in ep["chunks"][:2]:
            sec = (ch.get("section_title") or "").strip()
            snippet = (ch.get("text") or "").replace("\n", " ").strip()
            first_sent = re.split(r"[。！？.!?]", snippet)[0].strip()[:90]
            if sec and sec not in sections:
                sections.append(sec)
            if first_sent:
                prefix = f"[{ep['filename']}] "
                label = f"{sec}：{first_sent}" if sec else first_sent
                takeaways.append(prefix + label)

    if not takeaways:
        takeaways = [f"参考节目：{fn}" for fn in filenames[:5]]

    sec_text = "、".join(sections[:4]) if sections else topic_label
    consensus = (
        f"本周围绕「{topic_label}」共聚合 {len(ep_list)} 期节目"
        f"（{', '.join(filenames[:6])}），核心讨论集中在 {sec_text}。"
        "多期节目共同关注该主题下的实践框架与关键权衡，建议结合以下来源切片进一步复盘。"
    )
    disagreements = (
        "离线抽取模式未检测到显式模型对比；不同节目的切入角度与适用前提可能存在差异，"
        "请结合具体来源小节核对上下文。"
    )
    return {
        "consensus_summary": consensus,
        "key_takeaways": takeaways[:5],
        "disagreements": disagreements,
    }


def _parse_llm_rollup(raw_resp: str) -> Dict[str, Any]:
    cleaned = _strip_json_fences(raw_resp)
    try:
        parsed = json.loads(cleaned)
        consensus = str(parsed.get("consensus_summary") or "").strip()
        disagreements = str(parsed.get("disagreements") or "").strip()
        raw_kt = parsed.get("key_takeaways") or []
        if isinstance(raw_kt, list):
            takeaways = [str(x).strip() for x in raw_kt if str(x).strip()]
        else:
            takeaways = []
        return {
            "consensus_summary": consensus,
            "key_takeaways": takeaways,
            "disagreements": disagreements,
        }
    except Exception:
        return {
            "consensus_summary": cleaned,
            "key_takeaways": [],
            "disagreements": "",
        }


def _build_cluster_prompt(
    week_label: str,
    topic_label: str,
    episode_groups: Dict[int, Dict[str, Any]],
    max_episodes: int = 8,
    max_chunks_per_episode: int = 3,
    max_chunk_chars: int = 650,
) -> str:
    blocks: List[str] = []
    for ep in list(episode_groups.values())[:max_episodes]:
        lines = [f"### 节目: {ep['title']} ({ep['filename']})"]
        for ch in ep["chunks"][:max_chunks_per_episode]:
            sec = ch.get("section_title") or "未命名小节"
            body = (ch.get("text") or "").strip()[:max_chunk_chars]
            lines.append(f"- 小节「{sec}」(chunk #{ch['chunk_id']}): {body}")
        blocks.append("\n".join(lines))
    return (
        f"周次: {week_label}\n"
        f"主题聚类: {topic_label}\n"
        f"涉及节目数: {len(episode_groups)}\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def run_weekly_cluster_rollup(
    cfg: Dict[str, Any],
    conn: Optional[sqlite3.Connection] = None,
    llm_fn: Optional[LLMGenerateFn] = generate_text,
    days: int = 7,
    min_episodes: Optional[int] = None,
    week_label: Optional[str] = None,
    include_noise: bool = False,
    offline_fallback: bool = False,
    allow_fallback: bool = True,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Aggregate cross-episode consensus per discovered topic cluster over the past N days.

    Persists into SQLite topic_rollups (topic_id = "cluster_<id>") and exports
    Markdown + JSON reports under <output_dir>/rollups/.
    """
    own_conn = conn is None
    if conn is None:
        conn = get_connection(cfg["paths"]["db_path"])

    try:
        tz_name = cfg.get("schedule", {}).get("timezone", "America/Toronto")
        wk = week_label or local_week_label(tz_name)
        min_eps = int(
            min_episodes
            if min_episodes is not None
            else cfg.get("rollup", {}).get("min_episodes_per_topic", 2)
        )

        params: List[Any] = []
        where_clauses: List[str] = []
        if not include_noise:
            where_clauses.append("cc.cluster_id >= 0")
        if days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
            where_clauses.append("(e.processed_at IS NULL OR e.processed_at = '' OR e.processed_at >= ?)")
            params.append(cutoff)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        rows = conn.execute(
            f"""
            SELECT cc.chunk_id, cc.episode_id, cc.filename, cc.title,
                   cc.section_title, cc.cluster_id, cc.cluster_label,
                   c.text AS chunk_text, e.processed_at
            FROM chunk_clusters cc
            JOIN chunks c ON c.id = cc.chunk_id
            JOIN episodes e ON e.id = cc.episode_id
            {where_sql}
            ORDER BY cc.cluster_id ASC, e.processed_at DESC, cc.chunk_id ASC
            """,
            params,
        ).fetchall()

        if not rows:
            return {
                "status": "no_clustered_chunks",
                "week_label": wk,
                "days": days,
                "rollups": [],
                "markdown_path": "",
                "json_path": "",
            }

        clusters_grouped: Dict[int, Dict[str, Any]] = {}
        for r in rows:
            cid = int(r["cluster_id"])
            if cid not in clusters_grouped:
                clusters_grouped[cid] = {
                    "cluster_id": cid,
                    "cluster_label": r["cluster_label"],
                    "episodes": {},
                }
            ep_id = int(r["episode_id"])
            ep_map = clusters_grouped[cid]["episodes"]
            if ep_id not in ep_map:
                ep_map[ep_id] = {
                    "episode_id": ep_id,
                    "filename": r["filename"],
                    "title": r["title"] or r["filename"],
                    "processed_at": r["processed_at"] or "",
                    "chunks": [],
                }
            ep_map[ep_id]["chunks"].append({
                "chunk_id": int(r["chunk_id"]),
                "section_title": r["section_title"] or "",
                "text": r["chunk_text"] or "",
            })

        llm_cfg = _resolve_llm_cfg(cfg)
        now = utc_now_iso()
        saved_rollups: List[Dict[str, Any]] = []

        for cid in sorted(clusters_grouped.keys()):
            cinfo = clusters_grouped[cid]
            ep_groups = cinfo["episodes"]
            if len(ep_groups) < min_eps:
                continue

            topic_id = f"cluster_{cid}"
            topic_label = cinfo["cluster_label"]
            model_used = str(llm_cfg.get("model", ""))
            used_fallback = False

            if offline_fallback or llm_fn is None:
                parsed = _extractive_chinese_rollup(topic_label, ep_groups)
                model_used = "extractive_fallback"
                used_fallback = True
            else:
                prompt = _build_cluster_prompt(wk, topic_label, ep_groups)
                try:
                    raw_resp = llm_fn(llm_cfg, prompt, CLUSTER_ROLLUP_SYSTEM, 0.25)
                    parsed = _parse_llm_rollup(raw_resp)
                    if not parsed["consensus_summary"]:
                        raise LLMError(f"Empty rollup response for cluster {cid}")
                except Exception:
                    if not allow_fallback:
                        raise
                    parsed = _extractive_chinese_rollup(topic_label, ep_groups)
                    model_used = "extractive_fallback"
                    used_fallback = True

            source_files = [ep["filename"] for ep in ep_groups.values()]
            chunk_refs = [
                {
                    "chunk_id": ch["chunk_id"],
                    "episode_id": ep["episode_id"],
                    "filename": ep["filename"],
                    "title": ep["title"],
                    "section_title": ch["section_title"],
                }
                for ep in ep_groups.values()
                for ch in ep["chunks"]
            ]

            consensus_for_db = parsed["consensus_summary"]
            if parsed["key_takeaways"]:
                bullets = "\n".join(f"- {kt}" for kt in parsed["key_takeaways"])
                consensus_for_db = f"{consensus_for_db}\n\n关键要点：\n{bullets}"

            conn.execute(
                "DELETE FROM topic_rollups WHERE week_label = ? AND topic_id = ?",
                (wk, topic_id),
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
                    topic_id,
                    topic_label,
                    len(ep_groups),
                    json.dumps(source_files, ensure_ascii=False),
                    consensus_for_db,
                    parsed["disagreements"],
                    now,
                    model_used,
                ),
            )
            saved_rollups.append({
                "id": int(cur.lastrowid),
                "week_label": wk,
                "cluster_id": cid,
                "topic_id": topic_id,
                "topic_label": topic_label,
                "episode_count": len(ep_groups),
                "source_filenames": source_files,
                "consensus_summary": parsed["consensus_summary"],
                "key_takeaways": parsed["key_takeaways"],
                "disagreements": parsed["disagreements"],
                "chunk_refs": chunk_refs,
                "created_at": now,
                "model_used": model_used,
                "used_fallback": used_fallback,
            })

        conn.commit()

        md_path_str = ""
        json_path_str = ""
        if saved_rollups:
            base_out = Path(output_dir or cfg["paths"]["output_dir"]) / "rollups"
            base_out.mkdir(parents=True, exist_ok=True)
            md_path = base_out / f"weekly_cluster_rollup_{wk}.md"
            json_path = base_out / f"weekly_cluster_rollup_{wk}.json"

            md_lines = [
                f"# 每周跨集主题聚类共识汇总 — {wk}",
                "",
                f"- 统计窗口：最近 {days} 天",
                f"- 覆盖主题聚类数：{len(saved_rollups)}",
                f"- 生成时间（UTC）：{now}",
                "",
            ]
            for r in saved_rollups:
                md_lines.append(f"## {r['topic_label']} (`{r['topic_id']}` · {r['episode_count']} 期节目)")
                md_lines.append("")
                md_lines.append(f"**来源节目**：{', '.join(r['source_filenames'])}")
                md_lines.append("")
                md_lines.append(f"**多集共识**：{r['consensus_summary']}")
                md_lines.append("")
                if r["key_takeaways"]:
                    md_lines.append("**关键要点**：")
                    for kt in r["key_takeaways"]:
                        md_lines.append(f"- {kt}")
                    md_lines.append("")
                if r["disagreements"]:
                    md_lines.append(f"**分歧与前提**：{r['disagreements']}")
                    md_lines.append("")
                md_lines.append("**关联切片**：")
                for ref in r["chunk_refs"][:12]:
                    sec = ref["section_title"] or "未命名小节"
                    md_lines.append(f"- `{ref['filename']}` · {sec} (chunk #{ref['chunk_id']})")
                md_lines.append("")

            md_path.write_text("\n".join(md_lines), encoding="utf-8")
            json_payload = {
                "status": "ok",
                "week_label": wk,
                "days": days,
                "created_at": now,
                "rollup_count": len(saved_rollups),
                "rollups": saved_rollups,
            }
            json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            md_path_str = str(md_path)
            json_path_str = str(json_path)

        return {
            "status": "ok" if saved_rollups else "insufficient_episodes_per_cluster",
            "week_label": wk,
            "days": days,
            "rollups": saved_rollups,
            "markdown_path": md_path_str,
            "json_path": json_path_str,
        }
    finally:
        if own_conn:
            conn.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run weekly cross-episode topic consensus rollup over discovered clusters."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--db", default=None, help="Override SQLite database path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument(
        "--days",
        type=int,
        default=int(os.environ.get("ROLLUP_LOOKBACK_DAYS", "7")),
        help="Lookback window in days (default: 7)",
    )
    parser.add_argument("--min-episodes", type=int, default=None, help="Minimum distinct episodes per cluster")
    parser.add_argument("--week", default=None, help="Override ISO week label (e.g. 2026-W52)")
    parser.add_argument("--include-noise", action="store_true", help="Include HDBSCAN noise cluster (-1)")
    parser.add_argument("--offline-fallback", action="store_true", help="Use extractive Chinese fallback without LLM")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.db:
        cfg["paths"]["db_path"] = args.db

    res = run_weekly_cluster_rollup(
        cfg,
        days=args.days,
        min_episodes=args.min_episodes,
        week_label=args.week,
        include_noise=args.include_noise,
        offline_fallback=args.offline_fallback,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": res["status"],
                "week_label": res["week_label"],
                "days": res["days"],
                "rollup_count": len(res["rollups"]),
                "markdown_path": res["markdown_path"],
                "json_path": res["json_path"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
