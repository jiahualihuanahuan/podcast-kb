#!/usr/bin/env python3
"""
Podcast Knowledge Base & Daily Learning Pipeline.

Flow (ZERO ffmpeg — videos go straight to local Whisper ASR via find | curl):
  1. MP4/MKV/WEBM/MOV (missing .srt) -> transcribe_missing.sh (find | curl Whisper ASR) -> .srt (Layer 1: timestamped backup)
  2. Strip SRT index/timestamps -> <stem>.txt + SQLite full_text (Layer 2: clean plain text)
  3. Local Qwen (Ollama or vLLM OpenAI-compatible) -> structured Markdown summary with
     topic-boundary ## headings and [KEY_DATA] / [STRATEGY] / [QUOTE] tags (Layer 3)
  4. Chunk by topic Markdown sections (500-800 chars, heading + body embedded) -> SQLite chunks
  5. Daily Chinese learning digest (RAW_IN_CONTEXT=false by default), weekly cross-episode
     topic rollup, UMAP + HDBSCAN topic clustering, feedback-weighted ranking, and FastAPI UI.

Commands:
  python3 podcast_kb.py transcribe     # Whisper only (find | curl via transcribe_missing.sh)
  python3 podcast_kb.py summarize      # Qwen structured summaries + plain-text .txt layer
  python3 podcast_kb.py digest         # Ingest summaries into SQLite (topic-section chunk + embed)
  python3 podcast_kb.py process        # Run transcribe -> summarize -> digest in sequence
  python3 podcast_kb.py daily-digest   # Generate ~300-word Chinese daily learning brief
  python3 podcast_kb.py rollup         # Weekly cross-episode topic consensus rollup
  python3 podcast_kb.py cluster        # Run UMAP + HDBSCAN topic clustering
  python3 podcast_kb.py feedback --item-id ID --vote useful|not_useful [--note "..."]
  python3 podcast_kb.py weights        # Show feedback-adjusted interest tag weights
  python3 podcast_kb.py serve          # Start FastAPI web UI & API server
  python3 podcast_kb.py search "query" # Semantic search across topic chunks
  python3 podcast_kb.py watch          # Continuous folder watcher
  python3 podcast_kb.py teach          # Generate a teaching article
  python3 podcast_kb.py map            # Export legacy standalone HTML map
  python3 podcast_kb.py index          # Regenerate INDEX.md
  python3 podcast_kb.py stack --role transcriber|digest|cluster [--once] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from config_loader import load_config
from db import get_connection
from learning_pipeline import (
    chunk_by_topic_sections,
    get_topic_weights,
    record_feedback,
    run_daily_digest,
    run_topic_clustering,
    run_weekly_rollup,
    save_episode_tags,
)
from llm_client import LLMError, generate_text

# ---------------------------------------------------------------------------
# Configuration (loaded from single editable config.yaml + env overrides)
# ---------------------------------------------------------------------------
APP_CONFIG: Dict[str, Any] = load_config()

# Backward-compatible flat CONFIG view
CONFIG: Dict[str, Any] = {
    "media_dir": APP_CONFIG["paths"]["media_dir"],
    "output_dir": APP_CONFIG["paths"]["output_dir"],
    "db_path": APP_CONFIG["paths"]["db_path"],
    "whisper_url": APP_CONFIG["whisper"]["url"],
    "ollama_url": APP_CONFIG["llm"]["base_url"],
    "ollama_model": APP_CONFIG["llm"]["model"],
    "embed_model": APP_CONFIG["embeddings"]["model"],
    "chunk_min_chars": APP_CONFIG["embeddings"]["chunk_min_chars"],
    "chunk_max_chars": APP_CONFIG["embeddings"]["chunk_max_chars"],
    "n_clusters": APP_CONFIG["clustering"]["fallback_n_clusters"],
    "media_exts": APP_CONFIG["whisper"]["media_exts"],
}


def get_db() -> sqlite3.Connection:
    return get_connection(APP_CONFIG["paths"]["db_path"])


def episode_exists(conn: sqlite3.Connection, filename: str) -> bool:
    return conn.execute("SELECT 1 FROM episodes WHERE filename = ?", (filename,)).fetchone() is not None


def save_episode(
    conn: sqlite3.Connection,
    filename: str,
    title: str,
    summary: str,
    full_text: str,
    source_path: str,
    plain_text_path: str = "",
) -> int:
    cur = conn.execute(
        """INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path, plain_text_path)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (filename, title, summary, full_text, datetime.now(timezone.utc).isoformat(), source_path, plain_text_path),
    )
    conn.commit()
    episode_id = int(cur.lastrowid)
    save_episode_tags(conn, episode_id, summary)
    return episode_id


def save_chunks(
    conn: sqlite3.Connection,
    episode_id: int,
    chunks: List[Dict[str, str]],
    embeddings: np.ndarray,
) -> None:
    """Persist topic-boundary chunks (with section_title) and their embeddings."""
    for i, (ch, emb) in enumerate(zip(chunks, embeddings)):
        blob = emb.astype(np.float32).tobytes()
        conn.execute(
            "INSERT INTO chunks (episode_id, chunk_index, section_title, text, embedding) VALUES (?, ?, ?, ?, ?)",
            (episode_id, i, ch.get("section_title", ""), ch["text"], blob),
        )
    conn.commit()


# ---------------------------------------------------------------------------
# Whisper transcription (STRICTLY find | curl — NO ffmpeg anywhere)
# ---------------------------------------------------------------------------
def srt_path_for(media: Path) -> Path:
    return media.with_suffix(".srt")


def needs_transcription(media: Path) -> bool:
    srt = srt_path_for(media)
    return not srt.exists() or srt.stat().st_size == 0


def transcribe_missing_via_shell() -> None:
    """Run the exact find | curl pipeline via transcribe_missing.sh (no ffmpeg)."""
    script = Path(__file__).with_name("transcribe_missing.sh")
    if not script.exists():
        raise FileNotFoundError(f"transcribe_missing.sh not found next to podcast_kb.py: {script}")
    media_dir = APP_CONFIG["paths"]["media_dir"]
    whisper_url = APP_CONFIG["whisper"]["url"]
    print(f"Running {script.name} on {media_dir}")
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **os.environ,
            "PODCAST_MEDIA_DIR": media_dir,
            "WHISPER_URL": whisper_url,
        },
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Transcription script exited with code {result.returncode}")


def transcribe_file(media: Path) -> Optional[Path]:
    """Single-file HTTP fallback for watcher (posts video straight to Whisper, no ffmpeg)."""
    srt = srt_path_for(media)
    if not needs_transcription(media):
        return srt
    print(f"Transcribing (python fallback): {media.name}")
    params = {
        "encode": "true",
        "task": "transcribe",
        "vad_filter": "true",
        "output": "srt",
    }
    try:
        with open(media, "rb") as f:
            r = requests.post(
                APP_CONFIG["whisper"]["url"],
                params=params,
                files={"audio_file": (media.name, f, "application/octet-stream")},
                timeout=3600,
            )
        r.raise_for_status()
        srt.write_bytes(r.content)
        print(f"  Wrote {srt.name}")
        return srt
    except Exception as e:
        print(f"  Whisper failed for {media.name}: {e}")
        if srt.exists() and srt.stat().st_size == 0:
            srt.unlink()
        return None


def unload_whisper() -> None:
    """Run optional unload command so Whisper frees GPU/VRAM before summarization.

    Configure via WHISPER_UNLOAD_CMD env or whisper.unload_cmd in config.yaml.
    Non-fatal: a failure is logged but does not stop the pipeline.
    Examples:
      docker stop whisper-asr
      curl -fsS -X POST http://127.0.0.1:9000/unload
    """
    cmd = (
        os.getenv("WHISPER_UNLOAD_CMD", "").strip()
        or str(APP_CONFIG.get("whisper", {}).get("unload_cmd") or "").strip()
    )
    if not cmd:
        return
    print(f"Unloading Whisper: {cmd}", flush=True)
    try:
        result = subprocess.run(cmd, shell=True, text=True, timeout=60)
        if result.returncode != 0:
            print(f"  Whisper unload exited {result.returncode} (non-fatal)", flush=True)
    except Exception as exc:
        print(f"  Whisper unload failed (non-fatal): {exc}", flush=True)


# ---------------------------------------------------------------------------
# Layer 2: SRT timestamp stripping -> clean plain text (.txt)
# ---------------------------------------------------------------------------
def clean_srt(content: str) -> str:
    """Strip SRT sequence numbers and timestamp lines into clean plain text."""
    lines = content.splitlines()
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r"^\d+$", line):
            continue
        if re.match(r"^\d{2}:\d{2}:\d{2}", line):
            continue
        cleaned.append(line)
    text = " ".join(cleaned)
    return re.sub(r"\s+", " ", text).strip()


def load_srt(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def save_plain_text_layer(srt_path: Path, clean_text: str, output_dir: str | Path) -> Path:
    """
    Save timestamp-stripped plain text (Layer 2) while keeping the original .srt
    (Layer 1) intact. Writes to output_dir/transcripts/<stem>.txt and, when the
    SRT directory is writable, also alongside the SRT as <stem>.txt.
    """
    txt_dir = Path(output_dir) / "transcripts"
    txt_dir.mkdir(parents=True, exist_ok=True)
    archive_txt = txt_dir / f"{srt_path.stem}.txt"
    archive_txt.write_text(clean_text, encoding="utf-8")

    sibling_txt = srt_path.with_suffix(".txt")
    try:
        if srt_path.parent.exists() and os.access(srt_path.parent, os.W_OK):
            sibling_txt.write_text(clean_text, encoding="utf-8")
            return sibling_txt
    except OSError:
        pass
    return archive_txt


# ---------------------------------------------------------------------------
# Layer 3: Structured Qwen Summary + Simultaneous Topic-Boundary Chunking
# ---------------------------------------------------------------------------
SUMMARIZE_SYSTEM = """你是精准的投研知识提取专家。请将输入的播客纯文本整理为结构化 Markdown 文档，同时按主题边界划分小节，以便后续直接按小节切块检索。

严格要求：
1. 使用简短清晰的二级标题（## <主题名>）划分主题边界，每个小节尽量控制在 500-800 字左右（可根据内容增设如 ## 策略机制、## 持仓细节、## 税务与账户影响 等主题小节）。
2. 必须包含以下五个核心部分（二级标题）：
   - ## 核心观点
   - ## 关键数据（单独列出所有具体数字、收益率、费用率、年份、阈值、估值倍数）
   - ## 提到的具体产品与策略（列出 ETF 代码、covered call、REITs、期权或组合策略名及机制）
   - ## 嘉宾观点与身份标记（明确标注发言人身份，如“该组合经理说……”、“主持人指出……”）
   - ## 值得跟进的问题（列出 2-4 个可继续研究或核验的问题）
3. 在重要条目行首使用内联标签（不要遗漏）：
   - 关键数字/统计/比率行标注 [KEY_DATA]
   - 具体产品/ETF/策略机制行标注 [STRATEGY]
   - 高信号原话或嘉宾核心表述行标注 [QUOTE]
4. 去除口水话、寒暄和重复内容；严禁编造原文没有的数字或观点。
5. 第一行输出一级标题：# <简明描述性标题>
"""


def llm_generate(prompt: str, system: str = "", temperature: float = 0.25) -> str:
    return generate_text(APP_CONFIG["llm"], prompt=prompt, system=system, temperature=temperature)


def summarize_transcript(text: str, filename: str) -> Tuple[str, str]:
    """
    Generate structured Markdown summary with topic-boundary ## headings and
    [KEY_DATA]/[STRATEGY]/[QUOTE] tags in a single pass (old fixed-size chunking removed).
    """
    prompt = f"来源文件: {filename}\n\n以下是去除了时间戳的完整播客文本，请按要求输出结构化摘要：\n\n{text}"
    try:
        result = llm_generate(prompt, system=SUMMARIZE_SYSTEM, temperature=0.2)
    except LLMError as exc:
        print(f"[LLM error] {exc}")
        result = ""

    if not result:
        # Do NOT write a placeholder summary: a placeholder .md would be treated as
        # "done" and never retried. Returning an empty summary lets the next pass retry.
        print(f"  Summary generation failed for {filename}; will retry on the next pass.")
        return "", ""
    title_match = re.search(r"^#\s+(.+)$", result, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else Path(filename).stem
    return title, result


# ---------------------------------------------------------------------------
# Embeddings & Topic-Boundary Chunking
# ---------------------------------------------------------------------------
_embed_model: Any = None


def get_embedder():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        model_name = APP_CONFIG["embeddings"]["model"]
        print(f"Loading embedding model: {model_name}")
        device = "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") is not None else "cpu"
        _embed_model = SentenceTransformer(model_name, device=device)
    return _embed_model


def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    return np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def chunk_episode_summary(summary_md: str) -> List[Dict[str, str]]:
    """Chunk structured Markdown summary by ## topic boundaries (500-800 chars)."""
    return chunk_by_topic_sections(
        summary_md,
        min_chars=APP_CONFIG["embeddings"]["chunk_min_chars"],
        max_chars=APP_CONFIG["embeddings"]["chunk_max_chars"],
    )


# ---------------------------------------------------------------------------
# Process one SRT (3-layer output: .srt + .txt + structured .md + SQLite)
# ---------------------------------------------------------------------------
def process_srt(path: Path, conn: sqlite3.Connection) -> bool:
    filename = path.name
    if episode_exists(conn, filename):
        return False

    print(f"Processing SRT: {filename}")
    raw = load_srt(path)
    clean = clean_srt(raw)
    if len(clean) < 200:
        print("  Too short, skipping")
        return False

    out_dir = Path(APP_CONFIG["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Layer 2: save timestamp-stripped plain text
    txt_path = save_plain_text_layer(path, clean, out_dir)

    # Layer 3: structured Markdown summary
    title, summary_md = summarize_transcript(clean, filename)
    if not summary_md:
        return False
    md_path = out_dir / f"{path.stem}.md"
    md_path.write_text(summary_md + "\n", encoding="utf-8")

    episode_id = save_episode(conn, filename, title, summary_md, clean, str(path), str(txt_path))
    chunks = chunk_episode_summary(summary_md)
    if chunks:
        embeddings = embed_texts([c["text"] for c in chunks])
        save_chunks(conn, episode_id, chunks, embeddings)
        print(f"  Saved {len(chunks)} topic-boundary chunks")

    update_index(conn)
    return True


def update_index(conn: sqlite3.Connection) -> None:
    out_dir = Path(APP_CONFIG["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = conn.execute("SELECT title, processed_at, filename FROM episodes ORDER BY processed_at DESC").fetchall()
    lines = ["# Podcast Knowledge Base Index\n", f"Generated: {datetime.now(timezone.utc).isoformat()}\n"]
    for r in rows:
        lines.append(f"- **{r['title']}** ({(r['processed_at'] or '')[:10]}) — {r['filename']}")
    (out_dir / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage commands
# ---------------------------------------------------------------------------
class StageError(RuntimeError):
    """Raised when a pipeline stage cannot complete (missing input, failed dependency)."""


def transcribe_only() -> None:
    """Whisper only: create missing SRTs using the exact find | curl pipeline (no ffmpeg)."""
    root = Path(APP_CONFIG["paths"]["media_dir"])
    if not root.is_dir():
        raise StageError(f"Media directory not found: {root} (set PODCAST_MEDIA_DIR)")
    transcribe_missing_via_shell()
    print("Transcription pass complete.")
    unload_whisper()  # free VRAM before summarization


def summarize_only() -> None:
    """Strip SRT timestamps to .txt (Layer 2) and generate structured Markdown summaries (Layer 3)."""
    root = Path(APP_CONFIG["paths"]["media_dir"])
    if not root.is_dir():
        raise StageError(f"Media directory not found: {root} (set PODCAST_MEDIA_DIR)")
    out = Path(APP_CONFIG["paths"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    failed = 0
    for srt in sorted(root.rglob("*.srt")):
        md = out / f"{srt.stem}.md"
        if md.exists():
            continue
        print(f"Summarizing: {srt.name}")
        raw = load_srt(srt)
        clean = clean_srt(raw)
        if len(clean) < 200:
            continue
        # Layer 2 is written even if the LLM is down, so the plain text is never lost.
        save_plain_text_layer(srt, clean, out)
        _, summary_md = summarize_transcript(clean, srt.name)
        if not summary_md:
            failed += 1
            continue
        md.write_text(summary_md + "\n", encoding="utf-8")
        count += 1
    print(f"Summarized {count} new episode(s); {failed} failed.")
    if failed:
        raise StageError(f"{failed} summary(ies) failed to generate; they will be retried on the next pass.")


def digest_only() -> None:
    """Ingest existing structured Markdown summaries + plain-text .txt into SQLite."""
    conn = get_db()
    out = Path(APP_CONFIG["paths"]["output_dir"])
    txt_dir = out / "transcripts"
    count = 0
    for md in sorted(out.glob("*.md")):
        if md.name.startswith("teach_") or md.name == "INDEX.md":
            continue
        filename = md.stem + ".srt"
        if episode_exists(conn, filename):
            continue
        text = md.read_text(encoding="utf-8")
        # Support legacy .md files that embedded Full Cleaned Transcript as well as clean Layer-3 .md
        parts = text.split("## Full Cleaned Transcript", 1)
        summary = parts[0].strip()
        txt_file = txt_dir / f"{md.stem}.txt"
        if txt_file.exists():
            clean = txt_file.read_text(encoding="utf-8")
            txt_path_str = str(txt_file)
        else:
            clean = parts[1].strip() if len(parts) > 1 else ""
            txt_path_str = ""
        title_match = re.search(r"^#\s+(.+)$", summary, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else md.stem
        episode_id = save_episode(conn, filename, title, summary, clean, str(md), txt_path_str)
        chunks = chunk_episode_summary(summary)
        if chunks:
            embeddings = embed_texts([c["text"] for c in chunks])
            save_chunks(conn, episode_id, chunks, embeddings)
            print(f"Ingested: {md.name} ({len(chunks)} topic chunks)")
            count += 1
    update_index(conn)
    conn.close()
    print(f"Ingested {count} new episode(s) into the knowledge base.")


def process_all() -> None:
    """transcribe -> summarize -> ingest. Later stages still run if an earlier stage
    fails (existing SRTs can still be summarized), then the failure is re-raised."""
    errors: List[str] = []
    for name, stage in (("transcribe", transcribe_only), ("summarize", summarize_only), ("ingest", digest_only)):
        try:
            stage()
        except (StageError, RuntimeError, FileNotFoundError) as exc:
            print(f"[stage {name}] ERROR: {exc}")
            errors.append(f"{name}: {exc}")
    if errors:
        raise StageError("; ".join(errors))


# ---------------------------------------------------------------------------
# Search & Teach
# ---------------------------------------------------------------------------
def search(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    conn = get_db()
    q_emb = embed_texts([query])[0]
    rows = conn.execute(
        """
        SELECT c.section_title, c.text, c.embedding, e.title, e.filename
        FROM chunks c JOIN episodes e ON c.episode_id = e.id
        WHERE c.embedding IS NOT NULL
        """
    ).fetchall()
    conn.close()
    if not rows:
        return []

    results = []
    for r in rows:
        emb = np.frombuffer(r["embedding"], dtype=np.float32)
        sim = float(np.dot(q_emb, emb))
        results.append({
            "score": sim,
            "title": r["title"],
            "section_title": r["section_title"] or "",
            "filename": r["filename"],
            "text": r["text"][:500] + ("..." if len(r["text"]) > 500 else ""),
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


TEACH_SYSTEM = """You are a clear teacher. Given short structured excerpts from the user's personal podcast library, write a concise 300-500 word article connecting concepts and ending with 1-2 practical takeaways."""


def teach_me(n_chunks: int = 6) -> str:
    conn = get_db()
    rows = conn.execute(
        """
        SELECT c.section_title, c.text, e.title FROM chunks c
        JOIN episodes e ON c.episode_id = e.id
        ORDER BY RANDOM() LIMIT ?
        """,
        (n_chunks,),
    ).fetchall()
    conn.close()
    if not rows:
        return "No content in the knowledge base yet."
    excerpts = "\n\n---\n\n".join(
        f"**From: {r['title']} ({r['section_title']})**\n{r['text'][:800]}" for r in rows
    )
    article = llm_generate(f"Excerpts:\n\n{excerpts}\n\nWrite the teaching article.", system=TEACH_SYSTEM, temperature=0.5)
    out = Path(APP_CONFIG["paths"]["output_dir"]) / f"teach_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(article, encoding="utf-8")
    print(f"Saved: {out}")
    return article


def watch() -> None:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    class MediaHandler(FileSystemEventHandler):
        def on_created(self, event):
            if event.is_directory:
                return
            path = Path(event.src_path)
            time.sleep(2)
            conn = get_db()
            try:
                if path.suffix.lower() in APP_CONFIG["whisper"]["media_exts"] and needs_transcription(path):
                    srt = transcribe_file(path)
                    if srt:
                        process_srt(srt, conn)
                elif path.suffix.lower() == ".srt":
                    process_srt(path, conn)
            finally:
                conn.close()

    root = Path(APP_CONFIG["paths"]["media_dir"])
    root.mkdir(parents=True, exist_ok=True)
    print(f"Watching {root} for new media/SRT files... (Ctrl+C to stop)")
    observer = Observer()
    observer.schedule(MediaHandler(), str(root), recursive=True)
    observer.start()
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()



# ---------------------------------------------------------------------------
# Docker Compose stack roles (one long-running process per compose service)
# ---------------------------------------------------------------------------
# Each role runs its job once at start when configured, then on its cron schedule
# (America/Toronto by default), so `docker compose up` needs no manual scripts.
#   transcriber : transcribe_missing.sh (find | curl) -> summarize -> ingest
#   digest      : daily Chinese learning digest (existing pipeline implementation)
#   cluster     : UMAP/HDBSCAN cluster refresh + weekly rollup (existing implementation)
# Environment (all optional):
#   TRANSCRIBE_CRON            default: INGEST_CRON if set, else "20 * * * *"
#   TRANSCRIBE_RUN_ON_START    default true
#   DIGEST_RUN_ON_START        default false
#   CLUSTER_RUN_ON_START       default false

STACK_ROLES = ("transcriber", "digest", "cluster")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise StageError(f"Invalid {name} value: {raw!r}. Expected true or false.")


def _run_job_safely(name: str, fn) -> bool:
    """Run one scheduled job; log failures and keep the service alive for the next run."""
    started = datetime.now(timezone.utc).isoformat()
    print(f"[{started}] job {name}: start", flush=True)
    try:
        fn()
    except Exception as exc:  # keep the long-running service alive; surface the error
        print(f"[{datetime.now(timezone.utc).isoformat()}] job {name}: ERROR: {exc}", flush=True)
        return False
    print(f"[{datetime.now(timezone.utc).isoformat()}] job {name}: done", flush=True)
    return True


def stack_jobs(role: str) -> List[Tuple[str, str, Any]]:
    """Return [(job_id, cron_expr, callable)] for a compose stack role."""
    from learning_pipeline import run_daily_digest, run_topic_clustering, run_weekly_rollup

    if role not in STACK_ROLES:
        raise StageError(f"Unknown stack role {role!r}. Expected one of: {', '.join(STACK_ROLES)}")
    cfg = load_config()
    sched = cfg["schedule"]
    if role == "transcriber":
        cron = (os.getenv("TRANSCRIBE_CRON") or "").strip() or sched.get("ingest_cron") or "20 * * * *"
        return [("transcribe_summarize_ingest", cron, process_all)]
    if role == "digest":
        return [("daily_digest", sched["daily_digest_cron"], lambda: run_daily_digest(load_config()))]
    return [
        ("cluster_refresh", sched["cluster_refresh_cron"], lambda: run_topic_clustering(load_config())),
        ("weekly_rollup", sched["weekly_rollup_cron"], lambda: run_weekly_rollup(load_config())),
    ]


def run_stack_role(role: str, once: bool = False, dry_run: bool = False) -> int:
    """Entry point used by docker-compose.yml for the transcriber/digest/cluster services."""
    from zoneinfo import ZoneInfo

    cfg = load_config()
    jobs = stack_jobs(role)
    tz = ZoneInfo(cfg["schedule"]["timezone"])

    if once:
        ok = all([_run_job_safely(job_id, fn) for job_id, _, fn in jobs])
        return 0 if ok else 1

    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BlockingScheduler(timezone=tz)
    for job_id, cron, fn in jobs:
        try:
            trigger = CronTrigger.from_crontab(cron, timezone=tz)
        except ValueError as exc:
            raise StageError(f"Invalid cron expression for job {job_id}: {cron!r} ({exc})") from exc
        scheduler.add_job(
            _run_job_safely,
            trigger,
            args=[job_id, fn],
            id=job_id,
            misfire_grace_time=3600,
            coalesce=True,
            max_instances=1,
        )
        print(f"role={role} job={job_id} cron='{cron}' tz={tz}", flush=True)

    run_on_start = {
        "transcriber": _env_bool("TRANSCRIBE_RUN_ON_START", True),
        "digest": _env_bool("DIGEST_RUN_ON_START", False),
        "cluster": _env_bool("CLUSTER_RUN_ON_START", False),
    }[role]

    if dry_run:
        print(f"role={role} run_on_start={run_on_start} (dry run)", flush=True)
        return 0

    if run_on_start:
        for job_id, _, fn in jobs:
            _run_job_safely(job_id, fn)

    print(f"role={role}: scheduler started", flush=True)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass
    return 0

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Local Podcast Knowledge Base & Daily Learning Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("transcribe", help="Whisper only: create missing SRTs via find | curl (no ffmpeg)")
    sub.add_parser("summarize", help="Qwen only: strip SRT -> .txt + structured Markdown summaries")
    sub.add_parser("digest", help="Ingest existing Markdown summaries into SQLite (topic-section chunk + embed)")
    sub.add_parser("process", help="Run transcribe -> summarize -> digest in sequence")
    sub.add_parser("daily-digest", help="Generate daily ~300-word Chinese learning digest")
    sub.add_parser("rollup", help="Generate weekly cross-episode topic consensus rollup")
    sub.add_parser("cluster", help="Run UMAP + HDBSCAN topic clustering over chunk embeddings")

    p_fb = sub.add_parser("feedback", help="Record useful/not_useful feedback on a digest item")
    p_fb.add_argument("--item-id", type=int, required=True, help="digest_items.id")
    p_fb.add_argument("--vote", choices=["useful", "not_useful"], required=True)
    p_fb.add_argument("--note", default="", help="Optional feedback note")
    p_fb.add_argument("--topic", default=None, help="Optional explicit topic_id override")

    sub.add_parser("weights", help="Show current feedback-adjusted interest tag weights")
    sub.add_parser("serve", help="Start FastAPI web UI & API server")
    sub.add_parser("watch", help="Continuously watch media folder")

    p_search = sub.add_parser("search", help="Semantic search")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=8)

    sub.add_parser("teach", help="Generate a teaching article")
    sub.add_parser("map", help="Run topic clustering and print summary JSON")
    sub.add_parser("index", help="Regenerate INDEX.md")

    p_stack = sub.add_parser("stack", help="Run a Docker Compose service role (transcriber | digest | cluster)")
    p_stack.add_argument("--role", choices=list(STACK_ROLES), required=True)
    p_stack.add_argument("--once", action="store_true", help="Run the role's job(s) once and exit")
    p_stack.add_argument("--dry-run", action="store_true", help="Validate schedule and print jobs, then exit")

    args = parser.parse_args()

    if args.cmd == "transcribe":
        transcribe_only()
    elif args.cmd == "summarize":
        summarize_only()
    elif args.cmd == "digest":
        digest_only()
    elif args.cmd == "process":
        process_all()
    elif args.cmd == "daily-digest":
        res = run_daily_digest(APP_CONFIG)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "rollup":
        res = run_weekly_rollup(APP_CONFIG)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd in ("cluster", "map"):
        res = run_topic_clustering(APP_CONFIG)
        print(json.dumps({k: v for k, v in res.items() if k != "points"}, ensure_ascii=False, indent=2))
    elif args.cmd == "feedback":
        conn = get_db()
        try:
            res = record_feedback(conn, APP_CONFIG, args.item_id, args.vote, note=args.note, topic_id=args.topic)
            print(json.dumps(res, ensure_ascii=False, indent=2))
        finally:
            conn.close()
    elif args.cmd == "weights":
        conn = get_db()
        try:
            print(json.dumps(get_topic_weights(conn, APP_CONFIG), ensure_ascii=False, indent=2))
        finally:
            conn.close()
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("web:app", host=APP_CONFIG["server"]["host"], port=APP_CONFIG["server"]["port"])
    elif args.cmd == "watch":
        watch()
    elif args.cmd == "search":
        results = search(args.query, args.k)
        if not results:
            print("No results.")
        for i, r in enumerate(results, 1):
            sec = f" [{r['section_title']}]" if r["section_title"] else ""
            print(f"\n[{i}] {r['score']:.3f} — {r['title']}{sec} ({r['filename']})")
            print(r["text"])
            print("-" * 60)
    elif args.cmd == "teach":
        print(teach_me())
    elif args.cmd == "index":
        conn = get_db()
        update_index(conn)
        conn.close()
        print("INDEX.md updated.")
    elif args.cmd == "stack":
        return run_stack_role(args.role, once=args.once, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except StageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

