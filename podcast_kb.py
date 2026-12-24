#!/usr/bin/env python3
"""
Podcast Knowledge Base
End-to-end local pipeline for media in /mnt/data/docker/jellyfin/videos

Flow:
  MP4/MKV/WEBM/MOV (no .srt) → local Whisper ASR (curl) → clean transcript
  → Ollama/Qwen summary → chunk + embed → SQLite knowledge base

Commands:
  python podcast_kb.py process     # one-shot: transcribe missing + process new SRTs
  python podcast_kb.py watch       # continuous folder watch
  python podcast_kb.py search "query"
  python podcast_kb.py teach
  python podcast_kb.py map
  python podcast_kb.py index
"""

import argparse
import json
import os
import re
import sqlite3
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "media_dir": os.getenv("PODCAST_MEDIA_DIR", "/mnt/data/docker/jellyfin/videos"),
    "output_dir": os.getenv("PODCAST_OUTPUT_DIR", str(Path.home() / "podcast-kb" / "kb_output")),
    "db_path": os.getenv("PODCAST_DB", str(Path.home() / "podcast-kb" / "kb_output" / "podcast_kb.sqlite")),
    "whisper_url": os.getenv("WHISPER_URL", "http://127.0.0.1:9000/asr"),
    "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "ollama_model": os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
    "embed_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
    "chunk_size": int(os.getenv("CHUNK_SIZE", "700")),
    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "100")),
    "n_clusters": int(os.getenv("N_CLUSTERS", "12")),
    "media_exts": (".mp4", ".mkv", ".webm", ".mov"),
}

Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
Path(CONFIG["db_path"]).parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(CONFIG["db_path"])
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE,
            title TEXT,
            summary TEXT,
            full_text TEXT,
            processed_at TEXT,
            source_path TEXT
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_id INTEGER,
            chunk_index INTEGER,
            text TEXT,
            embedding BLOB,
            FOREIGN KEY (episode_id) REFERENCES episodes(id)
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_episode ON chunks(episode_id);
    """)
    return conn

def episode_exists(conn: sqlite3.Connection, filename: str) -> bool:
    return conn.execute("SELECT 1 FROM episodes WHERE filename = ?", (filename,)).fetchone() is not None

def save_episode(conn: sqlite3.Connection, filename: str, title: str, summary: str, full_text: str, source_path: str) -> int:
    cur = conn.execute(
        """INSERT INTO episodes (filename, title, summary, full_text, processed_at, source_path)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (filename, title, summary, full_text, datetime.utcnow().isoformat(), source_path),
    )
    conn.commit()
    return cur.lastrowid

def save_chunks(conn: sqlite3.Connection, episode_id: int, chunks: List[str], embeddings: np.ndarray):
    for i, (text, emb) in enumerate(zip(chunks, embeddings)):
        blob = emb.astype(np.float32).tobytes()
        conn.execute(
            "INSERT INTO chunks (episode_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
            (episode_id, i, text, blob),
        )
    conn.commit()

# ---------------------------------------------------------------------------
# Whisper transcription
# ---------------------------------------------------------------------------
def srt_path_for(media: Path) -> Path:
    return media.with_suffix(".srt")

def needs_transcription(media: Path) -> bool:
    srt = srt_path_for(media)
    return not srt.exists() or srt.stat().st_size == 0

def transcribe_missing_via_shell() -> None:
    """Run the exact find | curl pipeline used by the existing Whisper job.

    Delegates to transcribe_missing.sh which implements:
      find ... -type f ( -iname *.mp4 -o *.mkv -o *.webm -o *.mov ) -print0 |
      while ...; do [ -s "$s" ] && continue; curl ... -o "$s.tmp" && mv || rm
    """
    script = Path(__file__).with_name("transcribe_missing.sh")
    if not script.exists():
        print(f"transcribe_missing.sh not found next to podcast_kb.py: {script}")
        return
    media_dir = CONFIG["media_dir"]
    whisper_url = CONFIG["whisper_url"]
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
        print(f"Transcription script exited with code {result.returncode}")


def transcribe_file(media: Path) -> Optional[Path]:
    """Single-file fallback (kept for compatibility). Prefer transcribe_missing_via_shell()."""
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
                CONFIG["whisper_url"],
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

def find_media_needing_srt(root: Path) -> List[Path]:
    media = []
    for ext in CONFIG["media_exts"]:
        media.extend(root.rglob(f"*{ext}"))
        media.extend(root.rglob(f"*{ext.upper()}"))
    return sorted(set(p for p in media if needs_transcription(p)))

# ---------------------------------------------------------------------------
# SRT cleaning
# ---------------------------------------------------------------------------
def clean_srt(content: str) -> str:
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

# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
def ollama_generate(prompt: str, system: str = "", temperature: float = 0.3) -> str:
    payload = {
        "model": CONFIG["ollama_model"],
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 131072},
    }
    try:
        r = requests.post(f"{CONFIG['ollama_url']}/api/generate", json=payload, timeout=600)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        print(f"[Ollama error] {e}")
        return ""

SUMMARIZE_SYSTEM = """You are a precise knowledge extractor. Given a podcast transcript, produce clean structured Markdown.

Rules:
- Identify the main content type (investment ideas, macro analysis, ETF/portfolio discussion, tech, philosophy, etc.).
- Remove filler words, repetition, host banter, and off-topic chatter.
- Extract core arguments, specific numbers/dates/tickers, risks, and any actionable points.
- Keep notable direct quotes only if they are high-signal.
- Output ONLY valid Markdown with this structure:

# {Short Descriptive Title}

**Type**: ...
**Key Points**:
- ...
- ...

**Summary**:
(2–4 clear paragraphs)

**Notable Details**:
- numbers, tickers, risks, etc.
"""

def summarize_transcript(text: str, filename: str) -> Tuple[str, str]:
    """Summarize a transcript. For very long texts, summarize in chunks then merge."""
    max_chars = 120000          # safe size per call with num_ctx=131072
    if len(text) <= max_chars:
        prompt = f"Transcript from file: {filename}\n\n{text}"
        result = ollama_generate(prompt, system=SUMMARIZE_SYSTEM, temperature=0.2)
    else:
        # Split into chunks, summarize each, then summarize the summaries
        print(f"  Long transcript ({len(text)} chars) — summarizing in chunks")
        chunks = []
        for i in range(0, len(text), max_chars):
            chunks.append(text[i:i + max_chars])
        partials = []
        for i, chunk in enumerate(chunks, 1):
            print(f"    Chunk {i}/{len(chunks)}")
            p = f"Part {i}/{len(chunks)} of transcript from file: {filename}\n\n{chunk}"
            partial = ollama_generate(p, system=SUMMARIZE_SYSTEM, temperature=0.2)
            if partial:
                partials.append(partial)
        if not partials:
            result = ""
        else:
            combined = "\n\n---\n\n".join(partials)
            merge_prompt = (
                f"These are partial summaries of the same long transcript ({filename}). "
                f"Merge them into one clean final summary using the required Markdown structure.\n\n{combined}"
            )
            result = ollama_generate(merge_prompt, system=SUMMARIZE_SYSTEM, temperature=0.2)

    if not result:
        result = f"# {filename}\n\n**Summary**:\n(Failed to generate summary)"
    title_match = re.search(r"^#\s+(.+)$", result, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else Path(filename).stem
    return title, result

# ---------------------------------------------------------------------------
# Chunking + Embeddings
# ---------------------------------------------------------------------------
_embed_model: Optional[SentenceTransformer] = None

def get_embedder() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print(f"Loading embedding model: {CONFIG['embed_model']}")
        device = "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") is not None else "cpu"
        _embed_model = SentenceTransformer(CONFIG["embed_model"], device=device)
    return _embed_model

def chunk_text(text: str, size: int = None, overlap: int = None) -> List[str]:
    size = size or CONFIG["chunk_size"]
    overlap = overlap or CONFIG["chunk_overlap"]
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + size]))
        i += size - overlap
    return chunks

def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

# ---------------------------------------------------------------------------
# Process one SRT
# ---------------------------------------------------------------------------
def process_srt(path: Path, conn: sqlite3.Connection) -> bool:
    filename = path.name
    if episode_exists(conn, filename):
        return False

    print(f"Processing SRT: {filename}")
    raw = load_srt(path)
    clean = clean_srt(raw)
    if len(clean) < 200:
        print(f"  Too short, skipping")
        return False

    title, summary_md = summarize_transcript(clean, filename)

    md_path = Path(CONFIG["output_dir"]) / f"{path.stem}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_md)
        f.write("\n\n---\n\n## Full Cleaned Transcript\n\n")
        f.write(clean)

    episode_id = save_episode(conn, filename, title, summary_md, clean, str(path))
    chunks = chunk_text(clean)
    if chunks:
        embeddings = embed_texts(chunks)
        save_chunks(conn, episode_id, chunks, embeddings)
        print(f"  Saved {len(chunks)} chunks")

    update_index(conn)
    return True

def update_index(conn: sqlite3.Connection):
    rows = conn.execute("SELECT title, processed_at, filename FROM episodes ORDER BY processed_at DESC").fetchall()
    lines = ["# Podcast Knowledge Base Index\n", f"Generated: {datetime.utcnow().isoformat()}\n"]
    for r in rows:
        lines.append(f"- **{r['title']}** ({r['processed_at'][:10]}) — `{r['filename']}`")
    (Path(CONFIG["output_dir"]) / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------------------
# Full pipeline: transcribe missing + process new SRTs
# ---------------------------------------------------------------------------
def unload_whisper():
    """Best-effort unload of the Whisper model so Ollama can use the GPU."""
    cmd = os.getenv("WHISPER_UNLOAD_CMD", "")
    if cmd:
        print(f"Running Whisper unload command: {cmd}")
        os.system(cmd)
        time.sleep(3)
        return

    for url in [
        CONFIG["whisper_url"].replace("/asr", "/unload"),
        CONFIG["whisper_url"].replace("/asr", "/api/unload"),
        "http://127.0.0.1:9000/unload",
    ]:
        try:
            r = requests.post(url, timeout=5)
            if r.status_code < 400:
                print(f"Whisper unload succeeded via {url}")
                time.sleep(2)
                return
        except Exception:
            pass
    print("No Whisper unload endpoint found (set WHISPER_UNLOAD_CMD if needed)")

def unload_ollama():
    """Unload the Ollama model so Whisper can use the GPU on the next file."""
    model = CONFIG["ollama_model"]
    try:
        # keep_alive=0 tells Ollama to unload immediately
        requests.post(
            f"{CONFIG['ollama_url']}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=10,
        )
        print(f"Unloaded Ollama model: {model}")
        time.sleep(2)
    except Exception as e:
        print(f"Ollama unload failed: {e}")

def transcribe_only():
    """Only run Whisper: create missing SRTs using the existing curl pipeline."""
    root = Path(CONFIG["media_dir"])
    if not root.exists():
        print(f"Media directory not found: {root}")
        return
    transcribe_missing_via_shell()
    print("Transcription pass complete.")

def summarize_only():
    """Only run Ollama: generate Markdown summaries for SRTs that don't have one yet."""
    root = Path(CONFIG["media_dir"])
    out = Path(CONFIG["output_dir"])
    count = 0
    for srt in sorted(root.rglob("*.srt")):
        md = out / f"{srt.stem}.md"
        if md.exists():
            continue
        print(f"Summarizing: {srt.name}")
        raw = load_srt(srt)
        clean = clean_srt(raw)
        if len(clean) < 200:
            continue
        title, summary_md = summarize_transcript(clean, srt.name)
        with open(md, "w", encoding="utf-8") as f:
            f.write(summary_md)
            f.write("\n\n---\n\n## Full Cleaned Transcript\n\n")
            f.write(clean)
        count += 1
    print(f"Summarized {count} new episode(s).")

def digest_only():
    """Only ingest existing Markdown summaries into the knowledge base (chunk + embed)."""
    conn = get_db()
    out = Path(CONFIG["output_dir"])
    count = 0
    for md in sorted(out.glob("*.md")):
        if md.name.startswith("teach_") or md.name == "INDEX.md":
            continue
        filename = md.stem + ".srt"   # convention used by the rest of the pipeline
        if episode_exists(conn, filename):
            continue
        text = md.read_text(encoding="utf-8")
        # crude split: everything before the transcript marker is the summary
        parts = text.split("## Full Cleaned Transcript", 1)
        summary = parts[0].strip()
        clean = parts[1].strip() if len(parts) > 1 else summary
        title_match = re.search(r"^#\s+(.+)$", summary, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else md.stem
        episode_id = save_episode(conn, filename, title, summary, clean, str(md))
        chunks = chunk_text(clean)
        if chunks:
            embeddings = embed_texts(chunks)
            save_chunks(conn, episode_id, chunks, embeddings)
            print(f"Digested: {md.name} ({len(chunks)} chunks)")
            count += 1
    update_index(conn)
    conn.close()
    print(f"Digested {count} new episode(s) into the knowledge base.")

def process_all():
    """Original combined flow (kept for convenience)."""
    transcribe_only()
    summarize_only()
    digest_only()

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def search(query: str, top_k: int = 8) -> List[Dict]:
    conn = get_db()
    model = get_embedder()
    q_emb = model.encode([query], normalize_embeddings=True)[0]

    rows = conn.execute("""
        SELECT c.text, c.embedding, e.title, e.filename
        FROM chunks c JOIN episodes e ON c.episode_id = e.id
    """).fetchall()

    if not rows:
        return []

    results = []
    for r in rows:
        emb = np.frombuffer(r["embedding"], dtype=np.float32)
        sim = float(np.dot(q_emb, emb))
        results.append({
            "score": sim,
            "title": r["title"],
            "filename": r["filename"],
            "text": r["text"][:500] + ("..." if len(r["text"]) > 500 else ""),
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

# ---------------------------------------------------------------------------
# Teach me
# ---------------------------------------------------------------------------
TEACH_SYSTEM = """You are a clear teacher. You will be given several short excerpts from the user's personal podcast library.

Write a short, engaging article (300–600 words) that:
- Explains the ideas clearly
- Connects concepts across the excerpts when possible
- Surfaces something insightful the user might not have noticed
- Uses plain language
- Ends with 1–2 practical takeaways

Output clean Markdown with a good title."""

def teach_me(n_chunks: int = 6) -> str:
    conn = get_db()
    rows = conn.execute("""
        SELECT c.text, e.title FROM chunks c
        JOIN episodes e ON c.episode_id = e.id
        ORDER BY RANDOM() LIMIT ?
    """, (n_chunks,)).fetchall()

    if not rows:
        return "No content in the knowledge base yet."

    excerpts = "\n\n---\n\n".join(f"**From: {r['title']}**\n{r['text'][:800]}" for r in rows)
    prompt = f"Here are excerpts from my podcast library:\n\n{excerpts}\n\nWrite the teaching article."
    article = ollama_generate(prompt, system=TEACH_SYSTEM, temperature=0.5)

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out = Path(CONFIG["output_dir"]) / f"teach_{ts}.md"
    out.write_text(article, encoding="utf-8")
    print(f"Saved: {out}")
    return article

# ---------------------------------------------------------------------------
# Knowledge map
# ---------------------------------------------------------------------------
def generate_knowledge_map(n_clusters: int = None) -> str:
    n_clusters = n_clusters or CONFIG["n_clusters"]
    conn = get_db()
    rows = conn.execute("""
        SELECT c.text, c.embedding, e.title
        FROM chunks c JOIN episodes e ON c.episode_id = e.id
    """).fetchall()

    if len(rows) < 10:
        print("Not enough chunks for a meaningful map.")
        return ""

    embeddings = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    texts = [r["text"][:300] for r in rows]
    titles = [r["title"] for r in rows]

    print("Reducing dimensions...")
    coords = PCA(n_components=2, random_state=42).fit_transform(embeddings)

    print("Clustering...")
    kmeans = MiniBatchKMeans(n_clusters=min(n_clusters, len(rows)//2), random_state=42, n_init=3)
    labels = kmeans.fit_predict(embeddings)

    points = []
    for i, (x, y) in enumerate(coords):
        points.append({
            "x": float(x),
            "y": float(y),
            "cluster": int(labels[i]),
            "title": titles[i],
            "text": texts[i].replace('"', "'").replace("\n", " "),
        })

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Podcast Knowledge Map</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: system-ui, sans-serif; margin: 20px; }}
#plot {{ width: 100%; height: 85vh; }}
</style>
</head>
<body>
<h2>Podcast Knowledge Map</h2>
<p>Hover for chunk text. Color = cluster. Generated {datetime.utcnow().isoformat()[:16]}</p>
<div id="plot"></div>
<script>
const points = {json.dumps(points)};
const traces = {{}};
points.forEach(p => {{
  if (!traces[p.cluster]) traces[p.cluster] = {{x:[], y:[], text:[], mode:'markers', type:'scatter', name:'Cluster '+p.cluster}};
  traces[p.cluster].x.push(p.x);
  traces[p.cluster].y.push(p.y);
  traces[p.cluster].text.push(p.title + '<br><br>' + p.text);
}});
Plotly.newPlot('plot', Object.values(traces), {{
  hovermode: 'closest',
  margin: {{l:40,r:20,t:40,b:40}},
  legend: {{orientation:'h'}},
}}, {{responsive: true}});
</script>
</body>
</html>
"""
    out = Path(CONFIG["output_dir"]) / "knowledge_map.html"
    out.write_text(html, encoding="utf-8")
    print(f"Knowledge map saved: {out}")
    return str(out)

# ---------------------------------------------------------------------------
# Watcher (new media or SRT)
# ---------------------------------------------------------------------------
class MediaHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        time.sleep(2)  # let file finish writing
        conn = get_db()
        try:
            if path.suffix.lower() in CONFIG["media_exts"] and needs_transcription(path):
                srt = transcribe_file(path)
                if srt:
                    process_srt(srt, conn)
            elif path.suffix.lower() == ".srt":
                process_srt(path, conn)
        finally:
            conn.close()

def watch():
    root = Path(CONFIG["media_dir"])
    root.mkdir(parents=True, exist_ok=True)
    print(f"Watching {root} for new media/SRT files... (Ctrl+C to stop)")
    observer = Observer()
    observer.schedule(MediaHandler(), str(root), recursive=True)
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Local Podcast Knowledge Base")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("transcribe", help="Whisper only: create missing SRTs")
    sub.add_parser("summarize", help="Ollama only: generate Markdown summaries")
    sub.add_parser("digest", help="Embed + store existing summaries into the KB")
    sub.add_parser("process", help="Run all three steps in sequence")
    sub.add_parser("watch", help="Continuously watch media folder")
    p_search = sub.add_parser("search", help="Semantic search")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=8)
    sub.add_parser("teach", help="Generate a teaching article")
    sub.add_parser("map", help="Generate interactive knowledge map")
    sub.add_parser("index", help="Regenerate INDEX.md")

    args = parser.parse_args()

    if args.cmd == "transcribe":
        transcribe_only()
    elif args.cmd == "summarize":
        summarize_only()
    elif args.cmd == "digest":
        digest_only()
    elif args.cmd == "process":
        process_all()
    elif args.cmd == "watch":
        watch()
    elif args.cmd == "search":
        results = search(args.query, args.k)
        if not results:
            print("No results.")
        for i, r in enumerate(results, 1):
            print(f"\n[{i}] {r['score']:.3f} — {r['title']} ({r['filename']})")
            print(r["text"])
            print("-" * 60)
    elif args.cmd == "teach":
        print(teach_me())
    elif args.cmd == "map":
        generate_knowledge_map()
    elif args.cmd == "index":
        conn = get_db()
        update_index(conn)
        conn.close()
        print("INDEX.md updated.")

if __name__ == "__main__":
    main()

