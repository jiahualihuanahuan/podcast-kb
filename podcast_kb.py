# Podcast Knowledge Base
# Fully local pipeline: SRT → clean → Ollama summarize → chunk → embed → SQLite
# Plus semantic search, "teach me", and knowledge map.

# Install:
#   pip install -r requirements.txt
#   # Make sure Ollama is running with a Qwen model, e.g.:
#   #   ollama pull qwen2.5:7b
#   #   ollama serve

# Quick start:
#   python podcast_kb.py watch          # continuous folder watch
#   python podcast_kb.py process        # one-shot process all new SRTs
#   python podcast_kb.py search "your query"
#   python podcast_kb.py teach
#   python podcast_kb.py map

import argparse
import json
import os
import re
import sqlite3
import time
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
# Configuration (edit or override with env vars)
# ---------------------------------------------------------------------------
CONFIG = {
    "watch_dir": os.getenv("PODCAST_WATCH_DIR", "./podcasts"),          # folder with .srt files (and optional audio)
    "output_dir": os.getenv("PODCAST_OUTPUT_DIR", "./kb_output"),       # markdown summaries + INDEX.md
    "db_path": os.getenv("PODCAST_DB", "./kb_output/podcast_kb.sqlite"),
    "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),            # or qwen2.5:14b, qwen3, etc.
    "embed_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),  # fast + good quality
    "chunk_size": int(os.getenv("CHUNK_SIZE", "700")),                  # approximate tokens/words
    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "100")),
    "n_clusters": int(os.getenv("N_CLUSTERS", "12")),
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
# SRT cleaning
# ---------------------------------------------------------------------------
def clean_srt(content: str) -> str:
    """Strip numbers, timestamps, and blank lines. Return clean paragraph text."""
    lines = content.splitlines()
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r"^\d+$", line):          # sequence number
            continue
        if re.match(r"^\d{2}:\d{2}:\d{2}", line):  # timestamp
            continue
        cleaned.append(line)
    text = " ".join(cleaned)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_srt(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
def ollama_generate(prompt: str, system: str = "", temperature: float = 0.3) -> str:
    payload = {
        "model": CONFIG["ollama_model"],
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 8192},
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
    """Returns (title, full_markdown_summary)"""
    # Truncate very long transcripts to stay within context
    max_chars = 28000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...truncated...]"

    prompt = f"Transcript from file: {filename}\n\n{text}"
    result = ollama_generate(prompt, system=SUMMARIZE_SYSTEM, temperature=0.2)
    if not result:
        result = f"# {filename}\n\n**Summary**:\n(Failed to generate summary)"

    # Extract title from first heading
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
        _embed_model = SentenceTransformer(CONFIG["embed_model"], device="cuda" if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu")
    return _embed_model

def chunk_text(text: str, size: int = None, overlap: int = None) -> List[str]:
    size = size or CONFIG["chunk_size"]
    overlap = overlap or CONFIG["chunk_overlap"]
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + size])
        chunks.append(chunk)
        i += size - overlap
    return chunks

def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

# ---------------------------------------------------------------------------
# Processing one file
# ---------------------------------------------------------------------------
def process_srt(path: Path, conn: sqlite3.Connection) -> bool:
    filename = path.name
    if episode_exists(conn, filename):
        print(f"Already processed: {filename}")
        return False

    print(f"Processing: {filename}")
    raw = load_srt(path)
    clean = clean_srt(raw)
    if len(clean) < 200:
        print(f"  Too short, skipping: {filename}")
        return False

    title, summary_md = summarize_transcript(clean, filename)

    # Save Markdown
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
    index_path = Path(CONFIG["output_dir"]) / "INDEX.md"
    index_path.write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------------------
# Semantic Search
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
# Teach Me Something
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
    # Prefer recent + diverse: random sample of chunks
    rows = conn.execute("""
        SELECT c.text, e.title FROM chunks c
        JOIN episodes e ON c.episode_id = e.id
        ORDER BY RANDOM() LIMIT ?
    """, (n_chunks,)).fetchall()

    if not rows:
        return "No content in the knowledge base yet."

    excerpts = "\n\n---\n\n".join(
        f"**From: {r['title']}**\n{r['text'][:800]}" for r in rows
    )

    prompt = f"Here are excerpts from my podcast library:\n\n{excerpts}\n\nWrite the teaching article."
    article = ollama_generate(prompt, system=TEACH_SYSTEM, temperature=0.5)

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out = Path(CONFIG["output_dir"]) / f"teach_{ts}.md"
    out.write_text(article, encoding="utf-8")
    print(f"Saved: {out}")
    return article

# ---------------------------------------------------------------------------
# Knowledge Map (2D interactive HTML)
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

    # Reduce to 2D
    print("Reducing dimensions...")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)

    # Cluster
    print("Clustering...")
    kmeans = MiniBatchKMeans(n_clusters=min(n_clusters, len(rows)//2), random_state=42, n_init=3)
    labels = kmeans.fit_predict(embeddings)

    # Build simple self-contained HTML with Plotly (loaded from CDN)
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
# Watcher
# ---------------------------------------------------------------------------
class SRTHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() == ".srt":
            # Small delay so file is fully written
            time.sleep(2)
            conn = get_db()
            try:
                process_srt(path, conn)
            finally:
                conn.close()

def watch():
    watch_dir = Path(CONFIG["watch_dir"])
    watch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Watching {watch_dir} for new .srt files... (Ctrl+C to stop)")
    observer = Observer()
    observer.schedule(SRTHandler(), str(watch_dir), recursive=True)
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

def process_all():
    """One-shot process of every .srt in the watch directory."""
    conn = get_db()
    count = 0
    for path in Path(CONFIG["watch_dir"]).rglob("*.srt"):
        if process_srt(path, conn):
            count += 1
    conn.close()
    print(f"Processed {count} new episode(s).")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Local Podcast Knowledge Base")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("watch", help="Continuously watch folder for new SRTs")
    sub.add_parser("process", help="Process all new SRTs once")
    p_search = sub.add_parser("search", help="Semantic search")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-k", type=int, default=8)

    sub.add_parser("teach", help="Generate a 'teach me something' article")
    sub.add_parser("map", help="Generate interactive knowledge map HTML")
    sub.add_parser("index", help="Regenerate INDEX.md")

    args = parser.parse_args()

    if args.cmd == "watch":
        watch()
    elif args.cmd == "process":
        process_all()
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
