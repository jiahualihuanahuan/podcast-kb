#!/usr/bin/env python3
"""
Convert all .srt files under a videos folder into clean plain-text transcripts
in kb_output/transcripts/.

Usage:
    python3 srt_to_kb.py /path/to/videos [--output kb_output] [--also-sibling]

By default writes only to kb_output/transcripts/<stem>.txt.
Pass --also-sibling to also write a .txt next to each .srt (when the directory is writable).
"""

import argparse
import re
from pathlib import Path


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


def process_srt(srt_path: Path, output_dir: Path, also_sibling: bool) -> bool:
    try:
        raw = srt_path.read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        print(f"  ERROR reading {srt_path}: {e}")
        return False

    clean = clean_srt(raw)
    if len(clean) < 50:
        print(f"  Skipping (too short): {srt_path.name}")
        return False

    transcripts_dir = output_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    out_path = transcripts_dir / f"{srt_path.stem}.txt"
    out_path.write_text(clean, encoding="utf-8")
    print(f"  Wrote {out_path}")

    if also_sibling:
        sibling = srt_path.with_suffix(".txt")
        try:
            if srt_path.parent.is_dir() and srt_path.parent.stat().st_mode & 0o200:
                sibling.write_text(clean, encoding="utf-8")
                print(f"  Wrote sibling {sibling}")
        except OSError:
            pass

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SRT files to clean transcripts in kb_output")
    parser.add_argument("videos_dir", type=Path, help="Root folder containing videos and .srt files")
    parser.add_argument("--output", type=Path, default=Path("kb_output"),
                        help="Output directory (default: ./kb_output)")
    parser.add_argument("--also-sibling", action="store_true",
                        help="Also write .txt next to each .srt when the directory is writable")
    args = parser.parse_args()

    videos_dir = args.videos_dir.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    if not videos_dir.is_dir():
        raise SystemExit(f"Videos directory not found: {videos_dir}")

    srt_files = sorted(videos_dir.rglob("*.srt"))
    if not srt_files:
        print(f"No .srt files found under {videos_dir}")
        return

    print(f"Found {len(srt_files)} .srt file(s) under {videos_dir}")
    print(f"Writing clean transcripts to {output_dir / 'transcripts'}")

    ok = 0
    for srt in srt_files:
        print(f"Processing: {srt.relative_to(videos_dir)}")
        if process_srt(srt, output_dir, args.also_sibling):
            ok += 1

    print(f"\nDone: {ok}/{len(srt_files)} transcripts written.")


if __name__ == "__main__":
    main()
