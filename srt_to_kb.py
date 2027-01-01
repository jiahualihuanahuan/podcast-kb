#!/usr/bin/env python3
"""
Convert all .srt files under a videos folder into clean plain-text transcripts
in kb_output/transcripts/.

Usage:
    python3 srt_to_kb.py /path/to/videos [--output kb_output] [--also-sibling]
"""

import argparse
import os
import re
from pathlib import Path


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


def sanitize_filename(name: str, max_len: int = 180) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"[\s_]+", "_", name).strip("._")
    if len(name) > max_len:
        name = name[:max_len].rstrip("._")
    return name or "untitled"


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
    try:
        transcripts_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"  ERROR creating {transcripts_dir}: {e}")
        return False

    safe_stem = sanitize_filename(srt_path.stem)
    out_path = transcripts_dir / f"{safe_stem}.txt"
    counter = 1
    while out_path.exists():
        out_path = transcripts_dir / f"{safe_stem}_{counter}.txt"
        counter += 1

    try:
        out_path.write_text(clean, encoding="utf-8")
        print(f"  Wrote {out_path}")
    except OSError as e:
        print(f"  ERROR writing {out_path}: {e}")
        return False

    if also_sibling:
        sibling = srt_path.with_suffix(".txt")
        try:
            if srt_path.parent.is_dir() and os.access(srt_path.parent, os.W_OK):
                sibling.write_text(clean, encoding="utf-8")
                print(f"  Wrote sibling {sibling}")
        except OSError as e:
            print(f"  WARNING: could not write sibling {sibling}: {e}")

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

    transcripts_dir = output_dir / "transcripts"
    try:
        transcripts_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"Cannot create output directory {transcripts_dir}: {e}")

    if not os.access(transcripts_dir, os.W_OK):
        raise SystemExit(
            f"Permission denied: cannot write to {transcripts_dir}\n"
            f"Fix with: sudo chown -R $(whoami) {output_dir}"
        )

    srt_files = sorted(videos_dir.rglob("*.srt"))
    if not srt_files:
        print(f"No .srt files found under {videos_dir}")
        return

    print(f"Found {len(srt_files)} .srt file(s) under {videos_dir}")
    print(f"Writing clean transcripts to {transcripts_dir}")

    ok = 0
    for srt in srt_files:
        try:
            rel = srt.relative_to(videos_dir)
        except ValueError:
            rel = srt
        print(f"Processing: {rel}")
        if process_srt(srt, output_dir, args.also_sibling):
            ok += 1

    print(f"\nDone: {ok}/{len(srt_files)} transcripts written.")


if __name__ == "__main__":
    main()
