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


def sanitize_filename(name: str, max_len: int = 180) -> str:
    """Make a filename safe for most filesystems while keeping readability."""
    # Replace characters that are problematic or uncommon in filenames
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    # Collapse runs of whitespace and underscores
    name = re.sub(r"[\s_]+