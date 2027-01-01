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
    name = re.sub(r"[\s_]+