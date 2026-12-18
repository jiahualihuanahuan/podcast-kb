#!/usr/bin/env bash
# One-shot: transcribe missing media + process new SRTs into the knowledge base.
# Safe to run from cron. Does not modify your existing Whisper job.
set -u
cd "$(dirname "$0")" || exit 1
python3 podcast_kb.py process >> "${HOME}/podcast-kb.log" 2>&1
