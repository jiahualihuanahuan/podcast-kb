#!/usr/bin/env bash
# Run this from cron after your Whisper job.
# It only processes new .srt files; already-processed ones are skipped.
set -u

cd "$(dirname "$0")" || exit 1
python3 podcast_kb.py process >> "${HOME}/podcast-kb.log" 2>&1
