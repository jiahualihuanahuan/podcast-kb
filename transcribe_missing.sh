#!/usr/bin/env bash
# Exact transcription pipeline matching the existing Whisper job.
# Finds video files missing a non-empty .srt and posts them to the local ASR server.
set -u
MEDIA_DIR="${PODCAST_MEDIA_DIR:-/mnt/data/docker/jellyfin/videos}"
ASR_URL="${WHISPER_URL:-http://127.0.0.1:9000/asr}?encode=true&task=transcribe&vad_filter=true&output=srt"

find "$MEDIA_DIR" -type f \( -iname "*.mp4" -o -iname "*.mkv" -o -iname "*.webm" -o -iname "*.mov" \) -print0 |
while IFS= read -r -d '' f; do
  s="${f%.*}.srt"
  [ -s "$s" ] && continue
  echo "Transcribing: $(basename "$f")"
  curl -fsS -X POST "$ASR_URL" -F "audio_file=@\"${f//\"/\\\"}\"" -o "$s.tmp" && mv "$s.tmp" "$s" || rm -f "$s.tmp"
done
