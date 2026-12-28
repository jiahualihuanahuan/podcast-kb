#!/usr/bin/env bash
# Exact transcription pipeline matching the existing Whisper job.
# Finds video files missing a non-empty .srt and posts them to the local ASR server.
# STRICTLY find | curl: the video file is POSTed straight to Whisper ASR.
# No audio extraction or transcoding step of any kind is used.
#
# Environment:
#   PODCAST_MEDIA_DIR  media root (default /mnt/data/docker/jellyfin/videos)
#   WHISPER_URL        Whisper ASR endpoint (default http://127.0.0.1:9000/asr);
#                      WHISPER_BASE_URL is accepted as an alias when WHISPER_URL is unset.
#
# Exit codes: 0 = all files transcribed (or nothing to do);
#             1 = configuration error (missing media dir, missing curl/find);
#             2 = one or more files failed to transcribe (others still attempted).
set -uo pipefail

MEDIA_DIR="${PODCAST_MEDIA_DIR:-/mnt/data/docker/jellyfin/videos}"
WHISPER_ENDPOINT="${WHISPER_URL:-${WHISPER_BASE_URL:-http://127.0.0.1:9000/asr}}"

if [ -z "$MEDIA_DIR" ] || [ ! -d "$MEDIA_DIR" ]; then
  echo "ERROR: media directory not found: '$MEDIA_DIR' (set PODCAST_MEDIA_DIR)" >&2
  exit 1
fi
if [ -z "$WHISPER_ENDPOINT" ]; then
  echo "ERROR: Whisper endpoint is empty (set WHISPER_URL)" >&2
  exit 1
fi
for tool in find curl; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' is not installed" >&2
    exit 1
  fi
done

# Append the ASR query parameters unless the configured URL already has a query string.
if [[ "$WHISPER_ENDPOINT" == *"?"* ]]; then
  ASR_URL="$WHISPER_ENDPOINT"
else
  ASR_URL="${WHISPER_ENDPOINT}?encode=true&task=transcribe&vad_filter=true&output=srt"
fi

# Counters live in a temp file because the loop runs in a subshell (pipe).
status_file="$(mktemp)"
trap 'rm -f "$status_file"' EXIT
echo "0 0" > "$status_file"

record() {  # record <transcribed_delta> <failed_delta>
  read -r ok bad < "$status_file"
  echo "$((ok + $1)) $((bad + $2))" > "$status_file"
}

find "$MEDIA_DIR" -type f \( -iname "*.mp4" -o -iname "*.mkv" -o -iname "*.webm" -o -iname "*.mov" \) -print0 |
while IFS= read -r -d '' f; do
  s="${f%.*}.srt"
  [ -s "$s" ] && continue
  if [ ! -w "$(dirname "$f")" ]; then
    echo "ERROR: cannot write .srt next to '$f' (directory not writable)" >&2
    record 0 1
    continue
  fi
  echo "Transcribing: $(basename "$f")"
  if curl -fsS -X POST "$ASR_URL" -F "audio_file=@\"${f//\"/\\\"}\"" -o "$s.tmp" && [ -s "$s.tmp" ]; then
    mv "$s.tmp" "$s"
    record 1 0
  else
    rm -f "$s.tmp"
    echo "ERROR: transcription failed for '$f'" >&2
    record 0 1
  fi
done
pipe_status=("${PIPESTATUS[@]}")

if [ "${pipe_status[0]:-0}" -ne 0 ]; then
  echo "ERROR: find failed while scanning '$MEDIA_DIR' (exit ${pipe_status[0]})" >&2
  exit 1
fi

read -r transcribed failures < "$status_file"
echo "Transcription pass: ${transcribed} transcribed, ${failures} failed."
if [ "$failures" -gt 0 ]; then
  exit 2
fi
exit 0
