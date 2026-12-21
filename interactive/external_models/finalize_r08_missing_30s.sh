#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LONG="$ROOT/interactive/external_models/long_horizon"

encode_frames() {
  local input=$1 start=$2 frames=$3 fps=$4 output=$5
  test -s "$input"
  mkdir -p "$(dirname "$output")"
  ffmpeg -hide_banner -loglevel error -y -i "$input" \
    -vf "trim=start_frame=${start}:end_frame=$((start + frames)),setpts=PTS-STARTPTS" \
    -an -r "$fps" -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p \
    -movflags +faststart "$output"

  local got
  got=$(ffprobe -v error -count_frames -select_streams v:0 \
    -show_entries stream=nb_read_frames -of default=nw=1:nk=1 "$output")
  test "$got" = "$frames" || {
    echo "$output: expected $frames frames, got $got" >&2
    exit 1
  }
  echo "$output"
}

case "${1:-all}" in
  matrix2)
    encode_frames \
      "$LONG/matrixgame2_r08_30/matrixgame_r08_F.mp4" 1 750 25 \
      "$LONG/matrixgame2_r08_30/matrixgame2_r08_F_generated30s.mp4"
    ;;
  worldcam)
    # The upstream pipeline accepts 65 source frames but emits only its final
    # 33 conditioning frames before the 4 * num_ar_steps generated frames.
    encode_frames \
      "$LONG/worldcam_r08_30/worldcam_r08_F.mp4" 33 900 30 \
      "$LONG/worldcam_r08_30/worldcam_r08_F_generated30s.mp4"
    ;;
  yume)
    yume_input=$(find "$LONG/yume_r08_30/raw" -maxdepth 1 -type f -name '*_15.mp4' -print -quit)
    test -n "$yume_input"
    encode_frames "$yume_input" 0 480 16 \
      "$LONG/yume_r08_30/yume_r08_F_generated30s.mp4"
    ;;
  astra)
    # Four compressed conditioning frames decode to 13 pixel frames. The next
    # 600 frames are exactly 30 seconds of newly generated content at 20 fps.
    encode_frames \
      "$LONG/astra_r08_30/astra_r08_F_30s.mp4" 13 600 20 \
      "$LONG/astra_r08_30/astra_r08_F_generated30s.mp4"
    ;;
  worldplay)
    encode_frames \
      "$LONG/worldplay_r08_30/gen.mp4" 1 720 24 \
      "$LONG/worldplay_r08_30/worldplay_r08_F_generated30s.mp4"
    ;;
  all)
    "$0" matrix2
    "$0" worldcam
    "$0" yume
    "$0" astra
    "$0" worldplay
    ;;
  *)
    echo "usage: $0 {matrix2|worldcam|yume|astra|worldplay|all}" >&2
    exit 2
    ;;
esac
