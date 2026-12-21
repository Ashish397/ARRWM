#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ashish/ARRWM
MG3="$ROOT/interactive/external_models/long_horizon/matrixgame3_r08/matrixgame3_r08_F_30s.mp4"
OUT="$ROOT/interactive/external_models/comparisons/r08_F_sota_30s.mp4"

test -f "$MG3"

ffmpeg -hide_banner -loglevel error -y \
  -i "$ROOT/interactive/external_models/long_horizon/r08_arrwm_dmd30/selftest_20260831_205848.mp4" \
  -i "$ROOT/interactive/external_models/long_horizon/minwm_traincaption30_r08_F.mp4" \
  -i "$ROOT/interactive/external_models/long_horizon/matrixgame2_r08_30/matrixgame2_r08_F_generated30s.mp4" \
  -i "$ROOT/interactive/external_models/long_horizon/worldcam_r08_30/worldcam_r08_F_generated30s.mp4" \
  -i "$ROOT/interactive/external_models/long_horizon/worldplay_r08_30/worldplay_r08_F_generated30s.mp4" \
  -i "$ROOT/interactive/external_models/long_horizon/yume_r08_30/yume_r08_F_generated30s.mp4" \
  -i "$ROOT/interactive/external_models/long_horizon/astra_r08_30/astra_r08_F_generated30s.mp4" \
  -i "$MG3" \
  -filter_complex "
    [0:v]trim=start_frame=81,setpts=PTS-STARTPTS,fps=16,scale=416:240,
      tpad=stop_mode=clone:stop_duration=30,trim=duration=30,
      drawtext=text='ARRWM phase-3 DMD (distilled)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v0];
    [1:v]trim=start_frame=13,setpts=PTS-STARTPTS,fps=16,scale=416:240,
      tpad=stop_mode=clone:stop_duration=30,trim=duration=30,
      drawtext=text='minWM 1.3B DMD (exact caption)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v1];
    [2:v]setpts=PTS-STARTPTS,fps=16,scale=416:240,trim=duration=30,
      drawtext=text='Matrix Game 2 (30s generated)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v2];
    [3:v]setpts=PTS-STARTPTS,fps=16,scale=416:240,trim=duration=30,
      drawtext=text='WorldCam (30s generated)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v3];
    [4:v]setpts=PTS-STARTPTS,fps=16,scale=416:240,trim=duration=30,
      drawtext=text='HY-WorldPlay (30s generated)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v4];
    [5:v]setpts=PTS-STARTPTS,fps=16,scale=416:240,trim=duration=30,
      drawtext=text='Yume (30s generated)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v5];
    [6:v]setpts=PTS-STARTPTS,fps=16,scale=416:240,trim=duration=30,
      drawtext=text='Astra (30s generated)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v6];
    [7:v]setpts=PTS-STARTPTS,fps=16,scale=416:240,
      tpad=stop_mode=clone:stop_duration=30,trim=duration=30,
      drawtext=text='Matrix Game 3 5B (int8, r08 caption)':x=7:y=7:fontsize=18:fontcolor=white:borderw=2[v7];
    [v0][v1][v2][v3][v4][v5][v6][v7]
      xstack=inputs=8:layout=0_0|416_0|832_0|1248_0|0_240|416_240|832_240|1248_240[v]
  " \
  -map '[v]' -an -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart "$OUT"

echo "$OUT"
