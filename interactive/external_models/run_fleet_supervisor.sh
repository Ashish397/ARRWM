#!/usr/bin/env bash
# Keeps the 30 s fleet queue alive unattended. Every 2 min: if no run_fleet_queue.sh is running and
# any fleet is still short of its 288 clips, relaunch the queue (detached with setsid so a closed
# terminal or session cannot take it down). Every runner skips clips that already exist, so a
# relaunch only does the missing work. Stops after MAX_PASSES relaunches or when all fleets are full.
#   setsid nohup interactive/external_models/run_fleet_supervisor.sh > logs/fleet30s/supervisor.log 2>&1 &
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
QUEUE="$ROOT/interactive/external_models/run_fleet_queue.sh"
OUT="$ROOT/logs/eval_final/fleet30s"; LOG="$ROOT/logs/fleet30s"; mkdir -p "$LOG"
MAX_PASSES=${MAX_PASSES:-4}; passes=0
count() { ls "$OUT/$1"/${2}_*.mp4 2>/dev/null | wc -l; }
status() { echo "lingbot=$(count lingbot lingbot) dreamx=$(count dreamx dreamx) minwm=$(count minwm minwm) matrixgame2=$(count matrixgame2 matrixgame)"; }
all_done() { [ "$(count lingbot lingbot)" -ge 288 ] && [ "$(count dreamx dreamx)" -ge 288 ] && [ "$(count minwm minwm)" -ge 288 ] && [ "$(count matrixgame2 matrixgame)" -ge 288 ]; }
echo "[sup] start $(date) $(status)"
while true; do
  if all_done; then echo "[sup] all fleets complete $(date) $(status)"; exit 0; fi
  if ! pgrep -f "run_fleet_queue.sh" >/dev/null 2>&1; then
    if [ "$passes" -ge "$MAX_PASSES" ]; then echo "[sup] giving up after $passes relaunches $(date) $(status)"; exit 1; fi
    passes=$((passes+1))
    echo "[sup] queue not running; relaunch #$passes $(date) $(status)"
    setsid nohup "$QUEUE" >> "$LOG/queue.log" 2>&1 < /dev/null &
    echo "[queue] RELAUNCHED by supervisor #$passes $(date)" >> "$LOG/queue.log"
    sleep 120
  fi
  sleep 120
done
