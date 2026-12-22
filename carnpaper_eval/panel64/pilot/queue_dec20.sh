#!/bin/bash
# GPU queue, one job at a time, each in its own memory-capped scope. Starts when WAIT_PID exits.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; mkdir -p $M
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
echo "== MG3 feasibility (3 iterations)"; MG3_ITERS=3 $P/capped.sh 56G $M/mem_mg3.txt $P/run_mg3.sh $P/out/mg3_feas sekai-walk-02 2>&1 | tail -6
echo "== LingBot left 0.72 (current) and 0.6 (paper 1)"; $P/capped.sh 40G $M/mem_lbL.txt $P/calib_turn.sh lingbot L 0.72 0.6 2>&1 | tail -24
echo "== LingBot right 0.95 (current) and 1.2 (paper 1)"; $P/capped.sh 40G $M/mem_lbR.txt $P/calib_turn.sh lingbot R 0.95 1.2 2>&1 | tail -24
echo "== Matrix-Game 2.0 mouse 0.03 (current) and 0.1 (release)"; $P/capped.sh 40G $M/mem_mg2.txt $P/calib_turn.sh mg2 LR 0.03 0.1 2>&1 | tail -44
echo "== SANA-WM rotation 0.6 (release)"; $P/capped.sh 56G $M/mem_sana.txt $P/calib_turn.sh sana LR 0.6 2>&1 | tail -24
echo "== DreamX rotation 1.5 (release)"; $P/capped.sh 56G $M/mem_dx.txt $P/calib_turn.sh dreamx LR 1.5 2>&1 | tail -24
echo QUEUE_DEC20_DONE
