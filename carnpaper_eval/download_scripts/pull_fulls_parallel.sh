#!/bin/bash
# Step-800 full checkpoints for the four ablations, one rsync stream each, in parallel (flagship's stream from pull_ckpts.sh continues on its own).
# Retries up to 30 times per file (rsync --partial resumes); on success compares the local size with the size on Isambard.
H=as1748.u6ye@u6ye.aip2.isambard; L=/scratch/u6ye/as1748.u6ye/ARRWM/logs; D=/home/ashish/CARNpaper/checkpoints
declare -A RUN=(
 [notn]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOTN_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOTN_b8_dec18_j9600275
 [nocarn]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOCARN_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOCARN_b8_dec18_j9600329
 [gauss]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_GAUSS_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_GAUSS_b8_dec18_j9600332
 [mseode_b4]=dmd10k_phase3_pureroll_asdesigned_dec11_1n_FMabl_MSEODE_b4_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_1n_FMabl_MSEODE_b4_dec18_j9615865 )
S="ssh -o BatchMode=yes -o ServerAliveInterval=30"
get() { r=$1; src=$L/${RUN[$r]}/phase1_step0000800.pt; dst=$D/$r/phase1_step0000800.pt
  for try in $(seq 30); do rsync -a --partial -e "$S" "$H:$src" "$dst" && break; echo "$(date -u +%H:%M:%S) RETRY $try $r"; sleep 30; done
  rs=$($S $H stat -c %s "$src" 2>/dev/null); ls=$(stat -c %s "$dst" 2>/dev/null)
  [ -n "$ls" ] && [ "$rs" = "$ls" ] && echo "$(date -u +%H:%M:%S) OK $r $ls" || echo "$(date -u +%H:%M:%S) FAILED $r local=$ls remote=$rs"; }
for r in notn nocarn gauss mseode_b4; do get $r & sleep 5; done; wait; echo "$(date -u +%H:%M:%S) ABL_FULLS_DONE"
