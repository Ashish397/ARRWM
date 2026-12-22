#!/bin/bash
# Pull paper-2 (CARN paper) checkpoints from Isambard: step 600 lean (generator only, 3 GB) + step 800 full (47 GB).
H=as1748.u6ye@u6ye.aip2.isambard; L=/scratch/u6ye/as1748.u6ye/ARRWM/logs; D=/home/ashish/CARNpaper/checkpoints
declare -A RUN=(
 [flagship]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNFM_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNFM_b8_dec18_j9578458
 [notn]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOTN_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOTN_b8_dec18_j9600275
 [nocarn]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOCARN_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOCARN_b8_dec18_j9600329
 [gauss]=dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_GAUSS_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_GAUSS_b8_dec18_j9600332
 [mseode_b4]=dmd10k_phase3_pureroll_asdesigned_dec11_1n_FMabl_MSEODE_b4_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_1n_FMabl_MSEODE_b4_dec18_j9615865 )
get() { mkdir -p "$(dirname "$2")"; for try in 1 2 3; do rsync -a --partial -e "ssh -o BatchMode=yes -o ServerAliveInterval=30" "$H:$1" "$2" && { echo "$(date -u +%H:%M:%S) OK $(stat -c %s "$2") $2"; return 0; }; echo "$(date -u +%H:%M:%S) RETRY $try $2"; sleep 20; done; echo "$(date -u +%H:%M:%S) FAILED $2"; }
for r in flagship notn nocarn gauss mseode_b4; do
  if [ $r = flagship ]; then src=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/ckpt/tnfm_b8_s600_dec18.pt.lean.pt; else src=$L/${RUN[$r]}/phase1_step0000600.pt.lean.pt; fi
  get "$src" "$D/$r/phase1_step0000600.lean.pt"
done
for r in flagship notn nocarn gauss mseode_b4; do get "$L/${RUN[$r]}/phase1_step0000800.pt" "$D/$r/phase1_step0000800.pt"; done
for r in flagship notn nocarn gauss mseode_b4; do echo "$r: ${RUN[$r]}" ; done > $D/SOURCES.txt
echo "$(date -u +%H:%M:%S) ALL_DONE"
