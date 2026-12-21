#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-carn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 (user): does CARN's training-time commit operation (F, f_forward) push content toward built-up / the data mix?
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-CARN $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
R1=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n/dmd10k_phase3_pureroll_asdesigned_dec11_4n_j9293584/phase1_step0001000.pt
R1D=$(r1d_ckpt 1000)
( CUDA_VISIBLE_DEVICES=0 $NUMA $PY $T/s0_carn.py run $O/carn --ckpt $R1D --fake-tag es_r1d_s1000 --name r1d_s1000 2>&1 | grep -v -i warn ) &
( CUDA_VISIBLE_DEVICES=1 $NUMA $PY $T/s0_carn.py run $O/carn --ckpt $R1 --fake-tag es_r1_s1000 --name r1_s1000 2>&1 | grep -v -i warn ) &
wait
$PY $T/s0_carn.py summary $O/carn 2>&1 | grep -v -i warn > $O/carn_report.txt
say "ALL DONE $O/carn_report.txt"; cat $O/carn_report.txt
