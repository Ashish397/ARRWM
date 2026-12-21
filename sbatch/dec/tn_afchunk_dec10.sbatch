#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-afchunk
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-10 per-chunk action following on EXISTING 6 s random-segment rollouts (no generation): paper s1000, A5.1G4 s800/s1000,
# A6 s400/s600. Output: analysis/out/afc/afc_g*.csv
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
mkdir -p $A/out/afc; cd $A/rec
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow_chunk.py $A/out/afc/afc_g$g.csv $g 4 rs8_paper_s1000 rs8_800_cg1a51g4 rs8_1000_cg1a51g4 rs8_a6_s400 rs8_a6_s600 2>&1 | grep -v Warn | tail -2 & done; wait
echo "[AFC] ALL DONE $(date -u +%T)"
