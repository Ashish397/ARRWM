#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-gradsplit
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-16 (user: "Do the thirty minutes and find out" -- is most of TN's gradient MEAN+M1 or TV+M2?).
# Per-term TN loss gradient norm (MEAN, M1, M2, TV, ALL; run 1d weights, gt_window k=2, lambda 0.1) w.r.t. all generator
# parameters, at generated-chunk depths 4/14/24 of an eval-style rollout. Run 1d s1000 on GPU 0, no TN s1000 on GPU 1,
# 8 rides each. Inference + backward only, no training, no videos (numbers only). Full logs kept (no grep filter).
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
say() { echo "[TN-GRADSPLIT $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
L=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n
NOTN=${L}_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237/phase1_step0001000.pt.lean.pt
R1D=$(r1d_ckpt 1000).lean.pt
for f in $NOTN $R1D; do [ -s $f ] || { say "missing $f"; exit 1; }; done
P8=(fb-campus-20240307092450 fb-campus-20240320064102 fb-green-20240312144620 fb-green-20240318073934
    fb-plaza-20240315005637 fb-plaza-20240319081151 fb-residential-20240325030824 fb-residential-20240328053605)
O=$A/out/tnx_dec16; mkdir -p $O
run() { local g=$1 tag=$2; shift 2; CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY "$@" > $O/gradsplit_$tag.log 2>&1;
        say "$tag exit=$?"; grep -E "^\[grad|Error|Traceback" $O/gradsplit_$tag.log | tail -40; }
( run 0 r1d tn_probe_dec16.py grad $R1D r1d $O "${P8[@]}" ) &
( run 1 notn tn_probe_dec16.py grad $NOTN notn $O "${P8[@]}" ) &
wait
say "grad jsons: $(ls $O/grad_*.json 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
say "ALL DONE"
