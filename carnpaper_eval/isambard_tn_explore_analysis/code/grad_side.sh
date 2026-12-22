#!/bin/bash
# Dec-16 side-load into j9465383 (GPU 3): TN gradient split, fixed (_denoise_chunk.__wrapped__)
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
cd $A/code; O=$A/out/tnx_dec16
L=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n
NOTN=${L}_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237/phase1_step0001000.pt.lean.pt
R1D=$(r1d_ckpt 1000).lean.pt
G12=(fb-campus-20240307092450 fb-campus-20240320064102 fb-campus-20240323030313-w2 fb-campus-20240327034026-w2 fb-green-20240312144620
     fb-green-20240318073934 fb-green-20240320070849 fb-green-20240320214048-w2 fb-green-20240322130722 fb-green-20240406140212-w2
     fb-green-20240407104529 fb-green-20240416112554)
GPU=$1; M=$2; [ $M = r1d ] && CK=$R1D || CK=$NOTN
for spec in "$M:$CK"; do
  CUDA_VISIBLE_DEVICES=$GPU ARRWM_DEVICE=cuda:0 $PY tn_probe_dec16.py grad ${spec#*:} ${spec%%:*} $O "${G12[@]:0:8}" 2>&1 | grep --line-buffered -vE "^\s*$|Warning|warn" | tail -n +1
done
echo "GRAD SIDE DONE"
