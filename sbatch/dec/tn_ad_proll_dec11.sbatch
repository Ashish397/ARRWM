#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ad-proll
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# 2026-12-11 PURE ROLLING from the KL ODE init (no stationary stage): stationary wrapper (ODE init) + TN_ADP_EXTRA
# (as-designed extras + rolling settings, curriculum from step 0). Copy of tn_ad_stat_dec10.sbatch; only names/extras differ.
#   smoke:  sbatch --nodes=1 --export=ALL,AD_TAG=1n_SMK,AD_EXTRA_MORE="max_steps=20 ..." tn_ad_proll_dec11.sbatch
#   real:   sbatch --nodes=4 --time=12:00:00 tn_ad_proll_dec11.sbatch      (needs the user's explicit go)
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
# Dec-11: compile Inductor/Triton kernels IN each training process. On a cold compile cache the default worker pool
# put ~25-49 GB of extra CUDA memory on the ranks' GPUs (attempt-1 OOMs j9256778, j9269556; warm relaunches clean).
export TORCHINDUCTOR_COMPILE_THREADS=1
# Dec-11: GH200 nodes expose each GPU's HBM as a NUMA node; unbound host allocations / page cache spilled 19-27 GB into
# single GPUs' HBM (unattributed in nvidia-smi) and OOM'd j9269556/j9269845. Bind host memory to the 4 Grace nodes only.
export ARRWM_SRUN_ARGS="--mem-bind=mask_mem:0xf"
# Dec-11 (design review S2): only relaunch failures in the first 8 min (rendezvous/launch races); an update-guard
# abort or any deterministic crash after model load (~10 min) must NOT be retried 3x on 8 nodes.
export PHASE3_INPLACE_WINDOW=${PHASE3_INPLACE_WINDOW:-480}
cd "$DMD_CODE"
J=$SLURM_JOB_ID; N=${SLURM_NNODES:-1}
SUF=""; [ "${AD_SMOKE_STEPS:-0}" -gt 0 ] && SUF="_SMOKE${N}n"
# Dec-11: AD_TAG gives each run inside a holder its own run dir and log (several runs share one job id there)
TAG=${AD_TAG:+_$AD_TAG}
export PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="${TN_ADP_DARM}_${N}n${SUF}${TAG}" ODE_CKPT="${AD_ODE_CKPT:-$DMD_ODE_KL}" PHASE3_EXPECTED_NODES="$N" PHASE3_MAX_REQUEUE=0
export PHASE3_EXTRA_OVERRIDES="$TN_ADP_EXTRA ${AD_EXTRA_MORE:-}"
if [ "${AD_SMOKE_STEPS:-0}" -gt 0 ]; then
  export PHASE3_SMOKE=1 PHASE3_SMOKE_MAX_STEPS="$AD_SMOKE_STEPS" PHASE3_SMOKE_DISABLE_WANDB=false
fi
LOG=$TN_CAMP/logs/ADP${SUF}${TAG}_j${J}.log
echo "[TN-ADP $(date -u +%FT%TZ) j$J] nodes=$N smoke_steps=${AD_SMOKE_STEPS:-0} srcmd5=$(dmd_srcmd5) log=$LOG"
# Dec-11: per-process GPU memory every 60 s on every node (names any process that adds memory to a rank's GPU)
GPULOG=$TN_CAMP/logs/ADP${SUF}${TAG}_gpu_procs_j${J}.log
( while sleep 60; do
    srun --overlap --ntasks="$N" --ntasks-per-node=1 bash -c 'nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader | sed "s/^/$(date -u +%T) $(hostname) /"; nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader | sed "s/^/$(date -u +%T) $(hostname) GPU /"; ps -eo pid,ppid,rss,cmd --sort=-rss | grep -i "python\|compile\|triton" | grep -v grep | head -12 | cut -c1-200 | sed "s/^/$(date -u +%T) $(hostname) PS /"' 2>/dev/null >> "$GPULOG"
  done ) &
GPUWATCH=$!
echo "[TN-ADP] ARRWM_SRUN_ARGS=$ARRWM_SRUN_ARGS TORCHINDUCTOR_COMPILE_THREADS=$TORCHINDUCTOR_COMPILE_THREADS" >> "$LOG"
bash sbatch/dec/run_phase3_stationary_definitive_8node.sbatch >> "$LOG" 2>&1
rc=$?
kill "$GPUWATCH" 2>/dev/null || true
echo "[TN-ADP $(date -u +%FT%TZ) j$J] wrapper rc=$rc"
grep -a "\[ActionForcing\] step=" "$LOG" | tail -3 | cut -c1-300
grep -a -i "Traceback\|Error:" "$LOG" | grep -v "override-guard\|TMPDIR" | head -5 | cut -c1-200
# Dec-13 HOLDER HANDOFF (user: "restart, but do it on the same nodes do not cancel them"): when this job has a holder
# queue directory, keep the allocation and run the queued command files (tn_holder_4n_dec06.sbatch loop) instead of
# exiting. Without the directory nothing changes. TN_HOLDER_ACTIVE stops a run launched BY the holder from nesting one.
if [ -z "${TN_HOLDER_ACTIVE:-}" ] && [ -d "$TN_CAMP/holder_q/$J" ]; then
  echo "[TN-ADP $(date -u +%FT%TZ) j$J] holder queue $TN_CAMP/holder_q/$J exists: handing this allocation to it"
  export TN_HOLDER_ACTIVE=1
  exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_holder_4n_dec06.sbatch
fi
exit $rc
