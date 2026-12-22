#!/bin/bash
#SBATCH --job-name=rb-score-abotgeom
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/logs/%x_%j.out
# No-op geometry (Qwen3-VL) for abot only; real_rNN references linked into stationary_abot. Self-terminates.
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
cd /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/stat_code && ST_DIR=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/stationary_abot CUDA_VISIBLE_DEVICES=0 ST_OUT=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/out/abot1g/stat/stat_geom.csv ST_MODELS=abot $PY stat_geom.py
