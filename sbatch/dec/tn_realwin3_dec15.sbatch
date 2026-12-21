#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-realwin3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 (user: put the actual video in the training comparison videos): decode the real footage of the training windows
# at steps 316/331/346 (rank-0 ride of the generator steps 315/330/345; identical in every run).
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
cd $A/code
$PY real_window.py $A/out/realwin_dec15 20240325022328.zarr:882:129:wide_601 20240318052941.zarr:825:144:wide_646 20240224020240.zarr:204:93:wide_661
