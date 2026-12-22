# NEED=100
# V2 teacher command probe on A6 s600 (all generator lrs 0; D learns), 1 node
cd /scratch/u6ye/as1748.u6ye/ARRWM
export TN_ARM=ADPV TN_NODES=1 TN_STOP_STEP=660
bash sbatch/dec/tn_roll_branch_dec10d.sbatch
