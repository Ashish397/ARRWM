# NEED=60
# 1-node rolling timing smoke for the bigger pixel GAN (GAN off 200-219, on 220-260; per-part timers)
cd /scratch/u6ye/as1748.u6ye/ARRWM
export TN_ARM=ADRS TN_NODES=1 TN_STOP_STEP=260 DMD_FORCE=1
bash sbatch/dec/tn_roll_branch_dec10d.sbatch
