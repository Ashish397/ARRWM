#!/bin/bash
# December offline wandb runs (metrics history, config, summary; no media) for the paper-2 runs.
H=as1748.u6ye@u6ye.aip2.isambard; D=/home/ashish/CARNpaper/train_logs/wandb_offline_dec
mkdir -p $D
rsync -a --partial --max-size=200m -e ssh --prune-empty-dirs \
  --exclude='media/' --exclude='*.mp4' --exclude='*.gif' --exclude='*.png' \
  --include='offline-run-202612*/' --include='offline-run-202612*/**' --exclude='*' \
  "$H:/scratch/u6ye/as1748.u6ye/ARRWM/wandb/wandb/" "$D/" && echo "$(date -u +%H:%M:%S) WANDB_OK $(du -sh $D | cut -f1) $(ls $D | wc -l) runs" || echo "$(date -u +%H:%M:%S) WANDB_FAILED"
