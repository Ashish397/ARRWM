#!/bin/bash
# Retry of the one failed extras item (analysis/bundles), up to 5 attempts.
H=as1748.u6ye@u6ye.aip2.isambard; D=/home/ashish/CARNpaper; A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
for i in 1 2 3 4 5; do
  rsync -a --partial --max-size=50m -e ssh "$H:$A/bundles/" "$D/seed_contexts/analysis_bundles/" && { echo "$(date -u +%H:%M:%S) OK bundles $(du -sh $D/seed_contexts/analysis_bundles | cut -f1)"; exit 0; }
  echo "$(date -u +%H:%M:%S) attempt $i failed"; sleep 30
done; echo FAILED
