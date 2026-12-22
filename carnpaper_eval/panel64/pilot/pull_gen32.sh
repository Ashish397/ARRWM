#!/bin/bash
# Pull finished gen32 videos from Isambard (one rsync connection; only complete *_S.mp4 / DreamX mp4 files).
D=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/out/isambard_gen32; H=u6ye.aip2.isambard; G=/projects/u6ye/as1748.u6ye/panel64_calib_dec20/gen32
timeout ${PULL_TIMEOUT:-500} rsync -a --partial -e "ssh -o BatchMode=yes" --prune-empty-dirs --include='yume/' --include='yume/yume_*_S.mp4' --include='lingbot/' --include='lingbot/*.mp4' --include='lingbot/*.json' \
  --include='dreamx/' --include='dreamx/*.mp4' --include='mg3_mg_lightvae_v2/' --include='mg3_mg_lightvae_v2/mg3_*_S.mp4' --include='mg3_mg_lightvae_v2/*/' --include='mg3_mg_lightvae_v2/*/pilot_*.json' --exclude='*' $H:$G/ $D/
echo "pull rc=$? yume $(ls $D/yume/*.mp4 2>/dev/null | wc -l) dreamx $(ls $D/dreamx/*.mp4 2>/dev/null | wc -l) lingbot $(ls $D/lingbot/*.mp4 2>/dev/null | wc -l) mg3 $(ls $D/mg3_mg_lightvae_v2/*.mp4 2>/dev/null | wc -l) $(du -sh $D | cut -f1) $(date -u +%H:%M:%S)"
