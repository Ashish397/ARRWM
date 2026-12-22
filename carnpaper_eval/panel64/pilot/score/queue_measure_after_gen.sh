#!/bin/bash
# After all generation (queue_dec21e -> yume 2 -> ablations): rebuild the generated-video manifest (all 8 models incl. the 32
# fixed-sentence Yume, and the 4 ablations) and run the scorer's measures on every video (skips finished ones).
S=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/score; P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 30; done
[ -e $P/out/gen32_STOP_all ] && exit 0
cd $S && /home/ashish/miniconda3/envs/flash/bin/python - <<'PYEOF'
import os
P="/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/out"; B="/home/ashish/ARRWM_data/panel64_candidates_dec19"
ctx=[l.split()[-1] for l in open(f"{B}/gen32/code/contexts32.txt") if l.strip()]
pat={"ours":"ours_ms075/ours_{c}_S.mp4","minwm":"minwm_p1step_neutral/minwm_aligned32_{c}_S.mp4","lingbot":"isambard_gen32/lingbot/lingbot_{c}_S.mp4",
     "abot":"abot_p1cap/abot_{c}_S.mp4","mg3":"mg3_p1cap/mg3_{c}_S.mp4","dreamx":"dreamx_gen32/dreamx_{c}_S.mp4","sana":"sana_pilot60_r0.4_t0.025/sana_{c}_streaming.mp4",
     "yume":"yume_fixed32/yume_{c}_S.mp4"}
for a in ["gauss","notn","nocarn","mseode"]: pat["abl_"+a]=f"abl_{a}/abl_{a}_{{c}}_S.mp4"
L=[]
for m,p in pat.items():
    for c in ctx:
        f=f"{P}/{p.format(c=c)}"
        if m=="dreamx" and not os.path.exists(f): f=f"{P}/isambard_gen32/dreamx/{c}_S_seeds_seed65_{c}_f0.mp4"
        if os.path.exists(f): L.append(f"gen {m} {m}_{c} {f}")
open("manifest_gen_full.tsv","w").write("\n".join(L)+"\n"); print("manifest", len(L))
PYEOF
$P/capped.sh 24G $S/test/mem_measure.txt /home/ashish/miniconda3/envs/flash/bin/python measure_all.py manifest_gen_full.tsv 2>&1 | grep -E 'MEASURED|Error|Traceback|CAPPED|manifest' >> $S/test/measure_gen_full.log
echo "$(date -u +%H:%M:%S) MEASURE_GEN_FULL_DONE" >> $S/test/measure_gen_full.log
