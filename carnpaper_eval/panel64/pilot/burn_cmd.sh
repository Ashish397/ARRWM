#!/bin/bash
# Burn the pilot command schedule into a rollout video for viewing (960 px wide, x264). No scoring.
# usage: burn_cmd.sh <label> <context id> <real frames before generation starts> <in.mp4> <out.mp4>
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; PY=/home/ashish/miniconda3/envs/flash/bin/python
vf=$($PY - "$1" "$2" "$3" <<PYEOF
import sys; sys.path.insert(0,'$P'); import sched
lab,c,ctx=sys.argv[1],sys.argv[2],int(sys.argv[3]); o=ctx/16.0
N={"F":"FORWARD","FL":"FORWARD + LEFT","FR":"FORWARD + RIGHT","L":"TURN LEFT","R":"TURN RIGHT","N":"STOP"}
f="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; b="x=(w-text_w)/2:y=h-58:fontsize=34:box=1:boxcolor=black@0.6:boxborderw=8"
p=["scale=960:-2", f"drawtext=fontfile={f}:text='{lab}  {c}':x=16:y=14:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6"]
if ctx>1: p.append(f"drawtext=fontfile={f}:text='REAL START FRAMES':{b}:fontcolor=white:enable='lt(t,{o})'")
S=sched.schedule(c)
for k,s in enumerate(S):
    end = 9999 if k==len(S)-1 else o+k*6+6
    p.append(f"drawtext=fontfile={f}:text='{N[s]}':{b}:fontcolor=yellow:enable='gte(t,{o+k*6})*lt(t,{end})'")
print(",".join(p))
PYEOF
)
ffmpeg -loglevel error -y -i "$4" -vf "$vf" -c:v libx264 -crf 25 -preset medium -pix_fmt yuv420p -an "$5" && echo "BURNED $1 $2 $(stat -c %s "$5")"
