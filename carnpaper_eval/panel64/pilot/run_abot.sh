#!/bin/bash
# usage: run_abot.sh <out dir> <context> ; env ABOT_VAE, ABOT_SECONDS, PILOT_TRACE_EVERY
B=/home/ashish/ARRWM_data/panel64_candidates_dec19; O=$1; c=$2; mkdir -p $O
PR=${ABOT_PROMPT_TEXT:-"| unknown | a first-person view of an outdoor environment."}; te=$B/pilot/out/abot_text_$(printf "%s" "$PR" | sha256sum | cut -c1-12).pt
[ -s $te ] || ( cd $B/vendor_abot && ABOT_PROMPT="$PR" TOKENIZERS_PARALLELISM=false /home/ashish/miniconda3/envs/flash/bin/python $B/pilot/abot_text_embed.py $te ) > $O/log_text.txt 2>&1
export ABOT_TE_CACHE=$te
cd $B/vendor_abot && ABOT_ROOT=$B/vendor_abot AF_ROOT=/home/ashish/ARRWM ABOT_OUT=$O PILOT_CTX=$c PILOT_SEED_PNG=${ABOT_SEED_PNG:-$B/timing/stage/frame32/seed65_${c}_f0.png} \
  ABOT_PROMPT="$PR" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
  /home/ashish/miniconda3/envs/flash/bin/python $B/pilot/abot_pilot.py /home/ashish/ARRWM/code_release/baselines/abot_runner.py > $O/log_$c.txt 2>&1
