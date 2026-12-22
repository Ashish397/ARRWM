#!/bin/bash
# ABot-World sanity: (a) the vendor's own example image with its reference views and its web-demo default prompt; (b) our Sekai seed with that same prompt.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; VP="A realistic outdoor world scene with a navigable path, natural lighting, detailed ground texture, and stable forward motion."
ABOT_PROMPT_TEXT="$VP" ABOT_SEED_PNG=/home/ashish/ARRWM/third_party_ro/ABot-World/web_client/datasets/images/example.png ABOT_REF_DIR=/home/ashish/ARRWM/third_party_ro/ABot-World/outputs/ref_image_cache/0bc1aae5a761e796 ABOT_VAE=taew2_2 ABOT_SECONDS=30 $P/run_abot.sh $P/out/abot_demo abot-demo
grep -E "abot-pilot\] (DONE|ref_dir)|Error" $P/out/abot_demo/log_abot-demo.txt | cut -c1-200
ABOT_PROMPT_TEXT="$VP" ABOT_VAE=taew2_2 ABOT_SECONDS=60 $P/run_abot.sh $P/out/abot_vprompt sekai-walk-02
grep -E "abot-pilot\] DONE|Error" $P/out/abot_vprompt/log_sekai-walk-02.txt | cut -c1-160
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/tune_abot.csv abot_demo_image:abot-demo:$P/out/abot_demo/abot_abot-demo_S.mp4:1 abot_vendor_prompt:sekai-walk-02:$P/out/abot_vprompt/abot_sekai-walk-02_S.mp4:1 2>&1 | grep -v Warn | tail -1
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_table.py $P/out/tune_abot.csv $P/out/verify_abot.csv | grep -E "abot|model"
for v in abot_demo/abot_abot-demo_S abot_vprompt/abot_sekai-walk-02_S; do nice ffmpeg -v error -y -i $P/out/$v.mp4 -vf "fps=1/5,scale=320:-1,tile=6x2" -frames:v 1 $P/out/$v.sheet.jpg; done
echo ABOT_DEMO_DONE
