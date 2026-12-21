# Dec-16 speed flags (user: "Turn training videos off entirely please then. Get it down as much as you can.";
# "the run still needs to weigh up to the no-CARN run, so it needs to be technically the same, just the chaff removed";
# "Anything less than 0.1h don't remove it please").
# Source AFTER setting AD_EXTRA_MORE and BEFORE `exec bash .../tn_ad_proll_dec11.sbatch`. Later dotlist keys win, so
# these override any earlier sample_interval etc. Nothing here changes the training maths:
#   max_steps=800                 run length (user: "we can run to step 800"); no schedule reads max_steps
#   sample_interval=0             training videos off (eval videos are made afterwards from the checkpoints)   ~-0.8 h with the next
#   sample_7chunk_enabled=false   the 7-chunk eval rollout that went with each training video
#   checkpoint_single_write=true  write each ~47 GB checkpoint once instead of write + reload + rewrite (same contents)  ~-0.12 h
# Kept as before (each saves < 0.1 h, so the user wants them left on): GAN-gradient telemetry, texture tripwire,
# memory audit, checkpoint_interval=100, update guard every 20 steps.
export AD_EXTRA_MORE="${AD_EXTRA_MORE:-} max_steps=800 sample_interval=0 sample_7chunk_enabled=false checkpoint_single_write=true"
