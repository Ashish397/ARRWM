# Generation settings, panel-64 external comparison (random-command set) — state of 2026-12-20 21:50 UTC

Previous versions: matched_settings_dec20_1700.md, matched_settings_dec19.md. Scope (user, Dec-20): random held commands only (the source-action
set is dropped); 60-s rollouts; 32 contexts per model (contexts32.txt in ../gen32/code; sekai-seoul replaces the night clip sekai-walk-05).
Commands: ten 6-s segments from {F, FL, FR, L, R, N}, fixed per context (sched.py, sha256 of the context id); every model gets the same schedule
for a context, translated to its own interface. Start: the canonical 33-frame seed (832x480, 20 fps) ending at the boundary frame; single-image
models get the boundary frame.

Rule for settings: models that are in paper 1 (Action Forcing) run with paper 1's PRODUCTION job settings (read from the job scripts / runners, not the
paper text); DreamX and SANA-WM (not in paper 1) use the calibration below. Turn criterion (paper 1): Pi3X camera yaw over a 6-s held command, 8
rollouts per side, matched if median |yaw| in 25-50 deg and >= 6 of 8 in 12.5-100 deg. Ours: 33.6 deg left / 30.7 deg right.

| Model | Where the setting comes from | Turn / motion setting | Prompt | Departures from the source setting (to disclose) | Videos |
|---|---|---|---|---|---|
| Ours (flagship s800) | paper 2 | steer 0.75, throttle 0.5; unpinned (seed chunks 3, kv 7, sink 0) | none (neutral embedding) | - | out/ours_ms075 |
| LingBot-World 2.0 1.3B causal-fast | paper 1 lb_common.sh + lingbot_runner_tm.py | yaw step left 0.60 / right 1.20 deg/frame, translation 0.25, seed 1 | "A first-person view of an outdoor environment." (paper 1's) | none (GH200; metadata json records the runner default 0.75, the applied steps are 0.60 / 1.20) | out/isambard_gen32/lingbot (32) |
| Matrix-Game 3.0 | paper 1 gen_matched.sbatch / matrixgame3_runner.py | mouse left 0.040 / right 0.030, 3 steps, seed 42 | paper 1's delivery-robot sentence | light VAE mg_lightvae_v2 + T5 on CPU (paper 1: Wan VAE on a 96 GB card, does not fit 32 GB). Measured in this configuration: 25.0 deg left / 25.7 right (lower edge of the band); Wan VAE on GH200: 31.5 / 28.5 | out/mg3_p1cap |
| ABot-World-0-5B-LF | paper 1 abot_panelA.sbatch / abot_runner.py | binary keys (no magnitude), seed 42, no ref views | "\| unknown \| " + paper 1's delivery-robot sentence | taew2_2 decoder (vendor streaming default; paper 1's full Wan2.2 decoder runs out of memory on 32 GB) | out/abot_p1cap |
| minWM 1.3B (reference) | paper 1 minwm_full.sbatch / minwm_runner.py | translation 0.32 and yaw 3.0 deg per latent, 13 real frames -> 4 seed latents, DMD stage | neutral sentence | prompt: paper 1's delivery-robot sentence draws a third-person robot/vehicle on the non-robot contexts (3 of 3 viewed; out/minwm_p1prod) - same failure and same fix paper 1 applied to LingBot | out/minwm_p1step_neutral |
| YUME 1.5 5B | paper 1 yume_full.sbatch (vendor sample_5b.py) | caption control, turn level 4, 4 Euler steps, seed 43, paper 1 clause wording | FINAL (user 2026-12-21): prefix + clauses + vendor tail + the FIXED scene sentence "A first-person view of an outdoor environment." (same as LingBot) for every context. NOT the release default: the vendor script, when given no prompt, writes a separate per-context caption of each seed image with InternVL3-2B (bespoke per context, automatic); no other model gets a per-context scene description, so it is not used | (a) 33 real frames as history; (b) 5090 low-memory flags (block swap, bf16, T5 on CPU) | 28 on Isambard panel64_calib_dec20/gen32/yume + 4 local pilots (isambard_calib/yume_p1video x3, yume_p1video/frodobots-u31) |
| DreamX-World 5B | my calibration (not in paper 1) | yaw left 1.0 / right 0.9 deg/frame (release 1.5 -> 53.3 / 59.8 deg): 35.9 / 40.5 deg | neutral sentence | - | out/isambard_gen32/dreamx (2) + out/dreamx_gen32 |
| SANA-WM streaming 2.6B | my calibration (not in paper 1) | rotation 0.4 deg/frame (release 0.6 -> 56.8 / 52.1 deg): 39.4 / 35.3 deg; translation 0.025 (release; forward NOT matched: 658 vs band 783-1554; 0.2 breaks the 60-s rollout) | neutral sentence | 4-bit weights, refiner window 7 (to fit 32 GB) | out/sana_pilot60_r0.4_t0.025 |

60-s command following on the 4 pilot contexts (right way / wrong way / no turn of 32 turn segments; flow readout, follow_count.py):
ours 32/0/0; LingBot 30/1/1; Matrix-Game 3.0 (this configuration) 26/0/6; ABot 29/1/2; minWM (this configuration) 26/0/6; DreamX 31/0/1; SANA-WM 31/0/1;
YUME (captioner) 30/2/0. These are setup checks, not results.

Caption tests on the 4 pilot contexts (robot sentence vs neutral): Matrix-Game 3.0 26/0/6 vs 27/0/5 and 6-s yaw 25.0/25.7 vs 25.2/24.1 (no difference);
ABot 29/1/2 vs 26/3/3; minWM robot sentence -> third-person robot drawn.

YUME scene description, paired check (4 pilot contexts, same schedule and seed 43; out/yume_capAB vs the fixed-sentence videos; sheets out/sheets_gen32/yume_ab_{1,2}.png):
fixed sentence -> the rollout turns into a different place or season by 20-40 s in 4 of 4 contexts; per-image caption -> the seed scene is held for 60 s in 4 of 4.
Following 32/0/0 (median steer 2792) fixed vs 30/2/0 (2246) captioner. Rule written before the run (independent reviewer): regenerate if the captioner helps in >= 3 of 4 -> regenerated.
The 28 fixed-sentence videos were deleted locally on 2026-12-21 (user request); a copy remains on Isambard (panel64_calib_dec20/gen32/yume) until access is renewed. Second independent read of the sheets agreed (regenerate).
FINAL DECISION (user, 2026-12-21 ~15:00 UTC): YUME uses the FIXED sentence ("A first-person view of an outdoor environment.", the same scene sentence LingBot gets) for all 32, not the per-image caption - reason: the other models do not get per-scene prompts. The table row above (captioner) is superseded for the final set.
Final YUME set = the 28 already generated on Isambard (panel64_calib_dec20/gen32/yume; gen1_yume.sbatch, seed 43, 34 segments) + the 4 local pilot videos (out/isambard_calib/yume_p1video x3, out/yume_p1video/yume_frodobots-u31_S.mp4). No regeneration. The 28 are NOT on this machine yet (Isambard login expired) - fetch when renewed.
To disclose: this departs from YUME's release default (sample_5b.py captions the image when no prompt is passed) and from paper 1 (yume_full.sbatch ran the captioner); with the fixed sentence the rollout left the seed scene in 4 of 4 pilot contexts. out/yume_capAB (4 captioned) kept as the paired evidence. Captioned regeneration (queue_dec21a) is held off by out/gen32_STOP_yume.

ABot scene check (2026-12-21, sheet out/sheets_gen32/abot_ab.png; rows = neutral sentence then paper 1 robot caption, 4 pilot contexts): ABot leaves the seed scene
for a game-like world within 6-12 s in 4 of 4 contexts under BOTH captions (neutral -> desert / third-person character; robot caption -> street with cars).
The caption is not the cause, so paper 1's caption stays (unlike YUME, where the release default per-image caption fixed it).

Not verified: that the 8 FrodoBots contexts' rides were excluded from the flagship's training (rests on the user's statement).


Hold-out (user, 2026-12-21): the user verified personally that the 8 FrodoBots panel rides were excluded from the flagship's training.
Ablations on this panel (user, 2026-12-21): Gaussian, no TN, no CARN, MSE ODE at step 800, same schedule, seed 0 and steer 0.75 as ours (queue_dec21d.sh -> out/abl_<arm>/). MSE ODE arm = mseode_b4_s800 (1 node, batch 4), used as the ODE ablation (user: to be replaced later).