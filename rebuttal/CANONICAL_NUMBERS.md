# Canonical rebuttal numbers (2026-10-31)

**SUPERSEDED IN PART 2026-12-09: conjuration is branch A only for every model; see the section at the end. Joint pass (one-seat) is now Ours 57.5, minWM 58.3.**

Protocol for every headline number (user decision 2026-10-31): per-axis PCA direction test, ORB>600 stillness,
ONE-SEAT references (one reference seat per model family), 240 feature-valid rollouts. Submitted-reference numbers are
kept below only for reference; do not quote them as headlines. Turn-matched: WorldCam, Astra, MG3. Others at released settings. WorldPlay dropped.
Flow, pose and one-seat references are robustness checks only and are labelled as such wherever quoted.

| Model | Direction % | Backward % (B, BR, BL) | Legitimacy % | One-seat legitimacy % | Ours minus model, submitted [95% CI] |
|---|---|---|---|---|---|
| Ours | 98.8 | 97.8 | 71.7 | 57.1 | — |
| minWM | 77.5 | 71.1 | 59.2 | 56.7 | +12.5 [-1.7, 26.7] n.s. (one-seat +0.4 n.s.) |
| MG3 (matched) | 67.5 | 85.6 | 46.2 | 45.8 | +25.4 [15.8, 35.4] (one-seat +11.2 [-0.4, 23.3] n.s.) |
| Yume | 70.8 | 24.4 | 34.6 | 32.5 | +37.1 [27.9, 45.8] |
| WorldCam (matched) | 68.8 | 38.9 | 33.3 | 31.2 | +38.3 [26.7, 49.2] |
| LingBot v2 | 86.2 | 95.6 | 25.4 | 22.1 | +46.2 [36.7, 55.8] |
| Astra (matched) | 50.8 | 28.9 | 15.0 | 14.6 | +56.7 [47.5, 65.4] |
| ABot | 86.7 | 70.0 | 15.0 | 13.3 | +56.7 [47.5, 65.0] |
| MG2 | 90.8 | 77.8 | 2.5 | 2.1 | +69.2 [60.0, 77.5] |
| No-Critic | 14.2 | — | 9.2 | 8.8 | +62.5 [51.7, 72.9] |

Robustness (ours): direction under flow 98.3, pose 97.9. Flow/pose agree with PCA verdicts 91-92% (13-model panel).
Context bootstrap: 30 contexts, 20,000 reps, numpy default_rng(0).

## Headline (one-seat references): ours minus model [95% CI]
minWM +0.4 [-14.2, 15.0] n.s.; MG3 matched +11.2 [-0.4, 23.3] n.s.; Yume +24.6 [15.0, 34.2]; WorldCam matched +25.8 [15.0, 35.8];
LingBot v2 +35.0 [24.2, 45.8]; Astra matched +42.5 [32.9, 51.7]; ABot +43.8 [33.8, 53.8]; MG2 +55.0 [44.6, 65.0].
No-Critic (SUPERSEDED 2026-12-09 for reloc/HF, see the sole-seat ablation section below; pca8-seat values were reloc 1.2, HF 17.5):
control failure 85.8% (per-axis, 240; Default 1.2%), style 0.0, geom 2.5, reloc 1.7, conj 0.0, HF 14.6, legitimacy 8.8% (21/240) [branch A, see below].
Paper uses the per-axis pair 1.2% -> 85.8% (user decision 2026-12-08); the submitted 0.4% -> 77.3% is old-protocol only.

## Ablations: sole-seat rule (user decision 2026-12-09)
Each variant of ours is our family's only reference seat when it is scored, so no variant is compared with another variant of ours
(matches the paper's "Family-balanced reference" text). Relocation and HF from grids/eval/out/final_flags_v2.csv; control
(per-axis, ORB>600), style, geometry and conjuration unchanged. All rates over the 240 feature-valid rollouts (not the old active
population). Script: paper1_revision/new_figs_tables/ablation_soleseat.py -> ablation_soleseat.csv. Default and externals are
identical to the canonical flags (57.1 unchanged). Replaces the pca8-seat ablation values (legit_v2_scored.csv).

| Variant | Relocation % | HF % | Legitimacy % (n/240) | was (pca8 seat): Reloc / HF / Legit |
|---|---|---|---|---|
| Default | 20.0 | 16.2 | 57.1 (137) | same |
| pca4 | 27.9 | 21.7 | 42.1 (101) | 17.5 / 25.8 / 42.9 |
| pca2 | 24.6 | 28.3 | 32.9 (79) | 18.3 / 39.2 / 29.2 |
| Batch64 | 17.1 | 13.8 | 54.2 (130) | 10.8 / 15.8 / 57.1 |
| Batch16 | 40.8 | 44.6 | 22.1 (53) | 31.7 / 55.0 / 20.0 |
| No Action Tokens | 29.2 | 28.7 | 32.5 (78) | 18.8 / 36.7 / 32.5 |
| No AdaLN | 25.0 | 50.0 | 12.9 (31) | 24.2 / 57.1 / 10.4 |
| No Critic | 1.7 | 14.6 | 8.8 (21) | 1.2 / 17.5 / 8.8 |

## Conjuration = branch A only (user decision 2026-12-09) — supersedes the joint-pass numbers above
The July fleet (our variants, minWM, other July baselines) had been scored with detector branch B on; later models (turn-matched
clips, LingBot v2, ABot, MG3) with the released code (USE_BRANCH_B = False), so the column mixed rules. All 19 branch-B flags
(grids/eval/out/popin_fleet_all/popin_fleet_all.csv, branch == B) are single-event, so dropping them is exact; 17 fall in the
240 feature-valid set. Script: paper1_revision/new_figs_tables/branchA/apply_branchA.py (updates master.csv; backup in
paper1_revision/backups/branchA_*). No Critic conj from grids/eval/out/nocritic_conj_rerun (branch A): 0/240.
One-seat joint pass (n/240): Ours 57.5 (138), minWM 58.3 (140); other externals unchanged.
Conjuration: Ours 0.0, minWM 14.2 (34/240). Fleet: 43/3,840 flagged; our eight variants 3/1,920; other seven externals 6/1,680.
Ablations (sole seat), conj / joint: Default 0.0/57.5, pca4 0.4/42.1, pca2 0.0/32.9, Batch64 0.0/54.6, Batch16 0.4/22.1,
No Act Tok 0.0/32.9, No AdaLN 0.4/13.8, No Critic 0.0/8.8.
Bootstrap (30 contexts, 20,000 reps, rng 0), ours minus model: minWM -0.8 [-15.4, +13.8] n.s.; MG3 matched +11.7 [0.0, +23.3] n.s.;
Yume +25.0 [15.4, 34.6]; WorldCam matched +26.2 [15.4, 36.7]; LingBot v2 +35.4 [25.0, 45.8]; Astra matched +42.9 [33.3, 52.1];
ABot +44.2 [34.2, 54.2]; MG2 +55.4 [45.4, 65.4].
Threshold sweep (21 one-seat settings; branchA/sweep_branchA.py): Ours 54.6-59.6; minWM 55.4-60.8 under quality thresholds,
39.2-70.0 under near-stasis; Ours significantly ahead of six baselines in 21/21, MG3 in 9/21, minWM in 0/21; minWM significantly
ahead of Ours in 1/21 (near-stasis x1.25: -12.5 [-24.6, -0.4]).

## Left-turn recalibration for Astra and Matrix-Game 3.0 (2026-12-09, peer-confirmed final)
L/FL/BL regenerated at left-calibrated scales (Astra presets x0.85, median 32 deg on calib contexts 1,7,16,23; MG3 mouse 0.040,
median 43 deg); right-hand scales unchanged (Astra x0.53, MG3 0.030). WorldCam not re-matched (stays right-calibrated).
Swapped into master.csv by paper1_revision/new_figs_tables/branchA/apply_left.py (non-left rows verified identical).
With branch A: Astra control fail 49.2 -> 44.2, joint 14.6 -> 17.9; MG3 control fail 32.5 -> 17.9, joint 45.8 -> 54.2.
Bootstrap ours minus model: MG3 +3.3 [-8.3, +15.0] n.s.; Astra +39.6 [+29.6, +49.6]; others as in the branch-A section.
Sweep (branchA/sweep_branchA_left.py): Ours significantly ahead of six baselines 21/21, MG3 0/21, minWM 0/21; minWM ahead 1/21.
Direction pass PCA/flow/pose (pose n): Astra 55.8/54.2/54.3 (208); MG3 82.1/83.8/83.3 (228). Pi3X no pose: 127/1,920 baseline rollouts (130 after the WorldCam left re-cal, see below).
Near-static: Astra 35, MG3 38. Median turn (Pi3X, six turning commands): Astra 45, MG3 34. Normalised readout: Astra 45.0, MG3 17.5.


## Readout checks requested by reviewers (2026-12-09; paper1_revision/new_figs_tables/readout_extra/readout_extra.py)
Existing rollouts and canonical flags only (master.csv for Table-3 models, ablation_soleseat.csv for ablations); no generation.
No Critic, Farneback flow (rebuttal/analysis/flow/nocritic_20261209): direction pass 16.7% (PCA 14.2%), 240 rollouts, 165 near-static.
  Among its 75 moving rollouts: flow 53.3%, PCA 45.3%. Default among its 239 moving rollouts: PCA 99.2%. No Critic Pi3X: not run.
Joint pass with Pi3X as control readout (quality flags unchanged; unreadable non-static rollouts = failures / excluded):
  Default 57.1/57.1 (0 unreadable), minWM 58.3/58.3 (0), MG3 54.2/57.0 (12), Yume 33.3/34.3 (7), WorldCam 27.1/27.1 (0),
  LingBot 22.5/23.3 (8), Astra 16.7/19.2 (32), ABot 13.3/15.2 (30), MG2 2.1/2.5 (38).
  Ablations (unreadable = fail): pca4 42.1, pca2 32.9, Batch64 54.6, Batch16 21.7, NoActTok 32.1, NoAdaLN 15.0.
  Default minus model (unreadable = fail; context bootstrap 30 ctx, 20,000 reps, rng 0): minWM -1.2 [-15.8, +13.8];
  MG3 +2.9 [-8.8, +15.0]; Yume +23.8 [+13.8, +33.8]; WorldCam +30.0 [+19.2, +40.0]; LingBot +34.6 [+23.8, +45.4];
  Astra +40.4 [+30.4, +50.4]; ABot +43.8 [+33.8, +53.8]; MG2 +55.0 [+44.6, +65.0].
Quality-by-motion bins: computed but NOT for use (user 2026-12-09: quality instruments too uncertain, motion bins over-read).
No Critic Pi3X pose (Isambard job 9218841, pose_run.py unchanged; rebuttal/analysis/pose/nocritic_20261209/pose_nocritic_pi3x.csv):
  Pi3X read all 256 rollouts (240 scored). Direction pass 16.2% (PCA 14.2, flow 16.7); among its 75 moving rollouts 52.0%.
  Joint pass with Pi3X control: 11.2% (PCA 8.8). Earlier line "No Critic Pi3X: not run" is superseded.

## WorldCam left-turn recalibration (2026-12-09; user request via paper-2 agent; supersedes WorldCam numbers above)
L/FL/BL regenerated at WC_STEPR 0.30 deg/frame (from 0.30/0.35/0.40 on calib contexts 1,7,16,23 x {L,FL}; median 35 deg); right 0.22 unchanged.
Swapped into master.csv by new_figs_tables/branchA/apply_left_worldcam.py (non-left rows identical); motion.csv rebuilt.
WorldCam (branch A, one seat): style 3.8, geom 43.8, reloc 25.8, conj 0.8, HF 12.9, control fail 31.2 -> 29.6, joint 31.2 -> 27.9.
Control fail by command: F 10, B 93, L 27->7, R 7, FL 20->17, FR 3, BL 60->70, BR 30. Near-static 35 -> 27. Median turn (Pi3X) 24 -> 30.
Default minus WorldCam: +29.6 [+17.5, +41.2] (was +26.2 [+15.4, +36.7]); other intervals unchanged.
Sweep (branchA/sweep_branchA_left_wc.py): conclusions unchanged; Default significantly ahead of WorldCam 21/21 (lead 27.9-34.6).
Readouts PCA/flow/pose (pose n): 70.4 / 65.0 / 69.2 (237). Normalised-resolution control fail 29.6 -> 35.4 (was 31.2 -> 38.8).
Pi3X joint pass: 24.6 (unreadable = fail) / 24.9 (excluded), 3 unreadable; Default minus WorldCam (Pi3X) +32.5 [+20.8, +43.8].
Pi3X no pose (non-static, all 8 baselines) after WorldCam left re-cal: 130/1,920 (WorldCam 3 new; MG2 38, Astra 32, ABot 30, MG3 12, LingBot 8, Yume 7, minWM 0).

## Robustness of the joint pass rate to the quality instruments (2026-12-09; new_figs_tables/robustness/robustness.py)
Canonical HF rule reproduced exactly for every panel member before the change. Existing flags and blur scores only.
HF leave-self-out (scored model's own column dropped from the reference median; MG3, LingBot, ABot not panel members, unchanged):
  joint pass Default 57.5 -> 55.4, minWM 58.3 -> 57.1, MG3 54.2, Yume 32.5 -> 32.1, WorldCam 27.9 -> 27.5, LingBot 22.1,
  Astra 17.9 -> 17.5, ABot 13.3, MG2 2.1; ablations pca4 39.2, pca2 30.8, Batch64 52.1, Batch16 17.5, NoActTok 30.0, NoAdaLN 11.7.
  Default minus model: minWM -1.7 [-16.2, +13.3], MG3 +1.2 [-10.0, +12.9], Yume +23.3 [+13.8, +32.9], WorldCam +27.9 [+16.2, +39.6],
  LingBot +33.3 [+22.9, +43.8], Astra +37.9 [+27.9, +47.9], ABot +42.1 [+32.5, +51.7], MG2 +53.3 [+43.3, +62.9].
Drop-one-check joint pass (style / geom / reloc / conj / HF dropped): Default 57.5 / 65.0 / 67.5 / 57.5 / 70.0;
  minWM 58.8 / 59.6 / 59.2 / 67.9 / 62.1; MG3 54.2 / 66.7 / 55.8 / 54.2 / 57.9.
  Default minus minWM: -1.2 [-15.8,+13.3] / +5.4 [-9.6,+20.4] / +8.3 [-4.6,+21.7] / -10.4 [-24.6,+4.2] / +7.9 [-8.3,+23.8], none significant.
  Default minus MG3: +3.3 / -1.7 / +11.7 [+0.4,+22.5] significant / +3.3 / +12.1 [-0.4,+24.6]. Other six baselines: significantly below Default whichever check is dropped.

## Human direction study on generated rollouts (2026-12-10; paper1_revision/human_direction/study, score.py)
Method: five non-expert annotators, blind to model and command. 235 rollouts drawn at random (Default 71, No Critic 64,
minWM 50, Yume-1.5 50). Each rollout: three 1-s looping windows (last 16 generated frames of each third), each labelled by a
different person: forward/backward and turn, each with two strengths, "not moving/turning", "can't tell". Rollout sign per
axis = 2-of-3 majority; pass = every commanded axis has the commanded sign (same rule as the readout sign test).
30 unannounced real-footage check clips per person (agreed by all three App. B labellers): accuracy 94.3-97.1%, nobody excluded.
Human pass rate [95% Wilson]: Default 63.4 [51.8, 73.6]; minWM 64.0 [50.1, 75.9]; Yume-1.5 66.0 [52.2, 77.6]; No Critic 9.4 [4.4, 19.0].
Readout pass on the same rollouts (PCA / flow / Pi3X): Default 100.0 / 98.6 / 100.0; minWM 80.0 / 78.0 / 80.0;
  Yume 66.0 / 66.0 / 74.0; No Critic 10.9 / 14.1 / 12.5.
Human vs readout agreement, percent (kappa), PCA / flow / Pi3X: Default 63.4 (0.00) / 62.0 (-0.03) / 63.4 (0.00);
  minWM 56.0 (-0.06) / 58.0 (0.00) / 56.0 (-0.06); Yume 96.0 (0.91) / 88.0 (0.73) / 84.0 (0.62); No Critic 89.1 (0.40) / 85.9 (0.32) / 87.5 (0.36).
Default minus No Critic (context bootstrap, 28 contexts, 20,000 reps): +57.9 [+43.0, +71.5].
Between people (25 rollouts with an independent second set): rollout verdict 92.0% (kappa 0.84); window sign throttle 90.4% (0.84),
  turn 93.2% (0.89), 73 windows. "Can't tell": 0.0-2.9% of windows per model.
By command type, human pass: single-axis (F, B, L, R): Default 35/35, minWM 24/25, Yume 22/25, No Critic 5/32;
  diagonals: Default 10/36 (BL 0/12, BR 6/7, FL 1/9, FR 3/8), minWM 8/25, Yume 11/25, No Critic 1/32 (r23_FR; corrected 2026-12-10, was wrongly 0/32).
Default diagonals: forward/backward seen the right way in 94/97/100% of windows 1/2/3; turn seen the right way 33/56/6%.
  Pure turns: turn seen 94/100/89%. minWM misses the throttle part of diagonals (seen 44/28/28%); Yume misses the throttle on BL/BR.
Turn over time (Farneback affine flow, 0.125-s pairs, median turn toward the commanded side per second, study rollouts;
  human_direction/turn_over_time): Default pure L/R 0.12-0.20 throughout; FL 0.04-0.07, BL 0.04-0.08, FR 0.08->0.03 (s6),
  BR 0.08-0.16. No ramp-up from zero: the diagonal turn is present from second 1 at about a third to a half of a pure turn.
Readout turn size (master.csv, median |g1|): Default FL 0.354, FR 0.523, BL 0.310, BR 0.507; L 0.685, R 0.674.
  Diagonal commands are (0.354, 0.354); pure turn commands 0.5.

## Forward-plus-turn motion in real FrodoBots footage (2026-12-10; human_direction/data_diagonals)
62 real clips, 6,200 chunks of 0.6 s, CoTracker-PCA per chunk (|readout| > 0.1): forward + turn 49.1% of footage, forward only 17.2%,
  still 25.8%, turn only 5.6%, backward + turn 1.7%, backward only 0.6%.
App. B labellers marked a turn, by PCA turn size, driving forward vs turning on the spot: 0.20-0.35: 13% vs 59%;
  0.35-0.50: 23% vs 80%; 0.50-0.70: 40% vs 85%; >= 0.70: 78% vs 92%.
Gyroscope agrees on turn direction (forward vs on the spot): 0.35-0.50: 63% vs 86% (median |gyro| 5.8 vs 10.8);
  0.50-0.70: 76% vs 82% (12.4 vs 17.8); >= 0.70: 90% vs 91%. Gyro noise floor (|PCA turn| < 0.1): agreement 49-57%, |gyro| 3.6-4.3.
  Gyro present on 3,343 of 6,200 chunks.
Human judgements against the commanded direction (primary windows, commanded axes only; 2026-12-10, verified by the coordinator):
  Default 0/321, minWM 0/225, Yume-1.5 15/225, No Critic 31/288.
No Critic config (configs/causal_lora_diffusion_teacher_v14e_nocritic.yaml): critic trained as in Default (action_critic_enabled,
  2 updates per step) with generator_action_z_guidance_weight 0.0; teacher and critic run, so compute matches (862 vs 857 GPU-h).
Reverse motion: 632 of 60,632 distinct training windows = 1.04% (code_release/docs/DECISIONS.md); "about 1%", not "less than 1%".

## Facts for reviewer questions (2026-12-10, from code and data; verified by the coordinator)
Test cities. The 32 benchmark contexts (analysis/eval_final/phaseA_windows.json, selected by
code_release/selection/select_unseen_windows.py from rides never in the training manifest) share no ride with the
2,577 training rides. Cities from code_release/assets/ride_attrs.json: training rides are in 11 cities (Blekinge 495,
Wellington 553, Perth 458, Madrid 326, Rome 314, Stockholm 193, Auckland 187, Vancouver 20, Brighton 16, Adelaide 8,
Vienna 7). Test contexts: Wuhan 10, Manila 9, Taipei 6, Muncie 5, Fort Pierce 1, Stockholm 1. The two wet-lens contexts
(r11, r21) are both Wuhan, so of the 30 scored contexts (240 rollouts) 29 come from five cities absent from training
(Wuhan 8, Manila 9, Taipei 6, Muncie 5, Fort Pierce 1) and 1 from Stockholm (a training city, different ride).
Critic loss and noise level. L_act is applied at every training noise level: timesteps are drawn uniformly from the
scheduler's training timesteps, shared within each 3-frame block, with no restriction; the critic receives the block's
timestep (trainer/causal_diffusion_teacher_train.py, _sample_timesteps and _compute_action_critic_losses).
Relocation matching rule. Per command: each rollout's six-second endpoint is matched against the six-second endpoints
of the eligible reference models for the same context under the same command, plus four real frames of that context's
conditioning span (reference pack keyed context_command, grids/eval/out/reloc_reference_pack_3000.npz;
grids/eval/nocritic_reloc_v2.py).
Reverse windows: per the author, found by scanning through the training rides (no telemetry or recorded commands).

## Near-static rule against people (2026-12-10; paper1_revision/human_direction/stillness_check/stillness_check.py)
Human study, 235 rollouts, primary windows; a rollout is human-still when both questions are answered "not moving / not
turning" in at least 2 of its 3 windows. Near-static rule: ORB/RANSAC inliers first vs 6-s frame > 600.
All 235: people still 36, rule near-static 56, both 33; agreement 88.9%; AUC of the inlier count for human-still 0.967.
(Commanded axes judged not moving: people 40; agreement 87.2%; AUC 0.939.)
By model (rule near-static / people still / both): Default 0/0/0 (agreement 100%); minWM 10/2/0 (people saw motion in
all 10 rollouts the rule calls near-static; agreement 76.0%); No Critic 45/34/33 (agreement 79.7%, AUC 0.922);
Yume-1.5 1/0/0 (98.0%). The rule is stricter than people on minWM, so it overstates minWM's control failure, if anything.

## Two-point dose-response for Default under pose and people (2026-12-10; paper1_revision/human_direction/dose_two_point/)
Pi3X readable on all 240 Default rollouts. Turn toward the commanded side, median degrees over 6 s:
pure L 52.8, R 55.8 (command 0.5); diagonals (turn component 0.354): FL 17.7, BL 18.1, FR 28.3, BR 48.4.
Every diagonal turns less than the pure turn on its side (4 of 4), so pose turning grows with the commanded turn size.
Ratio diagonal / pure (commanded ratio 0.71): right 0.69, left 0.34. Left diagonals under-turn physically;
these are the diagonals people miss (FL+BL 1 of 21; FR+BR 9 of 15). The readout medians (FL 0.354, BL 0.310) do not
reflect this: "about the commanded size" holds in readout units only, not under pose.
Throttle (Pi3X forward translation, scale-free): ratio diagonal / pure 0.87 forward, 0.86 backward.
People's strength answers barely separate sizes: of windows seen moving, "sharp" turns 3.9% (pure) vs 5.9% (diagonal);
"fast" throttle 16.3% vs 15.2%. People's strength ratings are not a usable dose-response.
