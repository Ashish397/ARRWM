> NOTE (24 Oct): drafts predate the fair-reference legitimacy analysis (INTERNAL_NOTES §10–11); the "Default 65.4% vs minWM 50.4%" headline must be revised once the framing is decided (QUESTIONS_FOR_USER Q3).

## bxvi
Thank you for the careful review.
**Q1 Instruments.** Definitions, thresholds and human agreement are in Supp. F–G (geometry 0.78, style 0.72, relocation 0.70, conjuration F1 0.89, HF 0.85); we will move a summary table into the main text.
**Q2 Independent control readout.** We re-scored all 3,328 panel rollouts with a PCA-free SIFT similarity-transform readout (in the released code). Using SIFT for the direction test, legitimacy is Default 65.4% vs minWM 50.4% (gap 15.0 pts vs 13.3 with PCA); the top-3 order is unchanged; SIFT/PCA verdicts agree on 86% of rollouts and yaw rank-correlates 0.75–0.93 for every model. ⟨P2/P3 result⟩. On real FrodoBots video, our axes track rover sensors: PC0 vs wheel speed r=0.66, reverse windows recovered 84%; PC1 vs gyro r=0.54 (recorded command: 0.49).
**Q3 Calibration.** Released default magnitudes for all baselines; WorldCam step/sign set by inspection (Supp. D). We compare direction, not gain. No baseline is evaluated in its own domain.
**Q4 Scope.** These are rover-distribution results; we will reword the abstract accordingly.
**Q5.** 72.5 vs 59.2 = 13.3 pts; Tables 1 and 3 use the same step-5000 checkpoint.

## GnTf
**Q1 Grounding.** PC1/PC2 are the top-variance components; signs fixed so forward and right are positive. On 1,196 real rides (9 cities) with sensors never used in training: PC0 vs wheel speed r=0.66 (0.51–0.85 by city); in reverse windows PC0 is negative 84%; PC1 vs gyro yaw r=0.54, better than the recorded command (0.49), whose steering is 0 in 60% of windows. Cross-talk |r|≤0.12.
**Independent readout.** A PCA-free SIFT readout keeps the ranking (Default 65.4% vs minWM 50.4%), agreeing with PCA on 86% of verdicts ⟨+MegaSaM/humans⟩.
**Q2 Critic.** Eq. 14 has a typo: the critic receives y in both updates. Its target is the frozen teacher's readout of the *generated* latent, so copying y cannot lower its loss unless the rendered motion matches y; No-Critic (same data, same backbone) drops legitimacy 73→17%. A shuffle diagnostic on held-out windows confirms this: 91–96% of the critic's throttle prediction variance comes from the latent and 2–6% from y; with y shuffled, predictions still track the latent's motion (r=0.80).
**Q3** Appendices D–I are in the supplementary PDF. Context-bootstrap 95% CI: ⟨…⟩.
**Q4** Reverse is 5.94% of optimiser samples after 6× oversampling; no run without oversampling exists, and we will state this.

## ruK1
**Q1 Independent checks.** (a) Real video vs rover sensors (1,196 rides, never used in training): PC0 vs wheel speed r=0.66; reverse windows negative 84%; PC1 vs gyro yaw r=0.54, above the recorded command's 0.49. (b) Generated video: a PCA-free SIFT readout over all 3,328 rollouts keeps the ranking (Default 65.4% vs minWM 50.4%) and agrees with PCA on 86% of verdicts; yaw rank correlation 0.75–0.93 per model. ⟨MegaSaM / blinded humans⟩.
**Q2 Matched comparison.** Our No-Critic ablation holds Wan2.1, data and compute fixed and conditions on the same PCA actions: legitimacy 17% vs 73%. A recorded-action twin needs new training; we will add it to the camera-ready or narrow the claim to "without labels, competitive with labelled baselines on the rover distribution". Another backbone is future work.
**Q3 Real control.** A linear map from (PC0, PC1) to wheel speed gives R²=0.43; PC1 direction matches the gyro on 84% of clear turns. No closed-loop results: we will state the scope as short-horizon controllable generation.

## 6tm1
**Q1 Generalisation.** On 1,196 real rides from 9 locations across 4 continents, PC0 tracks wheel speed (r=0.51–0.85 per location) and PC1 tracks the gyro (r=0.54 overall); 31 of the 32 test contexts come from cities absent from training ⟨verify⟩.
**Q2 Evaluation bias.** We re-scored every rollout with a PCA-free SIFT readout: the ranking holds (Default 65.4% vs minWM 50.4%), verdicts agree with PCA on 86%, yaw correlates 0.75–0.93 for every model. ⟨+MegaSaM / humans⟩.
**Q3 Fairness.** Baselines use released defaults (Supp. D); we compare direction, not gain; results describe the rover distribution, and we will scope the abstract accordingly.

## cUmd
**Q1 Independent action judgment.** A PCA-free SIFT readout over all 3,328 rollouts keeps the ranking (Default 65.4% vs minWM 50.4%) and agrees with PCA on 86% of verdicts. **Yume backward-right:** contraction leaks from turning: Yume contracts on 22/32 *pure-right* rollouts. A turn-robust optical-flow checker (affine divergence, PCA-free) confirms Yume does not reverse: backward commands produce contraction in 44% of rollouts vs 97% for ours. ⟨MegaSaM/WorldRoamBench-style decoding: …; humans: …⟩
**Q2 Reference set.** With one seat for our model family, ⟨Default …% vs minWM …%⟩.
**Q3 Novelty.** Yume/GEM convert SLAM/MegaSaM poses into commands; ours is training-free, signed and composable, needs no depth or SLAM, and recovers reverse (84% of real reverse windows). "Destabilise" was a preliminary observation; we replace it with a sourced statement (Hirose et al. 2025 find these labels too noisy to train on directly). Our claim does not rest on it: the recovered axes track rover sensors without labels (gyro yaw r=0.54 vs 0.49 for the recorded command).
**Q4 Baselines.** ⟨LingBot-World V2 result, or: checkpoint/interface constraints; claims narrowed to the evaluated models⟩.
