> v2 (24 Oct, late): non-framing updates only. Real-video numbers are timing-corrected (INTERNAL_NOTES §14); instrument validation on real video (§16), flow (§11), pose (§15), new baselines (§13) added. ⟨Q3⟩ marks the comparative headline, held until the framing discussion. ⟨verify⟩ marks numbers not yet recomputed on the corrected grid. v1 is unchanged in drafts_v1.md.

## bxvi
Thank you for the careful review.
**Q1 Instruments.** Definitions, thresholds and human agreement are in Supp. F–G (geometry 0.78, style 0.72, relocation 0.70, conjuration F1 0.89, HF 0.85); a summary table moves to the main text.
**Q2 Independent readout.** All 3,328 rollouts were re-scored with three PCA-free readouts (SIFT, turn-robust optical flow, camera pose via Pi3X/VGGT), each first checked on real rover video against the gyro: turn direction 90% (flow), 85% (SIFT), 91% (PCA) vs 79% for the recorded command. On rollouts they agree with PCA on 82–94% of verdicts ⟨Q3 headline⟩. On real video PC0 tracks wheel speed (r=0.72; 86% of reverse windows read backward) and PC1 the gyro (r=0.52; command 0.48).
**W4 Reverse range.** Default's reverse response (Fig. 3) grows monotonically to a commanded −0.47, beyond the −0.3 training support, and stays negative to −0.72; the benchmark's −0.5 lies inside it.
**Q3/Q4.** Baselines use released default magnitudes; WorldCam step/sign set by inspection (Supp. D); we compare direction, not gain. Results describe the rover distribution; we will reword the abstract.
**Q5.** 72.5−59.2 = 13.3 pts; Tables 1 and 3 use the same step-5000 checkpoint. Batch64's higher geometry failure is a single-seed difference we do not interpret.
**Minor.** Constants move to the main text: λ_act=0.3 (auxiliary dims 0.1), squashing tanh(PC0/93.7), tanh(PC1/57.7); critic: 4-block 3D CNN, 128 channels.

## GnTf
**Q1 Grounding.** PC0/PC1 are the top-variance components of the tracked displacement field; signs fixed so forward and right are positive. Against rover sensors training never sees (1,272 rides, 386k windows): PC0 vs wheel speed r=0.72; forward windows read forward 99%, reverse 86%; PC1 vs gyro r=0.52, above the recorded command (0.48); turn direction 85% vs 79% for the command.
**Independent readout.** Three PCA-free readouts (SIFT, optical flow, camera pose), each validated on real video against the gyro (yaw direction 85–90%), agree with PCA on 82–94% of verdicts ⟨Q3 headline⟩.
**Q2 Critic.** Eq. 14 has a typo: the critic receives y in both updates. Its target is the frozen teacher's readout of the *generated* latent, so copying y cannot lower its loss unless the rendered motion matches y; No-Critic (same data, same backbone) drops legitimacy 73→17%. A shuffle diagnostic on held-out windows confirms this: 91–96% of the critic's throttle prediction variance comes from the latent and 2–6% from y; with y shuffled, predictions still track the latent's motion (r=0.80).
**Q3** Appendices D–I are in the supplementary PDF; human agreement: geometry 0.78, style 0.72, relocation 0.70, conjuration F1 0.89, HF 0.85 (thresholds in Supp. F–G). Context-bootstrap 95% CI: ⟨Q3⟩. One seed per variant; we will state this.
**Q4** Reverse is 5.94% of optimiser samples after 6× oversampling; no run without oversampling exists, and we will state this.

## ruK1
**Q1 Independent checks.** (a) Real video vs rover sensors (1,272 rides, sensors never used in training): PC0 vs wheel speed r=0.72; 86% of reverse windows read as backward; PC1 vs gyro r=0.52, above the recorded command's 0.48. (b) Generated video: three PCA-free readouts (SIFT, optical flow, camera pose), each first validated on real clips against the gyro (turn direction 85–90% vs 79% for the recorded command), re-score all 3,328 rollouts and agree with PCA on 82–94% of verdicts ⟨Q3 headline⟩.
**Q2 Matched comparison.** Our No-Critic ablation holds Wan2.1, data and compute fixed and conditions on the same PCA actions: legitimacy 17% vs 73%. A recorded-action twin needs new training; we will add it to the camera-ready or narrow the claim to "without labels, competitive with labelled baselines on the rover distribution". Another backbone is future work.
**Q3 Real control.** PC0 alone explains R²=0.52 of wheel speed; PC1 direction matches the gyro on 85% of clear turns (recorded command 79%), and on 93% of spins in place. No closed-loop results: we will state the scope as short-horizon controllable generation.

## 6tm1
**Q1 Generalisation.** On 1,272 real rides from 9 locations across 4 continents, PC0 tracks wheel speed in every location (r=0.56–0.91) and PC1 tracks the gyro (r=0.52 overall, above the recorded command's 0.48; 0.24–0.61 by location). The axes are fixed once and never refit per scene.
**Q2 Evaluation bias.** We re-scored every rollout with three PCA-free readouts (SIFT, optical flow, camera pose), each validated on real video against the gyro; verdicts agree with PCA on 82–94% ⟨Q3 headline⟩.
**Q3 Fairness.** Baselines use released defaults (Supp. D); we compare direction, not gain; results describe the rover distribution, and we will scope the abstract accordingly.

## cUmd
**Q1 Independent action judgment.** Three PCA-free readouts (SIFT, turn-robust optical flow, camera pose via Pi3X/VGGT), validated on real clips against the gyro, re-score all 3,328 rollouts ⟨Q3 headline⟩. **Yume backward-right:** SIFT contraction leaks from turning (Yume contracts on 22/32 *pure-right* rollouts). Flow divergence, insensitive to yaw, shows Yume does not reverse (44% of backward commands vs 97% for ours); pose agrees. **Estimator failures:** pose fails on 0% of our rollouts but 58% of Matrix-Game 2.0's, quantifying Sec. 4.1's claim.
**Q2 Reference set.** With one seat for our model family, ⟨Q3⟩.
**Q3 Novelty.** Yume/GEM convert SLAM/MegaSaM poses into commands; ours is training-free, signed, composable, needs no depth or SLAM, and recovers reverse (86% of real reverse windows). We replace "destabilise" with a sourced statement (Hirose et al. 2025 find these labels too noisy to train on directly); our claim does not rest on it: the recovered axes track the gyro better than the recorded command (r=0.52 vs 0.48).
**Q4 Baselines.** Pre-deadline LingBot-World checkpoints are all 14B; we ran the 1.3B v2 (our backbone's scale) and Matrix-Game 3.0 on the full panel. Both steer well (direction 97% / 92%; LingBot reverses on 97% of backward commands) but leave the context's place in 45% / 77% of rollouts (ours 11%): legitimacy 25% / 14%. Under a no-op both hold the camera but freeze the scene (0.0 independent movers; real footage 1.1, ours 1.4).
