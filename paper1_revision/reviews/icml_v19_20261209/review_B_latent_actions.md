# ICML 2026 Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer background: latent action models, learning control from unlabelled video (latent-action pretraining, inverse dynamics, video world models for robots and driving), model-based RL.

---

## 1. Summary

The paper asks whether a video world model with planar egomotion control can be trained when only video is available: no recorded actions, telemetry, camera calibration or estimated camera trajectories are used in training. The pipeline has three parts.

1. **Action space from tracking and PCA (Sec. 3.2).** CoTracker follows a fixed 10x10 grid through each 12-frame (0.6 s) chunk. The mean per-frame displacements form a 200-d vector, and PCA is fit over the training set. The leading two components, scaled and squashed with tanh, are used as "throttle" (PC0, 58.2% of variance) and "yaw" (PC1, 20.2%). Eight components are kept for supervision. A calibrated null command a_null is obtained by encoding an all-zero displacement field (Eq. 5).
2. **Conditioning (Sec. 3.1).** Wan2.1-T2V-1.3B is fine-tuned with LoRA and conditioned on the 2-d action through both AdaLN and action tokens. It is trained autoregressively with teacher forcing, using conditional flow matching.
3. **Latent egomotion critic (Sec. 3.3).** At each step, the one-step clean estimate x_clean is decoded and passed through the frozen tracker and PCA "teacher" to give y_teach. A 59M-parameter 3D-CNN critic D_phi(x_clean, tau, y) is trained online to predict y_teach from the latent. The generator then gets an extra loss ||W_g(D_phi(x_clean, tau, y) - y)||^2 through the frozen critic, so no gradients pass through the VAE decoder or the tracker.

Training uses about 88 h of FrodoBots-2K rover video from 11 cities. Reverse windows (about 55 min, found with the unsupervised readout) are oversampled 6x. Every variant gets a 5,000-step budget, and each variant is a single run.

Evaluation is "action forcing": 32 low-egomotion held-out contexts, each continued for 6 s under 8 constant compass commands plus a no-op. A rollout passes control if every commanded axis moves with the commanded sign (CoTracker-PCA readout) and the rollout is not near-static (ORB-RANSAC). Results:
- Default fails control on 1.2% of 240 rollouts; No Critic fails on 85.8%, mostly by staying near-static (Table 1, Table 13).
- The readout is checked against blinded human labels and telemetry on real footage (Table 4), and against Farneback flow and Pi3X pose on generated rollouts (Table 6).
- Five learned or heuristic quality instruments (style, geometry, relocation, conjuration, HF degradation) give a "joint pass rate". Default scores 57.5%, statistically indistinguishable from minWM (58.3%) and Matrix-Game 3.0 (54.2%) (Table 2, App. L.3).
- Eight released world models are run as "reference points, not a ranking".

The stated claim is existence ("this representation suffices, not that it is preferable").

## 2. Strengths

- **The control check is unusually careful.** Many latent-action and world-model papers either do not check control or check it only with the same model that defines the actions. This paper validates its readout against blinded human direction labels on 56 one-minute clips (AUC 0.996 throttle and 0.980 yaw, Table 4), against telemetry from 1,258 rides (Fig. 1c,d, Fig. 3), and against two independent readouts on generated video (Farneback 98.3%, Pi3X 97.9% vs CoTracker-PCA 98.8%, Table 6). The backward-turn analysis, which separates image contraction under rotation from real reverse motion (App. B, "Backward turns"), is the right kind of check.
- **The counterfactual (FLIP) diagnostic during training (Figs. 7-11) is a good contribution.** It shows that agreement with observed-motion commands can come from the model continuing the context's motion rather than following the command. The tokens-only model has high GT agreement and negative FLIP agreement (Fig. 9). Many latent-action world-model papers report only the GT-style metric, so this is worth knowing.
- **The action interface is signed, ordered and has an origin.** Unlike discrete VQ latent actions (Genie, LAPA) it supports reversal, magnitude and composition by construction, and it can be read back from generated video. It also gives the generator a measurable target, which a VQ latent code cannot. The calibrated null command (Eq. 5) is a small but correct detail that is often missed.
- **The results are reported honestly.** Limitations are mostly stated plainly: one dataset, one backbone, one seed per variant, the critic ablation limited by budget, no human judgement of direction on generated rollouts, and wide bootstrap intervals that do not separate Default from minWM. The cross-model table is correctly presented as reference points, not a ranking.
- **Learning reverse from rare data is a real if narrow result.** About 55 min of sustained reverse in a 2,000 h corpus, about 6% of samples after oversampling, is enough to get a correct reverse sign under pure and diagonal backward commands (Table 1, Fig. 2, Fig. 14). Pi3X agrees on backward turns (95.0%).
- **The work is reproducible.** Sampling seeds, interface mappings for every baseline (App. F.2, Tables 10-12), compute (Table 24) and instrument definitions are all documented.

## 3. Weaknesses (most serious first)

**W1. The existence claim is not new, and the paper declines the comparison that would make its specific approach matter. (Major, close to fatal for significance.)**
The abstract and Sec. 1 frame the question as whether a controllable world model "can be trained at all" without action labels. But estimated camera pose is also label-free: it needs no recorded actions, telemetry or human labels. Yume (MegaSaM poses quantised into commands) and GEM (estimated ego-trajectories) already train controllable world models this way, and both are cited in Sec. 2. The paper also excludes "camera calibration or camera trajectories", so the novelty comes down to using PCA of tracked displacements instead of estimated pose, plus the critic. The authors say they "do not train pose-conditioned or latent-action variants on the same data", which leaves the reader unable to tell what the PCA representation buys.

The main argument for PCA over pose is that the critic needs a readout on every clip, even from a poor early model. That argument is plausible but untested: "We have not measured pose on our own early checkpoints" (p. 3). The paper's own numbers weaken the reliability argument for Default: Pi3X returned valid poses for all 240 Default rollouts (App. B).

*To resolve:* train the same backbone and budget with (a) Pi3X or MegaSaM pose deltas as the action and as the critic teacher, and (b) a LAPO/Genie-style latent action model with a small labelled probe, or telemetry as an oracle upper bound. Report Table 1 and Table 2 for each. Even one oracle run on recorded commands would show how much of the controllable-world-model problem unlabelled PCA actions solve. Without at least one in-domain alternative, the paper shows that the method works but not that it is a useful choice.

**W2. Usefulness for control is not shown. (Major.)**
The title and abstract call this a controllable world model, but nothing uses the model for control. There is no planning, no policy evaluation, no goal reaching and no mapping from PCA units to robot commands. The action is an image-space quantity whose magnitude correlates only weakly with physical motion: magnitude r = 0.38 with human ratings for throttle, 0.39 with telemetry, and 0.08 with pose (Table 4). The response is also nonlinear and contracts beyond the training support (Fig. 2). A robot or driving agent needs actions with consistent physical meaning across scenes. Figs. 1c,d show only monotone medians with wide interquartile ranges.

*To resolve:* (i) a calibration from PCA coordinates to wheel speed and yaw rate, with per-scene variance, and (ii) one downstream use. For example, MPC or CEM over PCA commands to reach a goal image on held-out rides, scored with real trajectories or Pi3X ATE/RPE as in Navigation World Models (Bar et al., 2025). Alternatively, use the PCA labels to train an inverse dynamics or policy model, as CityWalker and MBRA/LogoNav do with odometry and reannotated labels.

**W3. Prediction accuracy under observed commands is never measured, even though ground truth exists. (Major.)**
Sec. 4.2 argues that counterfactual rollouts have no paired ground truth, which is correct. But the same held-out rides can be continued under their *observed* PCA commands, where the real continuation is the ground truth. That allows standard full-reference metrics (LPIPS or DreamSim per frame, FVD on matched sets) and, more importantly for a world model, trajectory error: Pi3X pose of the generated vs the real continuation (ATE/RPE). NWM, GEM and Vista-style driving models report this kind of evaluation. Without it, a reader cannot tell whether the model is an accurate simulator or only a sign-correct one. The 6-s horizon and the quality failure rates (Default: geometry 15.8%, relocation 20.0%, HF 16.2%; Table 2) make this more pressing.

*To resolve:* add a ground-truth-command evaluation on the 30 held-out rides with LPIPS/DreamSim and pose ATE/RPE against the real continuation, compared with No Critic and an action-free (unconditional) continuation of the same backbone.

**W4. The control criterion is weak and the training signal is close to the evaluation signal. (Major.)**
A rollout passes control if every commanded axis has the right sign and the rollout is not near-static (fewer than 600 verified ORB matches between the first and six-second frames). There is no minimum magnitude, no penalty for motion on uncommanded axes, and no tolerance for direction drift over time. A command-aligned drift of any size passes. The generator is trained to match exactly this readout through the critic. Cross-checking with flow and Pi3X helps (Table 6), but flow measures the same image-space quantity, and Pi3X only checks sign. The paper says "No human has judged command direction on generated rollouts" (p. 6), even though the annotation protocol already exists for real footage (App. B).

*To resolve:* (i) blinded human direction and magnitude labels on a stratified sample of generated rollouts (for example 20 per command for Default, No Critic and 2-3 baselines); (ii) a stricter criterion that adds a magnitude floor (for example, realised |g| at least X% of the context-matched real motion) and a bound on uncommanded-axis motion, reported next to the sign-only rate; (iii) per-chunk direction consistency, not only six-second net displacement.

**W5. The claim that control depends on the critic rests on a budget-limited ablation. (Major for contribution 2.)**
No Critic is trained for the same 5,000 LoRA steps with no classifier-free guidance on the action. 165 of its 240 rollouts are near-static, and among the 75 moving ones only 45.3% pass. For mixes of cardinal and diagonal commands that is close to sign-chance, so flow matching alone has learned almost nothing yet. The authors say this "shows that the critic makes control emerge within this budget". It does not show whether the critic is needed or only speeds things up, and part of its effect may simply be "move more" (No Critic has the lowest geometry and relocation failure but is static). The more interesting question for a methods paper is how the critic compares with stronger standard alternatives: longer flow-only training, CFG on the action, or a direct reward-gradient loss through the decoder and a differentiable flow network (as in VADER-style reward fine-tuning).

*To resolve:* report No Critic at 2-4x steps, or until its FLIP curve plateaus, and with action CFG (for example w = 2-4). Separate "critic makes the model move" from "critic makes the model move in the right direction", for example by reporting direction accuracy conditional on moving, with a magnitude floor.

**W6. Generality and scalability claims are not supported. (Major for significance, minor for correctness.)**
Everything is shown on one fixed-mount, low-speed rover camera with two planar degrees of freedom, one backbone, 5k steps and one seed. The method assumes that egomotion dominates tracked-motion variance and that the leading PCs line up with controllable axes in a known order. That holds for a rigid forward-facing rover but is not expected for handheld or head-mounted egocentric video, drones (6-DoF with coupled components), vehicles with large independent traffic motion, or manipulation, which is what "latent action" usually means in robot learning. The sign and order of the PCs are interpreted by inspection (Sec. 3.2), so there is a small human-in-the-loop step. The conclusion's statement that the approach "can exploit the scale and diversity of real-world footage" is untested.

*To resolve:* one more domain with a different camera, for example a driving dataset or walking video, where PCA is fit without changes and the top components are reported with their alignment to available odometry. Or narrow the title and abstract claims to fixed-mount planar ground robots.

**W7. The quality evaluation is complex, partly self-referential and weakly validated. (Moderate.)**
The five instruments have AUCs of 0.68-0.78 against small human sets, from 13 to 36 positives (Table 14). HF and relocation are scored against a frozen panel that includes "one representative of our family", and Table 3 shows ablations moving partly because of that design. The joint pass rate combines a control criterion the model was trained on with quality checks it was not trained on. Baselines are out of domain, so their quality numbers are hard to interpret anyway. This machinery takes a large share of the paper (App. H-K) while the central control question goes without standard world-model metrics (W3). Human-instrument agreement on "any visible error" is only kappa = 0.40 (p. 7).

*To resolve:* lead with the standard metrics from W3, keep the instruments as a secondary diagnostic, and report a small blinded human preference or failure study of Default against the strongest in-domain alternative from W1.

**W8. The novelty of the components is modest. (Minor to moderate.)**
Low-dimensional optical-flow subspaces for egomotion go back to Roberts et al. (2009), which the paper cites. Consistency or reward supervision of a generator through a frozen perception model appears in ControlNet++ (cited) and in reward-gradient video diffusion alignment. The new part is the combination, with the critic as a cheap differentiable surrogate of a non-differentiable tracker-plus-PCA readout. That is a reasonable engineering contribution, but it needs W1 and W5 to show it matters.

**W9. Minor points.**
- Backward commands at -0.5 lie beyond the approximate reverse training support of -0.3 (Sec. 4), so the benchmark partly tests extrapolation for reverse.
- Reverse-oversampling is not ablated (Sec. 5), so "learns to reverse despite <1% of footage" is really "with about 6% after 6x oversampling".
- The name "Action Forcing" invites confusion with Diffusion Forcing and Self-Forcing, which are training schemes, whereas here it names an evaluation protocol.

## 4. Claims and evidence

| # | Claim | Where | Verdict |
|---|---|---|---|
| C1 | PCA of tracked displacements recovers signed throttle and yaw axes from unlabelled video | Fig. 1a-d, Fig. 3, Fig. 5, Table 4 | **Supported** for direction: AUC 0.98-0.996 against human labels and telemetry. **Weakly supported** for magnitude: magnitude r = 0.08-0.39 for throttle (Table 4), which the paper acknowledges. |
| C2 | Recovered coordinates match motion direction "at least as well as the telemetry does" | p. 2, Table 4 | **Supported** on the 56 annotated clips (PCA vs human 0.996/0.980; telemetry vs human 0.996/0.901). Telemetry lag and missing data explain part of this. |
| C3 | The critic raises directional control from 14.2% to 98.8% | Abstract, Table 6, Tables 1/13 | **Supported within the 5k-step budget**. Not supported as a claim that the critic is *necessary* (W5). |
| C4 | The model learns to reverse despite <1% of footage | Abstract, Table 1, Fig. 2, App. B "Backward turns" | **Supported in sign** (0% failure on down, SW and SE; Pi3X 95% on backward turns). Realised reverse magnitude is weak (Fig. 2), and the effective share after oversampling is 5.9%. |
| C5 | Response grows with command magnitude within the training support | Fig. 2, Fig. 6 | **Partly supported** in readout units. Throttle is nonlinear and contracts beyond the support. The link to physical magnitude is weak (C1). |
| C6 | Throttle and steering compose | Table 1 diagonals, Figs. 14-15 | **Supported in sign** only. The sign criterion does not test whether the composed magnitude is the sum of its parts. |
| C7 | Stable no-op under the calibrated null command | Tables 2/3 No-op, Table 22, Fig. 31 | **Supported**: 0/32 flagged for Default, Movement 2.3 vs ~2-3 for static-ish baselines. The sample is small (32 contexts). |
| C8 | The readout is not gamed: independent readouts agree on generated video | Table 6, Table 7 | **Largely supported** for sign (flow, Pi3X). No human direction labels on generated video (W4). |
| C9 | Quality is comparable to released models | Table 2, App. L.3 | **Not established either way.** Default 57.5% vs minWM 58.3% (CI [-15.4, +13.8]). Baselines are out of domain and the authors correctly decline to rank. |
| C10 | Controllable world models can be trained from video without recorded action labels | Conclusion | **Supported for this setting**, but not new in kind given estimated-pose approaches (Yume, GEM). The specific advantage of PCA is untested (W1). |
| C11 | The approach can exploit the scale and diversity of real-world footage | Sec. 5 | **Not supported**: one dataset, 88 h, one camera type (W6). |

## 5. Relation to prior work

Coverage of recent world-model and camera-control work is good: Genie, LAPO, LAPA, AdaWorld, Olaf-world, VPT, Yume, GEM, NWM, CameraCtrl II, ControlNet++ and Roberts et al. 2009. Missing or under-discussed:

- **Pseudo-action labels from unlabelled navigation and driving video using odometry.** CityWalker (Liu et al., CVPR 2025) uses visual odometry on about 2,000 h of web walking and driving video as action labels for urban navigation. *Learning to Drive Anywhere with Model-Based Reannotation* (Hirose et al., 2025; MBRA/LogoNav) relabels noisy actions in **FrodoBots-2K** itself, the same dataset, plus YouTube video. Both bear directly on whether telemetry is unreliable and on the "estimated egomotion as label" alternative in W1. MBRA in particular should be discussed, since it addresses label quality on the same corpus.
- **Self-supervised egomotion for driving policy pre-training.** PPGeo (Wu et al., ICLR 2023) learns ego-motion from unlabelled driving video through self-supervised depth and pose. ACO (Zhang et al., ECCV 2022) pseudo-labels YouTube driving video with an inverse dynamics model (VPT-style). Older but foundational: SfMLearner (Zhou et al., 2017), unsupervised depth and egomotion from video.
- **Latent actions under distractors.** Nikulin et al., "Latent Action Learning Requires Supervision in the Presence of Distractors" (ICML 2025), shows that LAPO-style latents degrade with action-correlated distractors and that a small amount of labels helps greatly. This is directly relevant to the paper's argument for a structured readout over learned latents in street scenes with pedestrians and traffic.
- **Actions from flow on generated video.** AVDC (Ko et al., ICLR 2024, "Learning to Act from Actionless Videos through Dense Correspondences") recovers actions from optical flow on *generated* videos. This is conceptually close to using a flow readout of generated video.
- **Reward-gradient fine-tuning of video diffusion** (for example VADER, Prabhudesai et al., 2024; to verify exact formulation). This is the natural alternative to a learned critic surrogate.
- **Driving world models with ego-action control,** for example Vista (Gao et al., NeurIPS 2024; to verify which action modalities it supports) and GAIA-1. They are relevant to the claim that real-world video world models need recorded actions.
- **Naming.** Diffusion Forcing (Chen et al., 2024) and Self-Forcing (Huang et al., 2025) use the "forcing" name for training schemes. Here it names an evaluation protocol, which a reader may misread.

## 6. Questions for the authors

Questions 1-4 could change my score.

1. **In-domain alternative.** Can you train at least one in-domain alternative with the same backbone, data and 5k-step budget? Options are Pi3X/MegaSaM pose deltas as actions (with a pose-based critic), recorded commands or telemetry as an oracle, or a LAPO-style latent action model with a linear probe. What are Table 1 and Table 2 for it? If pose-conditioned training matches yours, what is left of the contribution beyond the critic?
2. **Critic necessity.** What does No Critic look like at 2-4x the steps and with action CFG? Does the FLIP curve (Fig. 9 style) for No Critic still trend upward at step 5,000? Is the critic's benefit mostly "move at all" or "move in the commanded direction"? Please report direction accuracy conditional on non-static rollouts with a magnitude floor.
3. **Accuracy under observed commands.** On held-out rides continued under their observed PCA commands, what are LPIPS/DreamSim against the real continuation and Pi3X ATE/RPE between generated and real trajectories, for Default, No Critic and an action-free continuation?
4. **Downstream use.** Have you tried any control use, such as goal-image reaching by sampling-based planning over PCA commands, or using the PCA labels to train a navigation policy or IDM on FrodoBots and comparing it with telemetry labels? Even an offline evaluation would substantiate "controllable world model".
5. How stable is the PCA basis? If PCA is refit on a different subset of cities, or a different 88 h, do PC0 and PC1 keep their meaning, and does their order or sign flip? How much manual inspection was needed to assign throttle and yaw?
6. How much of the per-step compute and wall-clock goes to decoding x_clean and running CoTracker for the teacher? Table 24 shows nearly identical GPU-hours for Default and No Critic, which is surprising.
7. Does the critic's gradient stay informative at high noise levels (small t), where x_clean is very blurry? Did you restrict L_act to a range of tau?
8. In the No AdaLN and tokens-only variants, high GT agreement with negative FLIP agreement implies the model copies context motion. Does Default also copy context motion when the command is small? A test with low-magnitude commands against high-motion contexts would show this.
9. Why is the sign-only criterion with no magnitude floor the right pass rule? How do Table 1 rates change with a floor of, say, 25% of the forward-command response?
10. Can you add blinded human direction labels on a sample of generated rollouts, using the same annotators and protocol as App. B?

## 7. Clarity and presentation issues

- **Abstract.** It is long and dense: in-text numbers, three readouts and the joint-pass caveats. The key message (signed PCA action space plus a distilled readout critic) gets lost. "98.8% to 14.2%" appears before the reader knows what the readout is.
- **Sec. 1, p. 2.** "Against blinded human labels, the recovered coordinates match motion direction at least as well as the telemetry does". Please say here that telemetry lags 0.4-1.0 s and is missing for about 12% of the time. Otherwise the comparison reads as stronger than it is.
- **Sec. 3.3, Eq. 7-9.** It took effort to see that the generator target y is the *real* chunk's code, so training never uses counterfactual commands, and that the critic's role is a differentiable surrogate. One sentence that says this explicitly would help, plus a diagram of the training loop. There is no method figure.
- **Sec. 4, "Setup".** The reverse-window selection uses "an earlier version of our recovered throttle coordinate" (also App. E). Please say whether it used the same PCA basis and whether any thresholds were tuned with telemetry.
- **Table 1.** "All covers 240" while each command "has 30 rollouts" (8 x 30 = 240). Fine, but the per-cell percentages are in steps of 3.3, so state that one rollout is about 3 points directly in the cell legend. That is already done, but it is easy to miss.
- **Fig. 2.** It is too small to read in print. The legend and the pink "no AdaLN" curve dominate. Consider separate panels for forward and backward and a log-free y-axis label.
- **Tables 2/3.** Mixing a trained-on criterion (Ctrl.) with untrained-on quality criteria in "Joint" should be flagged in the caption.
- **Sec. 4.2.** The family-balanced reference ("one representative of our family") is hard to follow from the main text alone. A two-sentence explanation of why it is needed belongs in the main text.
- **App. H.5 / I.4.** The conjuration instrument has 15 positives. Calling F1 = 0.89 validation is generous. Please report a CI.
- **App. K.** "Animation" is described as confounded by bitrate. If it is not interpretable, consider dropping it.
- **Figs. 14, 15, 17-19 and 31 (polar wedge plots).** They are visually rich but hard to read quantitatively. A small table of medians would be clearer.
- **Notation.** a = y_{1:2} in Sec. 3.3, but g_0 and g_1 in Sec. 3.2 and App. D. Use one indexing convention (0- or 1-based) throughout.
- **References.** Some entries need checking for venue and year consistency, for example "Xiao et al., Worldmem ... NeurIPS 38 ... 2026".

## 8. Overall recommendation

**Score: 3 (Weak reject). Confidence: 4.**

The paper carefully shows that a PCA-of-tracked-motion action space plus a distilled readout critic gives sign-correct throttle, yaw and reverse control with a stable no-op on real rover video. The control checks against humans, telemetry, flow and pose are better than in most work in this area. However, the existence claim is already met by label-free estimated-pose conditioning, no in-domain alternative or oracle is compared, the critic's necessity rests on a single budget-limited ablation, and neither prediction accuracy against ground truth nor any downstream control use is shown. So it is not yet established that this learned control is useful or that this way of obtaining it is better than the obvious alternatives.

## 9. What would move my score up by one point

One in-domain comparison on the same backbone and budget, ideally Pi3X or MegaSaM pose-delta conditioning (with the same critic idea using a pose teacher) plus a telemetry or recorded-command oracle, reported in Tables 1 and 2. Together with a ground-truth-command evaluation (Pi3X ATE/RPE and LPIPS against the real continuation), this would move me to 4. A longer or CFG-equipped No Critic run that still fails, or a small downstream goal-reaching experiment, would strengthen this further.
