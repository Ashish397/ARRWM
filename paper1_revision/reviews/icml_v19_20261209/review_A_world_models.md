# ICML 2026 Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer expertise: video world models, action-conditioned video generation (diffusion transformers, interactive/game world models, camera-controlled generation).

---

## 1. Summary

The paper asks whether a video world model with planar egomotion control (throttle and yaw) can be trained from real-world video alone, without recorded actions, telemetry, camera calibration or estimated camera trajectories. The authors make no claim that the method beats label-based training.

The method has three parts:

1. **Action space from tracking and PCA (Sec. 3.2, App. A, D).** CoTracker follows a fixed 10x10 grid over each 12-frame chunk (0.6 s). Each chunk's 11 per-frame displacements are stacked into a 200-d vector. PCA over the training set gives a basis; the first eight scores are scaled and tanh-squashed. On FrodoBots, PC0 (58.2% of variance) looks like forward/backward motion and PC1 (20.2%) like yaw. Only these two condition the DiT, through AdaLN and action tokens. Because the PCA origin is the mean motion, not zero motion, a calibrated null command a_null is computed separately (Eq. 5).
2. **Latent egomotion critic (Sec. 3.3, App. E).** At each step, the one-step clean-latent estimate is decoded and passed through the frozen tracker and PCA readout (with stop-gradient) to get y_teach. A 3D-CNN critic (59.3M parameters) learns to predict y_teach from the latent, the flow time and the conditioning code. The generator is then trained through the frozen critic so that the predicted motion matches the real chunk's PCA code (Eq. 9; lambda_act = 0.3). This avoids backpropagating through the VAE decoder or the tracker.
3. **Evaluation by "action forcing" (Sec. 4, App. F to L).** Each of 32 low-egomotion held-out contexts is continued under 8 constant compass commands and 1 no-op, for 6 s. Control passes if every commanded axis moves with the right sign, as read by the same CoTracker-PCA readout, and the rollout is not near-static (ORB/RANSAC). Quality is checked by five failure detectors (DINOv2 style drift, a Qwen3-VL geometry probe, ORB/RANSAC relocation, an RT-DETR conjuration detector, and a peer-relative Laplacian-variance sharpness loss), each validated against small human-labelled sets. Eight released world models are run through the same protocol as reference points, not as a ranking.

**Headline results:**
- The Default model (Wan2.1-1.3B with LoRA, 88 h of FrodoBots, 5,000 steps) passes control in 98.8% of 240 rollouts. Removing the critic drops this to 14.2%, mostly because rollouts stay near-static (Table 1, Table 6).
- It reverses under backward and backward-diagonal commands, even though sustained reverse motion is about 1% of the footage (6% after 6x oversampling).
- Flow and Pi3X pose readouts roughly agree with the control verdicts (98.3% and 97.9%).
- Its joint pass rate (57.5%) cannot be told apart from minWM (58.3%) or turn-matched Matrix-Game 3.0 (54.2%), and is clearly above the other six released models (Table 2, App. L.3).

## 2. Strengths

- **S1. A clean, interpretable and measurable action interface.** The key design choice is that one frozen pipeline produces both the control coordinates and a measurement of realised motion in the same units. That is what makes the critic possible, and it gives a principled sign-based control test. Signed, composable and reversible axes with a calibrated origin (Eq. 5) are a real practical advantage over discrete latent-action codes, which need post-hoc grounding.
- **S2. The latent critic is a sensible engineering idea.** It distils a non-differentiable teacher (VAE decode, then point tracking, then PCA) into a cheap critic on latents. This brings ControlNet++-style cycle consistency to video without decoder gradients. Per Table 24, it adds almost no training cost (862 vs 857 GPU-h for No Critic). The input-shuffling check (App. E: the latent accounts for 91–96% of the critic's throttle variance) answers the obvious worry that the critic just copies y.
- **S3. Counterfactual evaluation done right.** Low-egomotion contexts plus constant counterfactual commands, the GT-vs-FLIP training curves (Fig. 7–11), and the observation that GT agreement can hide a lack of control (the No AdaLN model, Fig. 9) are all valuable. The GT-vs-FLIP point is a methodological lesson others in the field should adopt.
- **S4. Unusually careful validation and honest scoping.**
  - The readout is checked against blinded human labels, telemetry over 1,258 rides, Farneback flow and Pi3X pose (Table 4, Fig. 3, Table 6).
  - Every quality instrument has a reported AUC against humans (Table 14), with alternatives compared (Tables 17–21).
  - Bootstrap intervals are reported and explicitly read as "not a ranking" (Sec. 4.4, App. L.3).
  - Threshold sensitivity is checked (App. L.3).
  - Compute and single-seed status are stated plainly (App. L.1–L.2).
  - Limitations are stated directly (Sec. 5).
  - Claims are mostly worded to match the evidence ("suffices, not preferable").
- **S5. A hard, real-world setting.** Real street rover video with occlusion, weather and lens contamination is much harder than game data. Getting reversal from about 55 minutes of reverse footage is a non-trivial result.
- **S6. A broad cross-model protocol.** Eight released models are run through their native interfaces. The authors take care over text-prompt neutrality, turn matching (Table 10) and resolution checks (App. F.1). The finding that several released models fail to reverse, or drop reversal under backward diagonals (Table 1, Table 9), is useful to the community on its own.

## 3. Weaknesses (most serious first)

**W1. The "can it be done at all?" framing overstates novelty, and the obvious same-data alternatives are not run. (Major.)**
- The paper frames its question as whether a controllable world model can be trained from video without recorded actions (Abstract; Sec. 1 "Scope"; Sec. 5 last line).
- The field has already answered yes in several forms:
  - camera-controlled generators trained on SLAM/SfM poses estimated from unlabelled internet video (e.g., CameraCtrl/MotionCtrl on RealEstate10K-style data);
  - Yume (MegaSaM-estimated trajectories, quantised into commands);
  - GEM (pseudo-labelled ego-trajectories);
  - latent-action models (Genie, LAPO, AdaWorld).
- The contribution is therefore narrower: a calibration-free, 2-D-tracking PCA action space plus a latent critic.
- For that narrower claim, the natural evidence is a same-data, same-backbone comparison. The paper explicitly declines it (Sec. 1 "Scope"; Sec. 5): "We do not train pose-conditioned or latent-action variants on the same data." Two variants are missing:
  - **(a) Estimated-pose actions.** For example, Pi3X yaw and forward translation projected to 2-D. The authors already run Pi3X, so this is cheap, and the critic can be kept with a pose readout on real data, or the PCA critic can be kept with pose inputs.
  - **(b) Recorded FrodoBots telemetry or commands as an oracle upper bound.** The data is available and already used for validation.
- Without these, a reader cannot tell what the PCA representation buys or costs. The authors' own argument for PCA over pose is reliability on bad generated video (Pi3X fails on 127 of 1,920 rollouts, Sec. 2). That argues for PCA as a readout for the critic, not as the conditioning input.
- The released models in Table 2 are not a substitute: they differ in data, domain, backbone and interface, as the paper itself stresses.
- **Resolution:** add (a) and ideally (b) under the same 5,000-step budget and the same protocol. Also reword the framing as "calibration-free, label-free egomotion control" and position it explicitly against estimated-pose training. With these, I would move up a point.

**W2. "Control depends on the critic" rests on a possibly under-trained No Critic baseline. (Major.)**
- The 98.8% vs 14.2% gap is the paper's central empirical result for its main methodological contribution.
- The No Critic model is trained for the same 5,000 LoRA steps, with lambda_act = 0 and no classifier-free guidance on the action. Most of its rollouts are near-static (165 of 240).
- The Default FLIP curves (Fig. 7–8) only turn positive for forward commands after about 3,000 steps. So the baseline may simply not have converged.
- The authors are careful to say "within this budget" (p. 6, Sec. 5). But the contribution list and abstract present the critic as what makes control emerge, and a reader will take it as necessary.
- The cheapest standard fixes for weak action conditioning were not tried:
  - action CFG, i.e. dropping a during training and using guidance at sampling;
  - a higher learning rate or full fine-tuning of the action pathway;
  - training longer at matched GPU-hours.
- The FLIP training curve for No Critic is not shown (Fig. 9 is No AdaLN), so we cannot see whether it is rising.
- **Resolution:**
  1. Show the No Critic FLIP curves.
  2. Train No Critic for 2–4x more steps.
  3. Run No Critic with action CFG.

  If the gap persists, the claim becomes much stronger. If it closes, the critic should be framed as an efficiency gain.

**W3. The control metric is the training target, and generated-video direction has no human check. (Major; fixing it is cheap.)**
- The generator is optimised through a distillation of the CoTracker-PCA readout, and Table 1 then scores it with that same readout. The paper says so (p. 6, "Checks of the readout").
- The independent checks only partly break the circularity:
  - Farneback flow measures the same thing, apparent 2-D image motion, so close agreement is expected (App. B says this).
  - Pi3X is the only geometrically different readout, and its pass rates are 97.9% for Default but with fewer valid rollouts for some baselines (Table 6).
- Critic-hacking is a real risk: the generator is trained against a fixed learned critic and could produce latent features the critic reads as motion. Agreement with flow argues against this, but on generated video it is only automatic agreement.
- The paper states plainly (p. 6) that "No human has judged command direction on generated rollouts."
- Response magnitudes are compared only in readout units, and magnitude correlates weakly with telemetry and pose on real footage (Table 4, magnitude r = 0.08–0.39 for throttle).
- **Resolution:** a blinded human study on a random subset of generated rollouts (e.g., 30 contexts x 8 commands for Default, No Critic and two baselines), asking only for direction of travel and turn. The annotation protocol already exists (App. B). Also report Pi3X metric translation and yaw in physical units for Default under each command.

**W4. No fidelity evaluation where ground truth exists. (Major.)**
- The paper argues that full-reference metrics are not applicable because counterfactual rollouts have no ground truth (Sec. 4.2). That is true for FLIP commands.
- But the model is trained, and can be run, on observed-motion (GT) commands recovered from held-out rides, and those rides have real continuations.
- The standard action-conditioned world-model evaluation is therefore available and missing: PSNR, LPIPS, SSIM and FVD/FID of GT-command rollouts against real futures, plus readout error of realised vs real motion over the horizon.
- The five bespoke instruments are useful but have modest validity:
  - AUCs are 0.68–0.78 (Table 14).
  - Overall agreement with humans is 74%, with kappa = 0.40 (p. 7).
  - Two of them (HF and relocation) are peer-relative, against a reference panel that includes a member of the authors' own family and a model (HY-World 1.5) that is no longer evaluated (App. H.4).
- Even Default fails at least one quality test in 42.5% of rollouts (Table 2), mostly geometric corruption (15.8%), relocation (20.0%) and HF degradation (16.2%). That is significant degradation within 6 s.
- **Resolution:** report GT-command prediction fidelity against real futures for Default, No Critic, No AdaLN and, ideally, the pose-conditioned variant from W1. Report standard FVD on the same set for completeness.

**W5. Narrow scope limits significance for ICML. (Major for significance; not fatal.)**
- There is one dataset, one low-speed ground robot, one forward camera, two degrees of freedom, one backbone (Wan2.1-1.3B with LoRA), a 0.6 s context and 6 s rollouts.
- There is no downstream use: no planning, no policy evaluation, no long-horizon consistency.
- Generation runs at 1.1 FPS (Sec. 5).
- The PCA basis relies on egomotion dominating the variance of tracked motion (App. A). It is unclear whether it would separate meaningful axes for:
  - handheld or walking video (bob and sway);
  - drones (6-DoF);
  - driving at speed, where forward-motion parallax dominates;
  - video pooled across embodiments.
- The paper acknowledges all of this (Sec. 5), which I appreciate. But it means the generality of "recovering underlying egomotion bases" is asserted, not shown.
- **Resolution:** add even a small second-domain experiment, e.g., PCA bases recovered on a walking/egocentric or driving dataset, showing whether PC0/PC1 remain interpretable and controllable. Or narrow the title and abstract to rover/planar ground-robot egomotion.

**W6. One seed per configuration, with large between-ablation swings in quality. (Minor to major.)**
- Ablation quality varies widely: joint pass ranges from 22.1% (Batch16) to 57.5% (Default), and pca2 drops to 32.9% mainly through geometry, 40.0% vs 15.8% (Table 3).
- With one seed each, it is unclear how much of this is the configuration and how much is run-to-run variance.
- That matters for interpreting the pca8 vs pca2 difference and for whether Default is representative.
- The bootstrap in App. L.3 covers context resampling only, as the authors note.
- **Resolution:** at least one extra seed of Default and pca2 (about 1,700 GPU-h), or a cheaper proxy such as re-running the final 1,000 steps from a different data order.

**W7. Reverse control is weak and depends on oversampling. (Minor to major.)**
- The abstract says the model "learns to reverse" from data with less than 1% reverse motion. But:
  - reverse windows are oversampled 6x using the authors' own throttle coordinate;
  - the oversampling is not ablated (Sec. 5);
  - realised reverse throttle is much weaker than forward, about -0.2 vs +0.4 squashed at |a| = 0.5 (Fig. 2, Fig. 16a).
- The sign-only control criterion hides this asymmetry.
- **Resolution:**
  - an ablation without oversampling, or a statement of the expected cost;
  - a magnitude-aware control metric, e.g., the fraction of rollouts reaching at least X% of the response to the mirror-image command, reported alongside the sign test.

**W8. The response is graded only weakly. (Minor.)**
- The abstract claims "measured response grows with command magnitude within the training support".
- For steering, Fig. 6 supports this well.
- For throttle, Fig. 16a shows Default nearly flat between 0.354 and 0.5 forward, and between -0.354 and -0.5 backward.
- Fig. 2 shows growth on the ablation-curve protocol, but with a different context distribution: no-op contexts for forward, FLIP contexts for reverse (App. F.3).
- **Resolution:** state per-axis slopes with CIs within the training support, on a single context distribution.

**W9. Held-out split details. (Minor.)** "Held-out rides" may share cities and streets with training (FrodoBots rovers revisit areas). Generalisation to unseen locations, and whether evaluation contexts overlap spatially with training rides, is not stated. **Resolution:** report the split policy (city, GPS cell) and, if possible, results on a held-out city.

## 4. Claims and evidence

| # | Claim | Where claimed | Evidence | Assessment |
|---|---|---|---|---|
| C1 | PCA of tracked displacements recovers interpretable, signed throttle and yaw axes from unlabelled video | Abstract; Sec. 3.2; Contribution 1 | Fig. 1a–d, Fig. 3, Fig. 5; Table 4 (AUC 0.98–1.00 for direction vs human, telemetry, flow, pose); Sec. B, 85.7% sign agreement on reverse wheel speed | **Supported for direction on FrodoBots.** Magnitude correspondence is weak (Table 4 magnitude r; App. B "rather than calibrated measurements"). Generality beyond this dataset is untested (W5). |
| C2 | The online latent critic is what makes control emerge (98.8% vs 14.2%) | Abstract; Sec. 1; Sec. 4.1 | Table 1, Table 6, Table 15; Fig. 14–15 | **Supported only within the fixed 5,000-step budget**, as the authors themselves qualify. Necessity is not shown: no longer training, no action CFG, no No Critic training curve (W2). |
| C3 | The model reverses despite less than 1% reverse footage | Abstract; Sec. 4.1; Fig. 2 | Table 1 (0–7% failure on backward commands); App. B "Backward turns" (Pi3X detects reverse in 95.0%) | **Supported for sign**, with the caveats that oversampling is not ablated and reverse magnitude is weak (W7). |
| C4 | Response is graded with command magnitude within the training support | Abstract; Sec. 4.1 | Fig. 2, Fig. 6, Fig. 16 | **Supported for yaw; partially for throttle** (W8). |
| C5 | Throttle and yaw combine (compositional diagonals) | Abstract; Sec. 4.1 | Table 1 diagonals (0–7% failure); Fig. 14–15, Fig. 17–18 | **Supported under the sign criterion**, with Pi3X corroboration for backward diagonals (App. B). No magnitude-additivity test. |
| C6 | Stable no-op under the calibrated null command | Abstract; Sec. 4.3 | Table 2 No-op column (0%); Table 22 (Movement 2.3 vs real 0.0; Animation 1.4 vs 1.1 real) | **Supported**, though the null-command calibration is applied only to the authors' model (App. F.2) and baseline no-ops are authored extensions. |
| C7 | The control readout is trustworthy on generated video | Sec. 4.1 "Checks of the readout"; App. B | Table 6 (flow 98.3%, Pi3X 97.9%), Table 7 | **Partially supported.** Automatic readouts only; no human direction labels on generated rollouts (W3). |
| C8 | Quality is comparable to the strongest released models | Sec. 4.4; Table 2; App. L.3 | Joint pass 57.5 vs 58.3 (minWM), 54.2 (MG3.0); CIs about ±15 points | **Appropriately hedged** ("cannot distinguish", "not a ranking"). The instruments have modest validity (AUC 0.68–0.78) and two are peer-relative (W4). |
| C9 | The quality instruments are validated against human judgement | Sec. 4.2; Table 14; App. I | AUC 0.68–0.78 in-sample; conjuration F1 0.89 on an enriched set of 37; overall kappa 0.40 | **Supported as "weak but better than chance"**; thresholds are partly in-sample. The paper says so. |
| C10 | "Controllable world models can be trained from video without recorded action labels" | Sec. 5, final sentence | The whole paper | **True but not new** in general (estimated-pose and latent-action prior work). The new part is calibration-free PCA plus the critic, which is not compared like-for-like (W1). |

## 5. Relation to prior work

The related-work section is reasonably current on released interactive world models: Genie, Matrix-Game 2.0/3.0, Yume, GEM, minWM, WorldCam, Astra, LingBot, ABot-World and the latent-action line. Things that are missing or under-discussed:

- **Camera-controlled video generation trained on estimated poses from unlabelled video.**
  - CameraCtrl v1 (He et al., 2024) and MotionCtrl (Wang et al., SIGGRAPH 2024) train on RealEstate10K, whose poses come from SLAM/SfM on YouTube video. They are the most direct prior evidence that "no recorded actions" control is feasible.
  - Only CameraCtrl II is cited.
  - These should be cited and contrasted explicitly, since the paper's core distinction is "no camera calibration or trajectories" (W1).
- **Driving world models trained mostly on unlabelled web video.**
  - Vista (Gao et al., NeurIPS 2024), GenAD / OpenDV-YouTube (Yang et al., CVPR 2024), GAIA-1 (Hu et al., 2023).
  - These are relevant to "real-world ego video is forward-dominated and hard to control". Exactly how each obtains its action labels is to verify, but they belong in the discussion.
- **Self-supervised egomotion from video.** SfMLearner (Zhou et al., CVPR 2017) and its successors recover ego-pose from unlabelled video without calibration labels. They are relevant to the "recover egomotion without labels" claim, beyond Roberts et al. (2009).
- **Reward and perception feedback for diffusion models.**
  - The latent critic is close to differentiable-reward fine-tuning: DRaFT (Clark et al., ICLR 2024), AlignProp (Prabhudesai et al., 2023), VADER for video (Prabhudesai et al., 2024), ImageReward/ReFL (Xu et al., NeurIPS 2023).
  - It is also close to latent or noise-aware reward models that avoid decoding (e.g., the "latent reward model" line for step-level preference optimisation, to verify).
  - ControlNet++ is cited, but the paper should say how a learned latent proxy for a non-differentiable perception pipeline differs from these, and what reward-hacking safeguards apply.
- **Interactive real-world simulators.** UniSim (Yang et al., ICLR 2024) trains action-conditioned real-world simulators from heterogeneous video with mixed action sources. It is relevant to the framing.
- **Navigation world models.** NWM (Bar et al., 2025) is cited only as an example of labelled data. Since it is the closest robot-navigation world model, a short note on how its odometry-based action space relates to the PCA axes would help.

## 6. Questions for the authors (most score-relevant first)

1. **Same-data alternatives.** Can you train the same LoRA model, with the same budget and protocol, conditioned on (a) Pi3X/MegaSaM-estimated planar pose increments and (b) recorded FrodoBots commands or telemetry? Even one run each would show what the label-free PCA interface costs or gains. If pose conditioning matches PCA under the same critic, what is left that is specific to PCA?
2. **Is the critic necessary?** What do the No Critic GT/FLIP training curves look like (cf. Fig. 7–9)? Do they still rise at 5,000 steps? Does No Critic reach comparable control with (i) 2–4x more steps or (ii) action dropout plus classifier-free guidance on a?
3. **Human direction labels on generated video.** Can you add blinded human judgements of direction (throttle sign, turn sign) for a sample of generated rollouts from Default, No Critic and a few baselines, using the App. B protocol?
4. **Fidelity under observed commands.** For held-out rides under their own recovered (GT) commands, what are LPIPS/PSNR/FVD against the real continuation, and how does realised-vs-real motion error grow over the 6 s horizon? Does the critic help or hurt here?
5. **Seed variance.** How much of the Default vs pca2 / pca4 / Batch16 quality gap (57.5 vs 32.9 / 42.1 / 22.1 joint pass) would survive a second seed? Why would supervising six auxiliary components reduce geometric corruption so sharply (40.0% to 15.8%)?
6. **Counterfactual training.** The critic is trained, and used for generator updates, only on observed commands: y is the real chunk's code (Eq. 9). So it acts as a motion-weighted reconstruction loss. Have you tried using it on counterfactual commands during training (sample a, require realised motion = a)? That is where a measurement-based critic seems uniquely useful, and it might address the weak reverse magnitude. Is the critic reliable when conditioned on off-distribution y?
7. **Critic exploitation.** Did you check for critic-hacking during training, e.g., the gap between critic-predicted and teacher-measured motion on generator samples over training?
8. **Oversampling.** What happens to reverse control without the 6x reverse oversampling?
9. **Held-out split.** Are the evaluation contexts from cities or GPS cells that appear in training? Any results on a fully held-out city?
10. **Generality of the PCA basis.** If PCA is run on a different egocentric dataset (walking, driving, drone), do the leading components stay interpretable and separable? Have you seen components that mix translation and rotation?
11. **Relocation reference.** Why does the relocation reference still contain HY-World 1.5, which is no longer evaluated, and how sensitive are the relocation and HF rates to the panel's composition?

## 7. Clarity and presentation issues

- **Fig. 2 (p. 7)** is too small to read at print size: legend, axis labels and the No AdaLN curve. This figure carries the reverse-throttle and graded-response claims, so it should be enlarged or split. The same applies to **Fig. 6** (p. 21), **Fig. 16** (p. 29) and especially **Fig. 31** (p. 47), where the polar plots are illegible.
- **Eq. 9 (p. 5).** W_g is written as a weight matrix inside a single squared norm, but the text and App. E describe separate means per group, with 0.333 on the auxiliary group. Please write the loss exactly as in App. E.
- **Sec. 3.3.** The fact that the generator's critic loss uses only observed commands (y from the real chunk) is important and easy to miss. Please state it explicitly, since it determines what the critic can and cannot teach (Q6).
- **Sec. 4 "Setup" (p. 5).** The reverse windows were selected using "an earlier version of our recovered throttle coordinate" (App. E). Please give the main text one sentence on how this differs from the final coordinate.
- **Sec. 4.1 control criterion.** "Moves" is defined only by the sign of the readout plus the ORB near-static test. Please say in the main text that there is no minimum magnitude on the commanded axis, beyond not being near-static, and no bound on uncommanded axes. The parenthetical on p. 6 is easy to overlook.
- **Table 2 / Table 3.** HF and relocation are peer-relative, and "our family" sits in the reference. Please mark these two columns visually (e.g., a symbol), since readers will read them as absolute rates.
- **Abstract.** It is long and packed with numbers. "from 98.8% to 14.2%" reads better as pass rates stated as such. Also, "eight released world models" appears without making clear that none share the data.
- **Sec. 2 last paragraph.** "Pi3X returns no pose for 127 of the 1,920 released-model rollouts": please state which models dominate this, since Table 6 shows the coverage is very uneven (202/240 for MG2.0).
- **App. F.1.** Rollouts run "at native frame rate" and output 16 FPS while training data is 20 FPS (p. 5). Please state once, clearly, how per-frame displacement is compared across models with different native fps.
- **Notation.** g_k, y, a and p are all used for nearly the same quantity (raw vs squashed, 2-d vs 8-d). A small notation table would help.
- **Ethics / privacy.** The Impact Statement says no figure shows an identifiable face. Fig. 23 (top row) and Fig. 27 (bottom row) show nearby pedestrians and a cyclist. They are probably not identifiable at this resolution, but please double-check.

## 8. Overall recommendation

**Score: 3 (weak reject). Confidence: 4.**

The paper is careful and honest. Its measurable PCA action interface with a latent critic is a neat, cheap idea, and the GT-vs-FLIP evaluation lesson is valuable. But its central claims are not yet backed by the comparisons that would establish them: feasibility is already known from estimated-pose and latent-action work and the same-data alternatives are not run; the critic's necessity rests on a possibly under-trained, CFG-free baseline; and generated-video control is verified only by automatic readouts closely tied to the training target, with no ground-truth fidelity metrics, in a single 2-DoF rover domain.

## 9. What would move my score up by one point

Any two of the following, with the first being the most important:

1. A same-data, same-budget comparison against estimated-pose conditioning, and ideally recorded-telemetry conditioning, under the action-forcing protocol (W1/Q1).
2. A stronger No Critic baseline (longer training and/or action CFG, plus its training curves) showing the critic is needed and not just faster (W2/Q2).
3. A blinded human direction study on generated rollouts plus GT-command fidelity metrics against real continuations (W3/W4, Q3/Q4).
