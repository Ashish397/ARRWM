# Review C: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

Reviewer expertise: evaluation methodology for generative video (metrics, human studies, statistics, benchmark design).

## 1. Summary

The paper fine-tunes Wan2.1-T2V-1.3B with LoRA into an autoregressive, action-conditioned world model. It trains on about 88 hours of FrodoBots city-rover video and uses no recorded actions, telemetry, calibration or camera trajectories. There are two technical components:

1. **A label-free action space (Sec. 3.2, App. A, D).** CoTracker tracks a 10x10 point grid over 0.6 s chunks. PCA is applied to the stacked displacements, and the two leading components, tanh-squashed and signed, serve as "throttle" (58.2% of variance) and "yaw" (20.2%). Rover telemetry, never used in training, is used to check that these axes are physically meaningful (Fig. 1c,d; Fig. 2; Table 5).
2. **A latent egomotion critic (Sec. 3.3).** A 3D CNN learns online to predict the frozen decode-track-PCA readout of the generator's own one-step clean estimates. The generator is then trained through the frozen critic towards the training chunk's own PCA code (Eqs. 6-10). No gradient passes through the decoder or tracker, and the critic adds no cost at inference.

The central claim is that, at equal training compute, this critic separates a model that follows commands from one that copies its context's motion. Removing the critic's gradient ("No Critic", same compute, Table 28) raises control failure from 1.2% to 85.8% (Table 2). The evaluation protocol, "action forcing", continues 32 low-egomotion held-out contexts (29 of 30 scored contexts come from cities absent from training) under eight fixed compass commands plus a no-op. Control is scored by the same CoTracker-PCA readout and cross-checked with Farneback flow, Pi3X camera pose, and a blinded five-annotator study (Tables 3, 7, 9).

Quality is scored by five automatic failure detectors: DINOv2 style drift, a Qwen3-VL geometry probe, ORB-RANSAC relocation, RT-DETR conjuration and Laplacian-variance HF loss. They are combined with control into a "joint pass rate". On that metric the model is statistically tied with minWM and Matrix-Game 3.0 (57.5 vs 58.3 vs 54.2) and ahead of six other released world models run outside their training domain (Table 4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

- **S1. The critic ablation is clean and the effect is large.** No Critic keeps the same teacher, the same critic training and the same GPU-hours. Only the generator's gradient through the critic is switched off: lambda_act = 0 (Eq. 10; Table 28: 862 vs 857 GPU-h). The gap is not marginal:
  - readout control failure is 1.2% vs 85.8% (Table 2);
  - people pass single-axis rollouts 35/35 vs 5/32 (Table 3);
  - Default minus No Critic is +57.9 points, with a context-bootstrap interval of [+43.0, +71.5] (App. B, p. 16).

  The training-time FLIP curves (Figs. 7-9) show the mechanism directly. Without the critic, agreement with sign-flipped commands stays negative on the common source motions while agreement with observed commands stays positive. That is the copycat signature the paper describes.
- **S2. Counterfactual evaluation addresses a real flaw in observed-command evaluation.** The paper argues correctly (Sec. 4.1, 4.2, App. G.1) that agreement with the real continuation rewards context copying. Starting from rest and forcing commands, plus sign-flipped held-out moving windows (Fig. 5, Fig. 9), is a sound counterfactual design. Figure 10 (No AdaLN: high GT agreement, negative FLIP) is a convincing demonstration of why GT agreement alone misleads.
- **S3. The readout is triangulated with independent measures.** The training readout is checked against measures it never trains on:
  - real-footage human labels and telemetry (Table 5: direction AUCs of 0.96-1.00), with inter-annotator agreement reported (Table 6);
  - Farneback flow and Pi3X pose on generated rollouts (Table 9; Table 10 recomputes the joint pass rate under pose).

  Every conclusion is stated to survive the change of readout. The near-static rule is validated against people (AUC 0.967, p. 17).
- **S4. The statistics and negative results are reported honestly.** Joint-pass comparisons use paired context bootstraps that keep all commands of a context together (App. L.3). The paper states plainly that it cannot order Default, minWM and Matrix-Game 3.0 (Sec. 4.4; abstract). It also reports:
  - threshold sensitivity over 21 settings (p. 37);
  - leave-one-quality-test-out results (Table 30), including the cases that favour minWM;
  - a leave-self-out check of the HF reference (Table 29).

  It acknowledges single training seeds (App. L.2), in-sample instrument validation (Sec. 4.2) and poor left-diagonal turning (Table 1; App. B). Fixed noise seeds per block (App. F.1) make within-context comparisons across commands paired.
- **S5. The baseline protocol is documented thoroughly.** App. F.2 gives every command mapping (Tables 13-15), the authored backward and no-op extensions, and turn matching. It also covers a text-prompt neutrality check that removes motion words from the stationary prompts and gives each model's native resolution (Table 11), with a resize robustness check (p. 20).
- **S6. The diagnostics go beyond a single score.** Failure-profile plots (Fig. 31), wedge plots (Figs. 15-20) and per-direction tables (Tables 2, 12, 16) show which directions fail for which model rather than only aggregates.

### Weaknesses

**W1 (major). The control criterion checks sign only, which inflates the headline compound-command numbers.** A rollout passes if every commanded axis moves with the right sign and the rollout is not near-static (Sec. 4.1). No minimum magnitude is required per axis. As a result:
- the readout passes 100% of Default's 71 study rollouts while people pass 63.4%. Every disagreement is a diagonal, and kappa = 0.00 (Table 7);
- people pass only 10/36 of Default's diagonals, and only 1/21 left diagonals (App. B, p. 16-17);
- Pi3X shows the left diagonals turning about 18 degrees against 53 degrees for a pure left turn (Table 1).

The paper explains this as people under-reporting small turns during forward travel (Table 8). That is plausible, but the same table shows the gyroscope agreeing only about 63% for such turns on real footage. Either way, the contributions list (p. 3: "passes 97.9% of rollouts, diagonals included") and the claim that the model "combines throttle with steering" (Sec. 1, Sec. 5) rest on a lenient criterion for diagonals. I would like to see a per-axis magnitude criterion, for example a minimum fraction of the pure-axis response or a degrees threshold under Pi3X, reported alongside the sign rule for all models.

**W2 (major). The quality instruments are weakly validated, and the joint metric is sensitive to them exactly where comparisons are close.**
- Validation AUCs are modest: 0.68-0.78 (Table 18).
- The instruments' combined verdict agrees with people's any-error verdict at kappa = 0.40 (Sec. 4.2).
- Validation sets are small: 13-36 positives, and conjuration uses an enriched set of 37.
- Instrument choices were made on the same annotations (acknowledged, Sec. 4.2).
- The HF instrument is validated only on the authors' own ablations (112 rollouts, 13 positives; App. I.5) yet is applied across external models.
- Table 25 shows that HF went from an "original analysis" with AUC 0.85 to a deployed family-balanced reference with AUC 0.68. That records a sequence of analysis choices.

Within the tied group, dropping conjuration moves Default minus minWM to -10.4 [-24.6, +4.2], and dropping HF moves it to +7.9 (Table 30). The paper is careful not to claim an ordering. Still, the "significantly below Default" verdicts against the other six models depend on these instruments plus out-of-domain effects (W3). A direct blinded human quality judgement per model, even pass/fail on about 50 rollouts per model, would carry more weight than instruments with AUC near 0.7.

**W3 (major). The cross-model comparison is heavily confounded.** All external models run outside their training domain. Backward and no-op commands for several pose-conditioned models are authored by the paper (App. F.2, "Authored interface extensions"), and several baselines expose no magnitude or no backward primitive (App. F.2; Matrix-Game 2.0 backward keys "not exercised in the model's released benchmark protocol"). Turn-matching increments were calibrated on four contexts (1, 7, 16, 23) that are also evaluation contexts (App. F.2, p. 21), which is a small contamination. Several baselines are partly penalised for relocation and geometry failures that grow with larger turns (App. F.2). The paper acknowledges the domain difference (Table 4 caption). Even so, the abstract's "significantly below it" for six models measures transfer of other systems to FrodoBots through authored mappings more than it measures the method. Only the in-domain ablations isolate the contribution.

**W4 (major). Simpler remedies for copying are argued against but not tested.** Section 3.3 ("What other remedies change") argues that classifier-free action guidance, flip augmentation, context noise, longer training and an offline motion regressor all train L_flow alone. These are design arguments, not experiments. CFG with action dropout is the standard fix for weak conditioning, and its cost is inference-time compute rather than training compute. Without at least a CFG-at-inference No Critic run, the claim that "at equal training compute, the critic is the difference" (abstract) holds against No Critic but not against the obvious alternatives.

**W5 (minor). The human-study statistics ignore clustering.** The Wilson intervals in Tables 3 and 7 treat rollouts as independent. Rollouts share 30 contexts, and windows are judged by rotating annotators. A context-cluster bootstrap, which the paper already uses for the Default minus No Critic difference, should be used throughout. Further issues:
- Matrix-Game 3.0, which is statistically tied in the joint metric, is absent from the human study.
- Study subsets are random rather than stratified by command type, so pass rates mix single-axis and diagonal shares that differ by model (71 rollouts for Default vs 50 for the others).
- Agreement with people (kappa 0.84) is measured on only 25 doubly judged rollouts.

**W6 (minor). Single training seed and a single sampling noise sequence.** Each variant is one run (App. L.2), and every rollout uses the same per-block noise seed (App. F.1). The intervals therefore capture context variation only, not training or sampling variation (acknowledged on p. 38). For the main ablation the effect size makes this acceptable. For the ablation ordering in Tables 16-17 and the turn-asymmetry findings, it is not; the paper rightly labels these "indicative".

**W7 (minor). The benchmark design limits what "control" means.** All 32 contexts start from low egomotion (App. F.1). This makes motion attributable to the command, but the copying-vs-control test on moving contexts exists only as training-time FLIP curves over held-out windows (Figs. 5, 8, 9), not as a scored benchmark with intervals. Rollouts last 6 s, and the backward commands (-0.5) lie outside the -0.3 training support (Sec. 4), which the paper notes. No distributional fidelity measure (e.g., FVD or LPIPS under observed commands against the real continuation) is reported for quality. The argument against FVD for counterfactual rollouts is sound, but under observed commands a paired reference exists and would complement the failure detectors.

**W8 (minor). Presentation is dense and hard to read.** The abstract packs eight or more numbers and several undefined terms (minWM, "joint test", "sign-correct"). The main text depends on the appendix for almost every claim (Sec. 4.1 alone cites Tables 7-10, 16, 19 and Figs. 5, 6, 9). Terms like "conjuration", "family-balanced reference" and "peer-relative" are introduced in passing. Some key details are relegated to appendices: the sign-only pass rule, the authored baseline extensions, and the in-sample instrument selection. Figures 31 and 32 are nearly unreadable at print size. My Presentation score of 2 reflects readability, not missing information; the paper is unusually complete.

**On originality.** Low-dimensional optical-flow subspaces for egomotion are old (Roberts et al., 2009, cited). Supervising a generator through a learned predictor of a non-differentiable measurement resembles reward or critic fine-tuning and ControlNet++-style cycle consistency. What is new is the combination:
- an online latent critic of the generator's one-step estimates;
- an action space defined as that same measurement;
- a counterfactual evaluation that exposes copying.

The combination is clear and useful, though each piece has precedent. Significance is limited by a single dataset and robot, 2-DoF planar control, a 1.3B backbone and 6 s horizons (Sec. 5).

## 3. Scores

- **Soundness: 3 (good).** The central ablation is well controlled and triangulated by flow, pose and people. Deductions are for the sign-only control rule (W1), in-sample and weakly validated quality instruments (W2), and untested alternative remedies (W4).
- **Presentation: 2 (fair).** The paper is complete and honest but very dense. The abstract and Sec. 4 are hard to parse without the appendix, and decisive protocol details sit in appendices (W8).
- **Significance: 3 (good).** Label-free control of a real-world video world model, with a clear copying diagnosis, is relevant to the community. The scope is narrow (one robot, planar 2-DoF).
- **Originality: 3 (good).** The pieces have precedent, but their combination and the counterfactual evaluation are new and well motivated.

## 4. Key Questions for Authors

1. **Magnitude-aware control (W1).** Please report control pass rates under a per-axis magnitude threshold, for example yaw of at least 25% of the same model's pure-turn median under Pi3X, or a fixed degree threshold, for Default and all baselines. If Default still leads or ties on compound commands, my concern about inflated diagonal claims is resolved and I would raise Soundness. If diagonal pass rates fall to near the human 28% (10/36), the contribution claims about composition should be restated as "single-axis control plus partial composition".
2. **CFG baseline (W4).** Was No Critic, or an action-dropout variant, ever evaluated with classifier-free action guidance? If CFG at w around 2-4 closes most of the 85.8% vs 1.2% gap, the claim should shift from "the critic is the difference" to "the critic matches guidance without inference cost". That is still useful but less strong. If CFG does not help, that substantially strengthens the paper.
3. **Human quality judgement (W2).** Can you report a direct blinded human verdict ("any visible error": yes or no) per model on a stratified sample, with context-clustered intervals? This would test whether the instruments' "significantly below" verdicts hold. If people agree with the instrument ordering, my main concern about the quality comparison is resolved.
4. **Clustered human intervals (W5).** How do the Table 3 and 7 intervals change under a context-cluster bootstrap? Why was Matrix-Game 3.0 excluded from the human study? If clustering widens the intervals substantially, the human-study claims should be hedged accordingly.
5. **Calibration contexts (W3).** Do the turn-matched baseline results change if contexts 1, 7, 16 and 23 (used to calibrate yaw increments) are excluded from scoring? A small change would settle this minor contamination concern.

## 5. Limitations

Mostly adequate. Section 5 lists the untested axes, the single dataset, the use of the training teacher as readout, the people-pass rate on diagonals, in-sample instrument validation and out-of-domain baselines. The Impact Statement addresses public-footage privacy (manual exclusion of faces) and misuse. Suggestions:
- (a) State in the main text that the control criterion checks sign only.
- (b) State that six-model "significantly below" verdicts are confounded by domain and authored interfaces, not only in a table caption.
- (c) Note that there is a single training seed and a single sampling noise sequence.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4.** I am confident in my assessment of the evaluation methodology. I have not checked the reported numbers against code or videos.

## 8. Ethical concerns

None beyond what the paper discusses. The training and evaluation data are public street footage containing people. The authors report manual exclusion of windows with identifiable faces (Impact Statement), which seems an appropriate safeguard.

## 9. Three main reasons for the recommendation

1. **The central claim is well supported.** An equal-compute ablation in which only the critic's gradient is removed takes control failure from 1.2% to 85.8%. Flow, camera pose and blinded people confirm it (35/35 vs 5/32 single-axis; +57.9 points [+43.0, +71.5]), and training-time FLIP curves show the copying mechanism.
2. **The evaluation is careful and honest, but its criteria are lenient where it matters.** Control passes on sign alone, so diagonals score 97.9% on the readout but 10/36 with people. The quality instruments have in-sample AUCs of 0.68-0.78, and the joint metric cannot separate the model from minWM or Matrix-Game 3.0.
3. **The comparative claims are limited.** Simple alternatives such as classifier-free guidance are argued against rather than tested. Cross-model wins are confounded by out-of-domain baselines with authored interfaces. Everything rests on single-seed runs on one dataset, so impact is real but limited.
