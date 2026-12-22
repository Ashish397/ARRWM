# Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

## 1. Summary

The paper asks whether a video world model can be made controllable using only unlabelled real-world video. The setting is planar egomotion of a city delivery rover (FrodoBots). The action space comes from no learned model. CoTracker follows a fixed 10x10 grid of points over 12-frame chunks, the stacked displacements are centred on the corpus mean, and PCA is applied. The two leading components, after per-component tanh squashing, serve as signed "throttle" and "yaw" coordinates (Sec. 3.2, Eqs. 3-5; Fig. 1a,b). A Wan2.1-1.3B DiT is LoRA-adapted to condition on these two coordinates through AdaLN and action tokens (Sec. 3.1).

The second ingredient is an online latent critic (Sec. 3.3, Eqs. 6-10). A frozen decoder-tracker-PCA "teacher" reads the motion rendered in the one-step clean estimate x̂_clean. A 59M-parameter 3D CNN critic learns to predict that 8-D motion code from the latent. The generator is then trained through the frozen critic to render the motion code of the real chunk, so no gradient passes through the VAE decoder or the tracker.

Evaluation is by "action forcing" (Sec. 4). The model starts from 30 low-egomotion contexts in held-out rides, 29 of them from cities not seen in training, and is held at one of eight constant compass commands for 6 s. Control is scored by the sign of the realised readout plus a near-stasis rule. It is also checked with Farneback flow, Pi3X pose, and a blinded human study of 235 rollouts. Eight released world models are run through hand-mapped interfaces as reference points. Five purpose-built quality instruments and a "joint pass rate" complete the evaluation.

The headline results are:
- **Critic ablation.** Removing the critic's gradient at equal compute drops readout control from 98.8% to 14.2%, and the human pass rate from 63.4% to 9.4% (Tables 1-2).
- **Backward driving.** The model drives backward despite about 1% reverse footage.
- **Human judgements.** People pass every single-axis rollout of the model, but only 10/36 diagonals (Table 2).
- **Joint pass rate.** It is statistically indistinguishable from minWM and Matrix-Game 3.0 (Table 3, Sec. 4.4).

The appendix adds:
- validation of the readout against telemetry, humans, flow and pose (App. B, Table 5);
- training-time GT-vs-FLIP probes (App. G.1, Figs. 7-10);
- baseline interface details (App. F);
- validation of the quality instruments (App. H-I);
- statistics (App. L).

## 2. Strengths and Weaknesses

### Strengths

**S1. The critic ablation is clean and convincing (soundness).** No Critic runs the same teacher and critic at the same cost and differs only in λ_act = 0 (Sec. 3.3, Table 27). The effect is very large:
- 98.8% vs 14.2% under the readout;
- similar under flow and Pi3X (Table 9);
- 63.4% vs 9.4% for blinded humans, difference +57.9 points [+43.0, +71.5] (Table 2, App. B).

Its training-time FLIP agreement stays negative from about step 1,000 to 5,000 (Fig. 9). This suggests that plain conditioning, in this regime, learns to continue the context and is not merely slow to learn control. This is the paper's most solid and most transferable finding.

**S2. Counterfactual evaluation is the right test, and the GT-vs-FLIP diagnostic is a useful methodological contribution.** Agreement with observed commands can come from continuing the context, so it can masquerade as control. Figs. 7-10 show this concretely: the tokens-only variant has high GT agreement but negative FLIP agreement (Fig. 10), and No AdaLN passes only 7.8% of backward-containing commands despite identical reverse oversampling (Sec. 4.1). Researchers who train latent-action or IDM-conditioned world models and evaluate on observed-action replay should take note.

**S3. The readout is validated more carefully than usual.** On real footage it matches blinded human direction labels with AUC 0.996 for throttle and 0.980 for yaw, and does at least as well as telemetry (Table 5). Wheel speed and gyro rate rise monotonically with the PCA coordinates across 1,258 rides (Fig. 3), and 85.7% of sensor-confirmed reversing windows read as reverse (App. B). On generated video, three independent readouts agree within about 1 point for Default (Table 9). The human study is designed with care:
- non-author annotators, blind to model and command;
- each window judged by a different person;
- check clips with an exclusion criterion;
- a re-judging agreement check, κ = 0.84 (App. B).

**S4. Backward control from scarce data, and extrapolation beyond the training support.** Only about 55 min of sustained reverse motion exists (Sec. 4; App. E). Even so, Default reverses under pure and diagonal backward commands (Table 1: at most 7% failure on any backward command). Its backward throttle keeps growing past the -0.3 training support (Fig. 2). Several released baselines fail to reverse (Table 1; App. F.2).

**S5. Honest framing and reporting of uncertainty.**
- Cross-model numbers are explicitly called reference points, not a ranking (Sec. 4; Table 3 caption).
- Bootstrap intervals are given, and the paper says plainly that Default cannot be ordered against minWM or Matrix-Game 3.0 (Sec. 4.4; Table 28).
- Threshold-sensitivity and drop-one-instrument analyses are reported (App. L.3; Table 29).
- Single-seed runs are disclosed (App. L.2), and the instrument validation is acknowledged to be in-sample (Sec. 4.2).

### Weaknesses

**W1 (major). The main control metric is the quantity the generator is trained to match, and the independent human check exposes a real gap on compound commands.** The headline 98.8% (abstract; Tables 1-2) is measured with the same CoTracker-PCA pipeline that defines the training target. On the 71 human-study rollouts the readout passes 100%, but people pass 63.4%, with κ = 0.00 (Table 7). Every disagreement is a diagonal: people pass 10/36 diagonals, including 0/12 backward-left and 1/9 forward-left (App. B). The paper argues this is a gentle curve that people rarely mark on real footage either (Table 8), and Pi3X does register the turn. That argument is plausible, but it means the composition claim ("throttle and steering combine, as camera pose confirms", abstract and Sec. 5) holds only at a magnitude humans mostly cannot see. The diagonal command size (each axis 0.354, total norm 0.5; App. F.1) is the authors' design choice. A test with larger diagonals (e.g. 0.5 per axis, inside the forward support) would show whether composition is visible to people. Flow and Pi3X are external to training but not fully independent: flow measures the same image motion as point tracking.

**W2 (major). Without same-data comparisons, it is unclear which component carries the result, and the case for this action representation is weak.** The paper deliberately scopes out pose-conditioned, latent-action and recorded-command conditioning on the same data. It says it claims "this representation suffices, not that it is preferable" (Sec. 1 Scope; Sec. 5). Two of its own results undercut that scoping:
- **The critic is what makes control work** (S1), not the representation. Without the critic, the PCA coordinates give 14.2%.
- **The stated reason for preferring PCA over pose is weak, by the paper's own data.** That reason is that the readout must return a value on every sample. Yet Pi3X returns valid poses for all rollouts of all eight of the authors' variants (App. B, Table 9), and it matches human direction labels as well as PCA does (Table 5: pose vs human AUC 0.997 throttle, 0.989 yaw).

So the open question is whether Pi3X/MegaSaM yaw and forward translation, conditioned and supervised with the same critic, would do as well. Three comparisons would separate "label-free egomotion control is possible" (shown by Yume and GEM via estimated trajectories, Sec. 2) from "PCA-of-tracks plus critic is a good way to get it":
- a pose-derived 2-D action trained the same way;
- a recorded-command oracle (available in FrodoBots and already used as a check in App. B);
- a latent-action model grounded with a handful of labels.

The scoping is reasonable for an existence claim, but it narrows significance considerably (see W5).

**W3 (major). "The critic is the switch" is shown for one short LoRA budget and no guidance.** All variants train for 5,000 steps, roughly 1.25-5 dataset epochs, with LoRA on a frozen backbone (Sec. 4; App. L.1). No variant uses action dropout, so classifier-free guidance on the action is unavailable (Sec. 4.1). Many released camera- and keyboard-conditioned world models learn control without any consistency critic, given more training and often guidance. The FLIP curves in Fig. 9 argue against slow learning within 5,000 steps. They do not rule out a No Critic model trained longer, with full fine-tuning, or with action CFG closing much of the gap. The general claims (abstract: "The critic is the switch"; Sec. 5: "control depends on this supervision") should either be qualified to this regime or backed by one of these stronger no-critic baselines.

**W4 (major). Magnitude and scalability claims rest mostly on the trained-against readout, and its magnitude validity is weak.** The paper claims a response "that grows with command magnitude within the training support" (abstract; Fig. 2; Fig. 6). This is shown only in readout units. Humans score sign, not strength (App. B). The readout's own magnitude agreement on real footage is modest, and for throttle against pose it is nearly absent:

| Comparison (Table 5) | Magnitude r |
|---|---|
| Throttle, PCA vs human | 0.38 |
| Throttle, PCA vs telemetry | 0.39 |
| Throttle, PCA vs pose | 0.08 |

The authors themselves call the coordinates "a continuous proxy... rather than calibrated measurements" (App. B). A dose-response curve measured with Pi3X translation and rotation would make the "scalable" claim credible.

**W5 (major, significance). The scope is narrow.** The paper covers:
- one dataset, about 88 h, one rover platform;
- two degrees of freedom;
- 6-s rollouts at 832x480 with a 0.6-s context;
- contexts selected for the lowest egomotion (App. F.1).

The recipe needs egomotion to dominate tracked-motion variance (Sec. 1; Sec. 5), which makes it a crude global egomotion estimator. Low-dimensional flow subspaces for egomotion go back to Roberts et al. (2009), as the paper notes (Sec. 2). For the latent-action community, the core appeal of LAMs is that they handle actions that are not camera motion (agents, manipulation, game events), and the method does not address that. No downstream use of the world model (planning, policy evaluation) is shown (Sec. 5). The conceptual novelty of the critic is moderate. It is close to ControlNet++-style consistency feedback and to reward fine-tuning (Sec. 2), with the decoder-tracker reward distilled into latent space.

**W6 (minor). The evaluation contexts are chosen to be nearly static, which makes action forcing easier.** The intro says the model "follows commands chosen regardless of the context's motion" (Sec. 1). Yet all 30 benchmark contexts are the lowest-egomotion windows of their rides (App. F.1). Sign-flipped commands on moving held-out windows appear only in training-time probes and settled-response curves (Figs. 2, 6-8). A benchmark slice with moving contexts would support the claim directly, for example reversing while the context drives forward.

**W7 (minor). Unexplained left/right asymmetry on diagonals.** The median realised diagonal turn is:

| Diagonal | Median realised turn (commanded 0.354) |
|---|---|
| Forward-left | 0.354 |
| Backward-left | 0.310 |
| Forward-right | 0.523 |
| Backward-right | 0.507 |

This roughly 50% asymmetry (App. B) drives most of the human diagonal failures, but its cause is not discussed. Possible sources include the non-zero PCA origin m̄ (a_null is slightly forward/right, Eq. 5) or training-data turn statistics.

**W8 (minor). The critic is conditioned on the target code y.** The critic receives y, the real chunk's code, and the generator is trained to make the critic output y (Eqs. 7, 9). This opens an obvious shortcut. The input-shuffling analysis (App. E: latent explains 91-96% of throttle prediction variance) mitigates it, but no ablation removes y from the critic. The 2-6% (throttle) and 9.5-11% (all components) attributable to y is not negligible in a loss the generator directly minimises.

**W9 (minor). Cross-model quality comparisons carry little information.**
- **Domain confound.** Only the authors' model is evaluated in its own training domain (Table 3 caption).
- **Weak instruments.** The quality instruments have in-sample AUCs of 0.68-0.78, and agreement with "any visible error" is κ = 0.40 (Sec. 4.2; Table 17).
- **Calibration leakage.** Turn matching was calibrated on four of the evaluation contexts (App. F.2).
- **Ad hoc interfaces.** Several baseline interfaces were authored by the authors, e.g. backward motion for Astra and command-to-pose generators for WorldCam and LingBot v2 (App. F.2).

The resulting joint-pass "tie" with minWM (Sec. 4.4) is therefore hard to interpret, and it takes a large share of the 8 pages.

**W10 (minor). Single seed per variant (App. L.2).** This is acceptable for the critic ablation, given its size. It is not acceptable for orderings among the ablations in Table 4: pca4, pca2, Batch16 and No Act Tok differ by 10-35 joint points with no seed variance. The paper does flag these as "indicative".

**W11 (minor, presentation). The text is hard to read.**
- **Overloaded abstract and intro.** They pack in many conditional numbers ("in readout units", "within the study's precision", "35 single-axis rollouts... they judged"). Several read like rebuttal phrasing rather than a description of the contribution.
- **Diagonal result shown selectively.** The abstract stresses "confirm all 35 single-axis rollouts". It puts the 10/36 diagonal human result only indirectly ("a gentle curve they seldom mark").
- **Unreadable Table 1.** Its rotated headers are hard to parse.
- **Key results in the appendix.** Many essential results are only there: human study details, pose rescoring, no-op tables.
- **Method buried.** The core method is clear (Secs. 3.2-3.3), but the reader has to dig through hedges to find the claims.

### Ratings justification

- **Soundness 3 (good).** The critic ablation, external readouts and human study are careful. The headline numbers rely on the trained-against readout (W1, W4), and the critic's necessity is shown for a single budget (W3).
- **Presentation 2 (fair).** The text is dense and over-hedged, the abstract is selective, and key evidence lives in a 40-page appendix (W11).
- **Significance 2 (fair).** The paper offers an existence result for 2-DOF planar egomotion on one dataset. It has no comparison with pose-derived or other same-data action sources (W2) and no downstream use (W5).
- **Originality 2 (fair).** PCA flow subspaces for egomotion and perception-consistency or reward feedback for diffusion are both established. The combination, with latent distillation of the decoder-tracker reward, is new but incremental.

## 3. Scores

- Soundness: **3** (good)
- Presentation: **2** (fair)
- Significance: **2** (fair)
- Originality: **2** (fair)

## 4. Key Questions for Authors

1. **Same-data pose baseline.** Pi3X returns valid poses for all your own rollouts (App. B, Table 9) and matches humans as well as PCA does (Table 5). Could you train the same generator conditioned on Pi3X-derived forward translation and yaw, with the same critic architecture supervising Pi3X readouts? If it performs comparably, the contribution reduces to the critic, and I would weigh originality and significance lower. If PCA-of-tracks is clearly better, for example because pose fails on early-training x̂_clean, as you hypothesise in Sec. 2, that would substantially strengthen the case for the representation and could move me towards accept. A recorded-command oracle trained the same way would be similarly informative.

2. **A stronger No Critic baseline.** Does No Critic stay near 14% when trained longer (e.g. 2-3x steps), with full fine-tuning of the attention layers, or with action dropout plus CFG at inference? If one of these closes most of the gap, "the critic is the switch" should be restated as "the critic makes control sample-efficient", which is still useful but narrower. If the gap persists, the central claim holds more generally and I would raise significance.

3. **Visible composition.** People pass 10/36 diagonals (Table 2). Can you report human pass rates for diagonals with 0.5 on each axis (inside the forward support), and a Pi3X-measured dose-response curve for throttle and yaw? Clear human-visible composition and pose-confirmed monotone scaling would resolve W1 and W4. If larger diagonals still fail with people, the composition claim should be dropped from the abstract.

4. **Left/right diagonal asymmetry.** What causes forward-right and backward-right diagonals to turn about 50% more than the left-hand ones (0.51-0.52 vs 0.31-0.35; App. B)? Is it the non-zero origin m̄, sign-dependent PCA scale, or data imbalance? An explanation, or a fix such as centring at a_null, would increase my confidence that the action space is as symmetric and composable as Appendix A assumes.

5. **Critic conditioning on y.** What happens to control and quality if the critic is not given y? If performance is unchanged, I would discount the shortcut concern (W8). If it degrades, please discuss why conditioning on the target is safe when the generator minimises the critic's distance to that same target.

## 5. Limitations

Partly adequate. Sec. 5 lists the main technical limits:
- lateral motion and pitch are untested;
- one platform and one dataset;
- scenes dominated by moving objects;
- horizons beyond 6 s;
- no downstream use;
- no same-data pose or latent-action conditioning.

The Impact Statement covers faces (excluded by manual review), licensing and misuse. Suggestions:
1. State explicitly in Sec. 5 that the headline control numbers are measured with the training readout. Add that human-visible composition is limited (10/36 diagonals).
2. Note that the critic's necessity is shown for a single LoRA budget without action CFG.
3. Note that benchmark contexts are selected to be near-static.
4. Briefly discuss what kinds of actions the PCA-of-tracks recipe cannot represent: non-egomotion and agent-centric actions. This is the main point of contact with the latent-action literature.

## 6. Overall Recommendation

**3: Weak reject.**

## 7. Confidence

**4**: confident but not absolutely certain.

## 8. Ethical concerns

None beyond those addressed. The data is public CC BY-SA street footage, and windows with visible faces were excluded by manual review (Impact Statement).

## 9. Three main reasons for the recommendation

1. **The critic ablation is a strong, transferable result (positive).** With compute held equal, removing the critic collapses control under three readouts and under blinded human judgement (Tables 1-2, Fig. 9). The GT-vs-FLIP diagnostic is a valuable evaluation lesson.
2. **The representation is not compared with the obvious alternatives (negative).** There is no same-data comparison with pose-derived actions, recorded commands or grounded latent actions. Pose works on all of the authors' own rollouts and matches humans equally well (Tables 5, 9), so the paper cannot show that its PCA-of-tracks representation, rather than the critic, matters. The scope stays narrow: 2-DOF egomotion, one dataset, 6-s rollouts, near-static contexts.
3. **Key claims depend on the trained-against readout and weaken under independent checks (negative).** Composition is invisible to people on most diagonals (10/36). Scaling is shown only in readout units, with weak magnitude validity (Table 5, pose r = 0.08 for throttle). The critic's necessity is shown for a single short LoRA budget without guidance.
