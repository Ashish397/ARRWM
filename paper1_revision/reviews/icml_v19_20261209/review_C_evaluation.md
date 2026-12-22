# ICML 2026 Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Underlying Egomotion Bases"

Reviewer focus: evaluation methodology, metric validity, experimental statistics.

---

## 1. Summary

The paper asks whether a video world model with planar egomotion control (throttle and yaw) can be trained from real video when no recorded actions, telemetry, calibration or estimated camera trajectories are used. The pipeline is:

1. **Action recovery.** Run CoTracker on a fixed 10x10 grid over 12-frame (0.6 s) chunks of FrodoBots rover video. Stack the mean per-frame displacements into a 200-d vector, take PCA over the training set, and scale and tanh-squash the top 8 scores. Components 0 and 1 (58.2% and 20.2% of variance) are read as throttle and yaw and used as the 2-d control input. A "null" command is calibrated by projecting an all-zero displacement field (Eq. 5).
2. **Generator.** Wan2.1-T2V-1.3B with LoRA, conditioned through AdaLN and action tokens, trained with flow matching on about 88 h (about 64K windows). Reverse-motion windows (about 55 min, found with an earlier version of the encoder) are oversampled 6x.
3. **Latent egomotion critic.** A 3D CNN (59.3M parameters) is trained online to predict the 8-d CoTracker-PCA readout of the decoded one-step clean estimate x̂_clean. The generator is then trained to make the frozen critic's prediction match the real window's 8-d code (λ_act = 0.3). No gradient goes through the VAE decoder or the tracker.
4. **Evaluation.** "Action forcing": 32 low-egomotion held-out contexts (30 after excluding two wet-lens contexts) x 8 constant compass commands of norm 0.5, plus one no-op per context.
   - *Control* passes if each commanded axis has the right sign under the same CoTracker-PCA readout and the rollout is not near-static (≤600 ORB-RANSAC inliers between the first and 6 s frames). The readout is cross-checked with Farnebäck flow and Pi3X pose.
   - *Quality* uses five self-built instruments: DINOv2 drift for style, a Qwen3-VL probe for geometric corruption, ORB-RANSAC against a peer panel for scene relocation, an RT-DETR temporal rule for conjuration, and Laplacian-variance loss against a peer median for high-frequency (HF) degradation.
   - The *joint pass rate* requires passing control and all five quality instruments.
   - Eight released world models are scored "as reference points, not a ranking".

**Headline results.**
- Control pass: 98.8% for Default against 14.2% without the critic (Table 1, Table 6). Pi3X gives 97.9% against 16.2%.
- Reversal and diagonal composition work despite scarce reverse data.
- No-op rollouts are stable (0/32 flagged).
- Joint pass rate: Default 57.5%, minWM 58.3%, Matrix-Game 3.0 54.2%. The context-bootstrap CIs on these gaps span about ±15 points, so the three cannot be ordered. The other six baselines are significantly lower (Table 2, App. L.3).

The paper scopes its claim as existence and sufficiency ("can be trained at all"). It does not claim superiority over labelled or pose-derived actions.

---

## 2. Strengths

1. **Counterfactual evaluation design.** Contexts are chosen to have low egomotion (App. F.1). The training-time GT-vs-FLIP analysis (App. G.1, Figs. 7–9) shows that GT-command agreement can come from the model simply continuing the context's motion. Fig. 9 is a useful cautionary example: tokens-only conditioning has high GT agreement and anti-aligned FLIP. This should be standard practice in action-conditioned video evaluation.
2. **Independent check of the training readout on generated video.** The obvious worry is that the critic distils the same readout used for scoring. The paper addresses it directly: Farnebäck flow and Pi3X pose give 98.3% and 97.9% control pass for Default, against 98.8% under CoTracker-PCA (Table 6). Recomputing the joint pass rate with Pi3X control verdicts changes nothing material (Table 7). The paper also notes that the readout may favour its own model slightly (lines 316–321). This is the right kind of evidence, honestly reported.
3. **Validation of the readout on real footage.** Blinded human labels (56 clips, three annotators, agreement reported in Table 5), telemetry (1,258 rides, Figs. 1c–d and 3, per-location-group correlations) and pose all agree on direction (Table 4). The weakness of magnitude agreement (r ≈ 0.3–0.4) is reported, not hidden.
4. **The critic ablation shows a large effect, and its failure mode is diagnosed.**
   - Removing the critic takes control failure from 1.2% to 85.8%.
   - 165/240 of the No Critic rollouts are near-static, and the moving ones pass at about chance (45.3%).
   - The wording is suitably limited ("within this budget"; no CFG; no longer training).
5. **Statistical reporting is better than usual for this subfield.**
   - The bootstrap resamples whole contexts (all eight commands together), which respects the clustering.
   - CIs are reported for every Default-vs-baseline gap, with an explicit "not an equivalence test" caveat.
   - A 21-setting threshold-sensitivity sweep is included (L.3), and the paper says openly that minWM's standing depends on the near-stasis threshold (39–70%).
   - Single-seed status is stated, with compute costs (L.2, Table 24).
6. **Reporting is transparent overall.** This includes per-command failure tables, per-rollout failure profiles (Fig. 30), released reference artefacts for HF and relocation, the deterministic seeding scheme, the failed-generation policy, the authored baseline interface extensions (F.2), turn matching that favours the baselines, and prompt neutralisation for the no-op.

---

## 3. Weaknesses (most serious first)

### W1. The quality instruments are weakly validated and selected in-sample, yet they carry most of the joint pass rate (major)

- Agreement with human labels is modest (Table 14): AUC 0.72 for style (20 positives/100), 0.78 for geometry (36/100), 0.70 for relocation (18/97), 0.68 for HF (13/112) and F1 0.89 for conjuration (15 positives plus 22 hand-picked negatives).
- With these positive counts, approximate 95% intervals (Hanley–McNeil) are about [0.58, 0.86] for style, [0.56, 0.84] for relocation and [0.51, 0.85] for HF. The HF interval only just excludes chance.
- The paper states that each instrument was "chosen among candidates on the same annotations it is reported on, so these are in-sample" (lines 370–372). The candidate tables (Tables 17–21) make the selection effect visible: 6–7 candidates per instrument, with the best one deployed and its in-sample AUC reported.
- The conjuration rule has at least four hand-set thresholds (onset ratio 5.0, zoom re-detection 0.50, back-match 0.65, plus confidence, area and border rules). Its F1 is reported on the same enriched set, apparently the one used to develop the rule. Precision 1.00 on 22 curated negatives says little about the false-positive rate over 3,600 natural rollouts.
- The deployed thresholds (DINOv2 cosine distance > 0.72, B > 150, < 50 inliers, > 600 inliers) are described as "not tuned on the labelled set", but no source is given for them.
- Only AUCs are reported. Sensitivity and specificity at the deployed operating points, which are what the failure rates actually use, are not.
- The joint pass rate is an AND over five such classifiers plus control, so instrument false positives compound. The only end-to-end validation is "any flag vs. any visible human-judged error" on 97 rollouts (74% agreement, κ = 0.40), which is moderate.

*To resolve:*
- Validate on a fresh, held-out annotation set drawn as a stratified random sample over all models: blinded to model identity, collected after the instruments were frozen, with sensitivity and specificity at the deployed thresholds and CIs.
- Report a human-judged joint pass rate per model on a random subset (e.g., 40–60 rollouts per model) next to the automatic one.

### W2. The quality references use peer panels that include the model being scored, and the deployed HF variant is the least valid one tested (major)

- **HF candidate in its own median.** The HF score is the loss relative to the same-scene median of a seven-member panel that "includes the candidate when it is a panel member" (H.4/H.6). Fig. 20's caption admits the consequence: "many of its scores are exactly zero". A panel member that is the median for a scene cannot exceed B > 150 on that scene by construction. Default is always a panel member. LingBot v2, Matrix-Game 3.0 and ABot-World-0 never are, because the panel was frozen before they were added. The paper notes this "may favour members" (line 382) but does not quantify it.
- **HF variant choice.** Table 21 shows the deployed family-balanced HF variant has AUC 0.68, against 0.85 for the original analysis and 0.78 for the original-panel rescore. The sibling-relative dark-channel score (0.82) was never rescored under the family-balanced reference. Presumably the balancing removes a different bias, but the paper should say which bias, and why it outweighs a 0.17 drop in AUC.
- **Relocation reference.** Relocation counts a rollout as "same place" if it matches any eligible reference, including other models' 6-s endpoints.
  - The panel was frozen with release-setting (not turn-matched) baseline rollouts.
  - It still contains HY-World 1.5 WorldPlay, which is "no longer evaluated" and is not otherwise discussed.
  - It is unclear whether endpoints are matched per command or pooled over commands for a scene.
  - Matching another model's hallucinated endpoint is not evidence of scene fidelity.

*To resolve:*
- Use a leave-candidate-out median for HF for every model, including Default, and report how Table 2 changes.
- Report relocation against real context frames only, as a sensitivity row.
- Explain the HY-World inclusion and the per-command matching rule.

### W3. No standard or external-protocol evaluation, and no human judgement of control on generated video (major)

- All quality and control numbers come from the authors' own instruments. The paper says counterfactual rollouts lack ground truth, which is true. But observed-motion (GT-command) continuations on held-out rides do have a real continuation.
- Standard paired metrics on those (LPIPS, PSNR, SSIM, FVD/FID over held-out windows) and pose-error metrics (Pi3X RotErr/TransErr against the real continuation, as in camera-control papers) would anchor the custom diagnostics to familiar measures. This is the norm for navigation world models such as NWM (Bar et al., 2025), which the paper cites.
- Line 322 states that "No human has judged command direction on generated rollouts". With 240 rollouts per model and a 0.6-s-window human protocol already in place for real footage (App. B), a blinded human direction study on a random subset is cheap. It would close the remaining circularity concern more convincingly than a third automatic readout.
- No reference-free standard suite is run as a sanity check either (e.g., VBench-style dimensions, to verify).

*To resolve:* Add paired fidelity and pose-error metrics under GT commands on held-out rides, and a blinded human direction and quality study on a random subset of rollouts.

### W4. Quality is confounded with how far a rollout moves, and the joint pass rate depends on which instruments are included (major for the cross-model part; minor for the existence claim)

- **Motion confound.** The paper concedes (lines 376–379) that relocation, HF and style failures grow with realised motion, and that quality is not reported at matched realised motion. Turn matching addresses only yaw for three models; forward speed is not matched.
  - Default appears to be a comparatively slow mover (median turn 37°; Fig. 2 shows sub-unit gain).
  - A model that moves slowly but correctly is mechanically favoured by relocation and HF.
  - The near-static criterion (a fixed 600-inlier cut) interacts with this. minWM's joint pass rate ranges over 39–70% with that one threshold.
- **Instrument dependence.** The ordering between Default and its nearest competitors depends on the conjuration instrument. It was built after observing that "certain models are prolific in it" and flags minWM in 14.2% of rollouts against 0.2% for the authors' variants. The 21-setting sweep scales thresholds but never removes an instrument.

*To resolve:*
- Report quality stratified by (or regressed on) realised CoTracker or Pi3X motion magnitude.
- Report leave-one-instrument-out joint pass rates.
- Report the joint pass rate with near-static handled as a separate category rather than as a control failure.

### W5. The significance of the existence claim is limited because no matched alternative label source is tested (major for significance, not for correctness)

- The paper scopes its claim as "can be trained at all", not "better than labels". But label-free egomotion control from real video is already done with estimated camera trajectories: Yume (MegaSaM) and GEM, both cited. The paper's own App. B shows that Pi3X pose agrees with humans as well as PCA does on real footage.
- So the open question is not whether actions can be recovered from unlabelled video. It is whether the PCA-of-tracks representation and the latent critic contribute anything beyond a pose-derived 2-d label run through the same pipeline.
- Without at least one same-data comparison (pose-derived throttle/yaw, or telemetry as an upper bound, both under the same critic), the reader cannot tell what the specific representation buys. The paper does argue that pose fails on 127/1,920 early-model rollouts, which motivates the readout choice for the critic. That argument does not apply to the conditioning labels, which come from real video.
- The external baselines differ in data, domain, backbone and interface, and only Default is in-domain. They therefore cannot substitute for this comparison, as the paper itself says.

*To resolve:* One same-data, same-budget run conditioned on Pi3X-derived (or telemetry) throttle/yaw, with the identical critic and evaluation.

### W6. The ablations rest on single training runs, and the critic ablation is tied to the training budget (minor to major)

- Each variant is one seed, which the authors acknowledge. The 98.8% vs 14.2% gap is far beyond any plausible seed variance, so the headline is safe.
- The secondary ablation claims are within the range where seed variance could matter: pca2 and Batch16 weakening reversal (20–30% vs 0% failure on backward commands, n = 30 per cell), Batch64 vs Default, and the No Act Tok effect.
- The No Critic comparison holds only at 5,000 steps without action CFG. Action-conditioned flow matching on a frozen-backbone LoRA may simply need longer. The near-static failure mode (165/240) also suggests the critic may act partly as an "anti-stasis" regulariser rather than purely as a directional signal.

*To resolve:*
- A No Critic run at 2–3x the steps (or with action CFG).
- Two extra seeds for Default and No Critic only, which costs about 3.4K GPU-h by Table 24.
- An analysis of whether the critic's effect survives when near-static rollouts are excluded from both arms.

### W7. The control criterion is sign-only and lenient, and the response-curve statistics are pooled (minor)

- Control passes if each commanded axis has the right sign and the rollout is not near-static. Uncommanded axes are unbounded (e.g., yaw under ↑) and there is no minimum magnitude. A 1.2% failure rate under this criterion says less than it appears to about controllability. A magnitude-aware or angular-error criterion (e.g., the angle between the commanded and realised 2-d vectors, or the fraction within ±45°) would be more informative.
- Fig. 2 pools evaluations from the last 1,000 training steps (F.3), i.e. several checkpoints. It shows ±1 SEM treating those samples as independent. The forward and backward branches also use different context distributions, as acknowledged.
- The claim that "measured response grows with command magnitude" is shown only in readout units, and the readout's magnitude agreement with telemetry and humans is weak (Table 4: r = 0.29–0.39 against telemetry). The graded-response claim should be phrased as "graded in image-space readout units".

### W8. The evaluation set is small and its split is unclear (minor)

- 30 contexts from held-out rides in one dataset. It is not stated whether held-out rides come from training cities.
- The turn-matching calibration used four of the evaluation contexts (1, 7, 16, 23). This is small leakage, and it favours the baselines, but it should use separate contexts.
- The low-egomotion context filter uses the same PCA readout. This is reasonable, but it means the context distribution is defined by the evaluated representation.

---

## 4. Claims and evidence

| # | Claim (location) | Evidence | Verdict |
|---|---|---|---|
| C1 | The PCA of tracked displacement recovers signed throttle/yaw that agree with human labels as well as telemetry does (Abstract; lines 75–80, 309–315; App. B) | Table 4: direction AUCs ≥ 0.98 for PCA; yaw 0.980 vs telemetry 0.901; Figs. 1c–d and 3: monotonic medians across 1,258 rides; per-city r ranges | **Supported** for direction. Magnitude agreement is weak (r ≈ 0.3–0.4), and the paper says so. |
| C2 | The model follows directional commands on held-out contexts: 98.8% control pass (Abstract; Table 1) | Table 1; Table 6: flow 98.3%, Pi3X 97.9% | **Supported** under a sign-only criterion (W7). Independent readouts mitigate the circularity, but no human check exists (W3). |
| C3 | Within the budget, control depends on the critic: 98.8% → 14.2% (Abstract; Sec. 4.1; Table 1, Table 6) | Tables 1 and 15; Pi3X 16.2% | **Supported** for a single seed at 5k steps without CFG. The causal reading beyond this budget is not established (W6). The paper's wording is appropriately limited. |
| C4 | The model learns to reverse despite < 1% sustained reverse footage (Abstract; Sec. 4.1; Fig. 2) | Table 1 (↓, ↙, ↘ failures 0–7%); Fig. 2; App. B "Backward turns" (Pi3X 95.0%) | **Supported**, with 6x oversampling selected by an earlier encoder version. Oversampling is not ablated (acknowledged), so "despite" should mention oversampling more prominently. |
| C5 | Response grows with command magnitude within the training support (Abstract; Fig. 2, Fig. 6) | Fig. 2: pooled checkpoints, readout units, different context sets per branch | **Partially supported**. Graded in readout units only, with pooled SEM (W7). |
| C6 | Throttle and yaw combine under diagonal commands (Abstract; Sec. 4.1; Table 1) | Table 1 diagonal rows 0–7% failure for Default; Figs. 14–15, 17–18 | **Supported** for sign. No measure of composition accuracy (e.g., angle error). |
| C7 | Stable no-op under the calibrated null (Sec. 4.3; Tables 22–23) | 0/32 flagged; Movement 2.3 vs minWM 3.0; Still 88% | **Supported**, with the caveat that only our model gets a calibrated null (acknowledged) and n = 32. |
| C8 | Quality instruments are each validated against human judgement (Sec. 4.2; Table 14) | AUC 0.68–0.78, in-sample selection, small positive counts | **Weakly supported** (W1, W2). |
| C9 | Default's joint pass rate is comparable to the best released models and significantly above six (Sec. 4.4; Table 2; L.3) | Context bootstrap CIs; 21-threshold sweep | **Statistically supported conditional on the instruments.** Confounded by domain (acknowledged), motion magnitude (W4), panel membership (W2) and instrument inclusion (W4). The authors' "reference points, not a ranking" framing is appropriate. Table 2's ordering and the Section J prose ("limit its usefulness") drift beyond it. |
| C10 | The critic predicts from the latent rather than copying y (Sec. 3.3; App. E) | Input-shuffling variance shares: 91–96% from the latent for throttle | **Supported** for the critic. It does not by itself rule out the generator exploiting critic errors. The external Pi3X result is the stronger evidence against that. |

---

## 5. Relation to prior work

The related-work coverage of action-conditioned video world models, latent actions and camera-from-video (Yume, GEM) is reasonable. Missing or under-discussed:

- **Reward and feedback fine-tuning of diffusion models.** The latent critic is a learned surrogate reward that is distilled from a non-differentiable perception pipeline and optimised by the generator. This connects to reward-gradient alignment for image and video diffusion (e.g., DRaFT, AlignProp, VADER; to verify exact scope) and to latent reward models that avoid decoding (to verify). ControlNet++ is cited, but the reward-hacking and over-optimisation literature is relevant to the question of whether the generator games the critic. The paper should position the critic relative to that literature.
- **Self-supervised egomotion and pseudo-action labels from driving or walking video.** Examples: SfMLearner-style egomotion, PPGeo (self-supervised geometric pretraining for driving policies; to verify), ACO / "learning to drive by watching YouTube" with inverse-dynamics pseudo-labels (to verify), and CityWalker, which trains urban navigation from web walking videos with visual-odometry-derived actions (to verify). These matter for the "actions recovered from video" claim beyond VPT.
- **Camera-control evaluation protocols.** CameraCtrl (v1) and MotionCtrl report RotErr/TransErr against estimated poses. These are a natural external anchor for W3. CameraCtrl II is cited.
- **World-model and video-generation benchmarks.** VBench and WorldScore (to verify), and WorldModelBench (to verify), as context for the decision to build bespoke instruments. Video-Bench, VideoScore, VideoPhy and VIEScore are cited.
- **Baselines.** HY-World 1.5 WorldPlay sits in the frozen reference panel but is neither cited nor evaluated (H.4). Either cite it and explain its removal, or remove it from the panel.

---

## 6. Questions for the authors (most score-relevant first)

1. **Human checks on generated video.** Could you run a blinded human study on a random, stratified subset of generated rollouts across all models (e.g., 40 per model) that judges (a) command direction and (b) any visible quality failure? Please report the human-judged control and joint pass rates next to Tables 1–2. This is the single result most likely to change my score.
2. **Paired fidelity under GT commands.** For held-out windows conditioned on their own recovered actions, what are LPIPS, PSNR and FVD against the real continuation, and Pi3X rotation and translation error? How does the No Critic model compare on these?
3. **HF self-reference.** If the HF reference median for every candidate is computed leave-candidate-out (Default included), how do the HF column and the joint pass rate in Tables 2 and 3 change? Why was the family-balanced HF variant (AUC 0.68) deployed over the original-panel variant (0.78) or the dark-channel score (0.82)?
4. **Leave-one-instrument-out.** What are the joint pass rates for Default, minWM and Matrix-Game 3.0 with each quality instrument removed in turn, and with near-static rollouts treated as a separate category?
5. **Motion-matched quality.** Can you report relocation, geometry and HF failure rates as a function of realised motion magnitude (CoTracker or Pi3X), or on a magnitude-matched subset across models?
6. **Same-data alternative labels.** Is a run conditioned on Pi3X-derived (or telemetry) throttle/yaw, with the same critic, feasible? Even one run would show what the PCA representation contributes beyond the existence result already implied by Yume and GEM.
7. **Critic and budget.** Does No Critic acquire control with 2–3x the steps or with action CFG? Of No Critic's 75 moving rollouts, is the 45.3% pass rate distinguishable from chance for each command type?
8. **Threshold provenance and annotation protocol.** How were the deployed thresholds (0.72, 150, 50, 600 and the conjuration constants) chosen, and on what data? Who produced the quality labels? Were annotators blinded to model identity? How were the 100-rollout validation subsets sampled (which models, which commands)?
9. **Relocation panel details.** Are reference endpoints matched per command or pooled per scene? When a turn-matched baseline is scored, is its own release-setting endpoint excluded?
10. **Data split.** Are held-out rides from cities that appear in training? How were the 32 contexts drawn among eligible windows?
11. **Response curves.** Fig. 2 pools in-training evaluations over the last 1,000 steps. Do the curves look the same at the single step-5,000 checkpoint that Table 1 evaluates?

---

## 7. Clarity and presentation issues

- **Abstract (lines 013–052).** Very dense. It mixes the method, three validation sources, a baseline statement and caveats in a single paragraph. The "98.8% to 14.2%" number should name its criterion (sign-only plus not near-static).
- **Lines 296–300 and 413–416.** "We report all directional results over 240 rollouts per model". The 32 → 30 context exclusion is explained only in App. H.1. A one-line reason in the main text would help.
- **Section 4.2 (lines 362–384).** The peer-relative nature of HF and relocation, and the fact that the candidate can sit in its own reference, are central to interpreting Table 2. At present they appear only as a parenthetical and in Fig. 20's caption.
- **Table 2 ordering and Section J prose.** The table is sorted by joint pass rate with Default first. The text says it "is not a ranking", and the App. J wording ("limit its usefulness") reads as a ranking. Consider alphabetical order, or grouping by interface type.
- **Fig. 2.** The axis labels are unreadable at print size. The forward branch comes from a different context set than the backward branch, which the caption should say. The pooling of checkpoints should also be stated in the caption.
- **Table 14.** Add sensitivity and specificity at the deployed thresholds, n positives and negatives, and CIs on AUC.
- **App. B, Table 4.** Throttle AUC values are hard to align with the rows in the PDF layout. Please check the table's typesetting.
- **App. E vs Sec. 3.3.** W_g in Eq. 9 is described as weights "1 and 0.33 with separate means". App. E writes "0.3333 MSE". A single explicit formula in the main text would avoid the cross-reference.
- **F.1 reverse-window selection.** It used "an earlier version of our unsupervised action encoder". Please specify how it differs from the final encoder, for reproducibility.
- **App. J, "A hypothesis on training data".** Speculative. Either support it or move it to the limitations.
- **Terminology.** "Action forcing" (the evaluation protocol) shares its name with the title's method, which risks confusing the method with the benchmark.

---

## 8. Overall recommendation

**Score: 3 (weak reject). Confidence: 4.**

The control results are real and well corroborated by independent readouts, the critic ablation is striking, and the statistical reporting (context bootstrap, threshold sweep, open caveats) is more careful than is typical. However, the quality half of the evaluation, and therefore every cross-model joint-pass statement, rests on in-sample-selected instruments with modest validity (AUC 0.68–0.78) and on peer references that include the scored model. There is also no human or standard-protocol check on generated video and no same-data alternative-label comparison, so both the evidential weight and the significance of the "existence" contribution beyond pose-based label recovery remain limited.

---

## 9. What would move my score up by one point

Either of the following, together with the cheap HF fix:

- **(a) A blinded human evaluation on a random, stratified subset of generated rollouts across all models.** It should judge command direction and visible quality failure, with human-judged control and joint pass rates and CIs reported next to Tables 1–2. If the human study broadly confirms the automatic verdicts, that would raise my score.
- **(b) Paired fidelity and pose-error metrics under GT commands on held-out rides,** plus leave-one-instrument-out and leave-candidate-out (HF) versions of Table 2.

A same-data pose-conditioned run (Q6) would address the significance concern and could move the score further.
