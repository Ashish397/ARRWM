# Review: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

Reviewer expertise: evaluation methodology for generative video (metrics, human studies, statistics, benchmark design).

## 1. Summary

The paper trains an action-conditioned video world model from unlabelled real rover footage (88 h of FrodoBots, 11 cities) by adapting Wan2.1-1.3B with LoRA. The action space is not learned. A CoTracker 10x10 grid is tracked over each 0.6 s chunk, the displacement vectors go through PCA, and the two leading components (58.2% and 20.2% of tracked-motion variance) are scaled and tanh-squashed into signed "throttle" and "yaw" coordinates (Sec. 3.2, Fig. 1). These two coordinates condition the DiT through AdaLN and action tokens. The main idea is a latent critic (Sec. 3.3, Alg. 1). At each step a frozen decoder-tracker-PCA "teacher" reads the motion rendered in the one-step clean estimate. A 3D-CNN critic learns online to predict that readout from the latent. The generator is then trained through the frozen critic, toward the PCA code of the real training chunk (Eq. 9). The paper argues that, under teacher forcing, a conditioned generator can lower L_flow by continuing the context's motion ("copying"), and that the critic removes this shortcut.

The evaluation is a counterfactual "action forcing" benchmark (Sec. 4, App. F). It uses 32 lowest-egomotion contexts from rides not seen in training (30 scored). Each context is continued for 6 s under eight compass commands and a no-op. Control is a sign test under the training readout, with a near-static rule (ORB inliers). It is cross-checked with Farneback flow, Pi3X camera pose and a blinded five-annotator study. Generation quality is scored with five failure detectors validated against human labels (style, geometry, relocation, conjuration, high-frequency loss), which are combined into a "joint pass rate". The headline results:
- Removing the critic's gradient at equal compute raises control failure from 1.2% to 85.8% (Table 1/3). Human pass rates are 63.4% with the critic and 9.4% without.
- The model reverses despite about 1% reverse footage, and it holds still under a calibrated null command (Sec. 4.3).
- Its joint pass rate (57.5%) cannot be statistically separated from minWM (58.3%) or turn-matched Matrix-Game 3.0 (54.2%), and it is significantly above six other released models (Table 4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

S1. **Clean causal ablation of the central claim.** Default and No Critic share data, teacher, critic and compute (862 vs 857 GPU-h, Table 28); only lambda_act differs (Eq. 10). The effect is very large and agrees across four instruments: tracks, flow, pose and people (Table 1). Most of No Critic's failures are near-static rollouts (165/240, Table 19), which could be an artefact of the static-rule threshold. The paper addresses this: among No Critic's moving rollouts only 45.3% follow the command, against 99.2% for Default (Sec. 4.1; App. G.3 repeats this under flow and pose). The training-time GT-vs-FLIP probes (Figs. 7-9) show the mechanism directly. Agreement with the observed command stays high while agreement with sign-flipped commands stays negative for No Critic. This is the right diagnostic for copying, and the paper names the confound explicitly (Sec. 1, Sec. 4.1).

S2. **The benchmark is designed for the counterfactual question.** Choosing the lowest-egomotion contexts (App. F.1) makes copying show up as standing still, so motion can be attributed to the command. A fixed noise sequence across commands keeps the command as the only changing input (Sec. 4, App. F.1). The no-op test (Sec. 4.3, App. K) guards against a trivial "always move" solution, and Default holds still on all 32 contexts. The design isolates what the paper wants to measure.

S3. **The readout is validated against independent references, and its circularity is acknowledged.** The control readout is also the training teacher. The paper says so (Sec. 5) and validates the readout on real footage against telemetry and blinded humans (App. B, Table 5: direction AUCs 0.96-1.00, Fig. 2). It also re-scores generated rollouts with flow and Pi3X (Table 9) and with people (Table 7). Reporting where the readout and people disagree (kappa = 0.00 for Default, all disagreements on diagonals; Table 7) is commendably candid.

S4. **Statistics that suit the design.** The paper uses context-level paired bootstrap intervals for between-model differences (App. L.3), Wilson intervals for human pass rates (Table 7), and Cohen's kappa with an explanation of when it degenerates. It reports a re-judgement reliability check (kappa 0.84, App. B) and annotator calibration clips. It includes a 21-setting threshold-sensitivity analysis and leave-one-instrument-out and leave-self-out analyses (Tables 29, 30). The paper also reports null results ("the test cannot order the three models", Sec. 4.4) instead of claiming wins.

S5. **The quality instruments are validated before deployment.** Several candidate detectors are compared for each failure mode (Tables 21-25), with AUCs reported against human labels. The paper is honest that AUCs are modest and that validation is in-sample (Sec. 4.2). Deployment details are documented in enough depth to reproduce (App. H), and the HF reference values are released.

S6. **Baseline integration is documented in detail.** The paper gives per-model interface mappings, turn matching with released settings retained elsewhere, text-prompt neutralisation for the no-op test, native vs common resolution checks (App. F.2, Tables 11-15), and an accounting of Pi3X failures (Table 10). This is more careful than most cross-model world-model comparisons.

S7. **Significance and originality.** A label-free control space read directly from pixels lets the same measurement condition, supervise and evaluate the model. Combined with an online latent critic that needs no differentiable readout and no decoder gradient, this is a simple, reusable recipe (Sec. 3.3, "What the critic needs"). Getting reverse driving from about 55 minutes of reverse footage (Sec. 4) is a non-trivial demonstration. Relative to ControlNet++ and differentiable-reward fine-tuning (Sec. 2), the online-critic-in-latent design is a sensible and somewhat novel step, though the idea of supervising rendered outputs through a frozen measurement is not new.

### Weaknesses

W1 (major). **The headline control pass rate is a sign-only test, and it overstates compound control.**
- A rollout passes if each commanded axis moves with the right sign and the rollout is not near-static (Sec. 4.1). No magnitude criterion is applied, so a barely perceptible turn passes.
- Under this rule Default passes 98.8%, "diagonals included" (Sec. 1, contribution 3). People pass only 10 of 36 Default diagonals (Table 2), and only 1 of 21 left diagonals.
- Pi3X shows that left diagonals turn 17.7-18.1 degrees against 52.8 degrees for a pure left turn (Table 2).
- The readout passes all 71 human-study rollouts. People pass 63.4%, so the readout is lenient by about 37 points on this sample. It is also lenient on minWM (80% vs 64%, Table 7).
- Contribution 3 says pose "confirm[s] ... every single-axis command" and that the model "passes 97.9% of rollouts, diagonals included". That is true under a sign test but misleading as a description of compound control.

The paper reports all of this (Sec. 4.1, App. B), which I credit. Still, the main-text summary statistics (Table 1 "Tracks/Flow/Pose" columns, Table 3) should either include a magnitude-aware criterion or be explicitly labelled as sign-only. A magnitude-aware criterion could be, for example, a turn of at least some fraction of the pure-turn response under pose, validated against the human labels already collected. As the numbers stand, the human pass rate of 63.4% [51.8, 73.6] is the better estimate of control, and it is not the one in the abstract's first control claim.

W2 (major). **The "similar to released models" claim is an absence of evidence, not demonstrated equivalence.**
- The abstract and Sec. 4.1 say people pass Default "at a similar rate" to minWM and Yume-1.5: 63.4 [51.8, 73.6], 64.0 [50.1, 75.9] and 66.0 [52.2, 77.6] (Table 7).
- The joint pass rate "cannot be separated" from minWM's: -0.8, 95% CI [-15.4, +13.8] (Sec. 4.4).
- With 50-71 rollouts per model, the study can only rule out differences of roughly 15 points or more.

The paper words the joint-pass result carefully ("the test cannot order"), but the abstract's "similar rate" reads as parity. I would like either an equivalence test against a pre-stated margin (e.g., TOST), or rewording that states the interval width. Relatedly, the human study covers only four of the ten models (Table 7), so the comparisons with the other six baselines rest only on automatic instruments.

W3 (major). **The joint pass rate rests on weak detectors, and the key comparison depends on the weakest-validated one.**
- The five quality instruments have AUCs of 0.68-0.78 (Table 18). They were selected on the same annotations they are validated on (Sec. 4.2, "agreements are in-sample").
- Combined, they agree with people's any-error verdict on 74% of 97 rollouts, with kappa = 0.40 (Sec. 4.2). That is moderate agreement for an instrument that defines the main cross-model metric.
- The HF instrument's AUC fell from 0.85 to 0.68 under the deployed family-balanced reference (Table 25). It was validated only on the paper's own ablations (112 rollouts, 13 positives, App. I.5) and then applied to external models, whose failure modes differ.
- The Default-vs-minWM comparison is decided largely by conjuration. Dropping that test moves the difference to -10.4 [-24.6, +4.2] in minWM's favour (Table 30). The conjuration detector was validated on an enriched set of 37 rollouts with 15 positives (Table 24), and it flags 14.2% of minWM rollouts against 0.2% of the paper's own (App. I.4).

I do not think this changes the qualitative conclusion, since the paper already declines to order the top three models. But the joint pass rate should be presented as a coarse screen. A direct human any-failure rate per model would be much more convincing as the primary quality comparison. Even 30 rollouts per model for the top three would help, and the protocol already exists (Sec. 4.2).

W4 (major). **"Stops copying" is verified independently only from rest. Redirection against moving contexts is measured only by the training teacher.**
- The checkpoint benchmark starts from the lowest-egomotion contexts (App. F.1), so it cannot show redirection against ongoing motion.
- Evidence for "forward-moving windows told to reverse" (Sec. 1, Sec. 4.1 "Against the context's motion") comes from Figs. 5-9. Those use held-out windows during the last 1,000 training steps, scored with the CoTracker-PCA readout, which is the training teacher.
- Because this is the paper's central mechanistic claim (Sec. 3.3, "Why the critic removes copying"), a small checkpoint-level counterfactual test on moving contexts is needed. It should be checked with pose and people, the instruments already used in Tables 1/7.

W5 (minor-to-major). **The baseline comparison is structurally asymmetric.**
- Only the proposed model is evaluated in its training domain and readout units (Table 4 caption, Sec. 4 "Comparisons").
- Baselines receive author-written interface extensions, such as backward pose sequences for Astra and eight-direction trajectory generators for WorldCam and LingBot (App. F.2, "Authored interface extensions"). Matrix-Game's backward key "is not exercised in the model's released benchmark protocol" (App. F.2).
- Turn-matching increments were calibrated on contexts 1, 7, 16 and 23, which are also evaluation contexts (App. F.2, Turn matching).

The paper discloses all of this, and its main claims do not rest on beating the baselines. However, Table 3's per-direction failures for baselines (e.g., WorldCam 93% on back, Astra 83%) partly measure the interface mapping, not the model. I suggest moving the asymmetry statement from footnotes into the Table 3 caption and the text near it.

W6 (minor). **Some "independent" checks are not independent.** The abstract says "camera pose and optical flow, which the critic never sees, agree". Farneback flow measures the same image motion as CoTracker (App. B, "Flow, like point tracking, measures image motion"), so its agreement adds little. The paper partly acknowledges this. Pi3X and people are the independent checks and should be emphasised as such. Pi3X also fails selectively on baselines (130/1,920 unreadable, Table 10), which the paper handles reasonably.

W7 (minor). **Replication and uncertainty.**
- Every variant is a single training run (App. L.2), and each context uses one fixed noise sequence (App. F.1). The intervals therefore resample contexts only; they include neither training-seed variance nor sampling stochasticity (App. L.3 says so).
- For Default vs No Critic the effect dwarfs any plausible seed variance.
- The ablation ranking (pca4 vs pca2, Batch16, No Act Tok; Tables 16, 17) and ablation joint pass rates are labelled "indicative", correctly. Claims such as "eight components converge faster" (Fig. 14) should be worded as single-run observations throughout.

W8 (minor). **A small numerical inconsistency needs clarification.** App. B reports "Default minus No Critic is +57.9 points ([+43.0, +71.5]; context bootstrap over 28 contexts)". Table 7 gives 63.4 - 9.4 = 54.0. Presumably this is a per-context paired estimate over the 28 contexts both models share, but the text should say how the point estimate is formed.

W9 (minor). **No distribution-level or perceptual-preference measure.** The paper reasonably argues that paired metrics reward copying under counterfactual commands (Sec. 4.2). Two additions would still help place the model against the video-generation literature without the copying confound:
- a distributional measure such as FVD, computed against held-out real footage rather than the paired continuation;
- a 2AFC human realism comparison between Default and the top baselines.

W10 (minor, presentation). **The main text is very dense.**
- Nearly every sentence carries a number, and many claims point to the appendix.
- Coined shorthand ("people pass", "readout", "joint pass", "No-op") is used before it is fully defined. For example, the pass rule is defined in Sec. 4.1 but used in Sec. 1.
- Table 1 mixes 240-rollout readout rates with human rates on random subsets of different size.
- A short "evaluation protocol at a glance" box would help: population, pass rule, which instrument is independent of training, and n per cell.

## 3. Ratings

- **Soundness: 3 (good).** The central ablation is sound and triangulated with independent instruments. The sign-only control rule (W1), the weak quality detectors (W3) and the teacher-only evidence for redirection (W4) keep it from excellent.
- **Presentation: 3 (good).** The method is clear and the appendix is exhaustive. The main text is overloaded (W10), and some headline phrasing overstates what the sign test shows (W1, W2).
- **Significance: 3 (good).** Label-free control of a real-world video world model, including rare reverse motion, is a useful result, and the critic recipe is reusable. Impact is limited by one dataset, one embodiment, one backbone and planar egomotion only (Sec. 5).
- **Originality: 3 (good).** The online latent critic over a non-differentiable measurement, paired with a pixel-derived PCA action space, is a fresh combination. Its components (point tracking, PCA egomotion subspaces, reward-through-a-frozen-model) are known.

## 4. Key Questions for Authors

1. **Magnitude-aware control.** Can you report control pass rates under a criterion that also requires a minimum response magnitude, calibrated to the human labels you already have, and evaluated with Pi3X rather than the training readout? Report it for Default, No Critic, minWM and Matrix-Game 3.0. If Default stays far above No Critic and comparable to minWM, W1 becomes a wording issue and my soundness assessment rises. If diagonals collapse to the human rate (~28%), the "diagonals included" claim in Sec. 1 and the abstract must be withdrawn. That would not change my view of the central critic-vs-no-critic result.

2. **Checkpoint-level redirection from moving contexts.** Can you run the step-5,000 checkpoints of Default and No Critic on a small set of held-out moving windows, with sign-flipped commands, and score them with Pi3X and/or people? A clear, independently verified separation would close W4 and substantially strengthen the paper's main mechanistic claim. If the effect appears only under the training readout, I would view "stops copying" as only partially demonstrated.

3. **Human quality judgement as the primary cross-model comparison.** Can you report a blinded human any-visible-failure rate (or a 2AFC realism preference) for Default, minWM and Matrix-Game 3.0 on matched contexts and commands? Please also state the equivalence margin you consider meaningful and test against it. Human results consistent with the detector-based joint pass rates would make the "similar to released models" claims credible (W2, W3). A large human-judged gap in either direction would change how I read Table 4.

4. **Alternative remedies at equal compute.** Sec. 3.3 argues that CFG, flip augmentation, context noise and longer training cannot remove copying. Is any of these evaluated on the benchmark? A direct supervision baseline would also help, such as a motion regressor fitted to real latents, or a differentiable-flow reward through the decoder. If CFG at matched sampling cost also fails under action forcing, the necessity of the critic is better established. If it partly works, the contribution narrows to "a convenient training-time alternative".

5. **Conjuration detector on minWM.** Since the Default-vs-minWM joint comparison depends on conjuration (Table 30), how many of the 15 validation positives come from minWM? What is the precision of the detector on minWM's 34 flagged rollouts, as judged by people? Low precision on minWM would shift the comparison in minWM's favour, and the claim of parity with minWM would then need softening.

## 5. Limitations

Mostly yes. Sec. 5 lists the untested settings (other axes, platforms, backbones and datasets, longer horizons, downstream use). It also states that the control readout is the training teacher, that it scores sign only, and that the quality instruments are validated in-sample. The Impact Statement covers faces in public footage and misuse risk. Two constructive suggestions:
- State in the main text that the comparison is asymmetric: baselines are out of domain and use author-written interface extensions (W5).
- Note that the readout passed every human-study rollout while people passed 63.4%. Readers will otherwise take the 98.8% as the control rate.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4**: confident but not absolutely certain. I read the full main text and appendix. My expertise is evaluation methodology rather than world-model training, so I weight the evaluation design more heavily than architectural novelty.

## 8. Ethical Concerns

None warranting an ethics review. The data is CC BY-SA street footage of members of the public. The authors report excluding windows with visible faces by manual review (Impact Statement), which is appropriate.

## 9. Three Main Reasons for the Recommendation

1. **The core claim is convincingly established.** At equal compute, the critic is what turns a context-copying generator into a command-following one. The effect is large (control failure 1.2% vs 85.8%; human pass 63.4% vs 9.4%), triangulated with pose and blinded people, and explained mechanistically by GT-vs-FLIP training probes (Tables 1, 7, 9; Figs. 8-9).
2. **The evaluation is unusually careful and honest for this area.** It uses a counterfactual benchmark designed to expose copying, a no-op control, a human-validated readout, context-bootstrap intervals, sensitivity and leave-one-out analyses, and explicit null results against the strongest baselines (App. B, F, L).
3. **The headline numbers overstate what the instruments show, which limits the accept.** The sign-only control rule passes diagonals that people mostly reject (10/36). Quality rests on detectors with AUC 0.68-0.78 and kappa 0.40 against people. Parity with baselines is an absence of a detectable difference given CIs of about ±15 points. Copying removal on moving contexts is verified only by the training teacher.
