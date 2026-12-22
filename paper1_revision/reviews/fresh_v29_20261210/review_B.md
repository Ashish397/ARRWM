# Review: "Action Forcing: Training Controllable World Models on Unlabelled Video by Recovering Planar Egomotion Bases"

## 1. Summary

The paper asks whether an action-conditioned video world model of a real mobile robot can be trained from video alone, with no recorded actions, telemetry, calibration or estimated camera trajectories. The authors build a fixed, training-free action extractor. CoTracker follows a 10x10 grid over each 12-frame chunk, the 200-D displacement vector is projected onto the 8 leading PCA directions of the corpus, and each score is tanh-squashed (Sec. 3.2, Eqs. 3-5). On 88 h of FrodoBots rover footage the first two components look like throttle (58.2% of variance) and yaw (20.2%) (Fig. 1a,b). Their two coordinates are the generator's control input, and a calibrated "null" point serves as the stop command (Eq. 5).

A Wan2.1-1.3B DiT with LoRA is trained by flow matching, conditioned on these two coordinates through AdaLN and action tokens (Sec. 3.1). The second ingredient is an online latent critic (Sec. 3.3). A frozen "teacher" (decode, then track, then PCA) reads the one-step clean estimate of the generator's sample. A 59M-parameter 3D CNN critic learns to predict that 8-D readout from the latent. The frozen critic then supervises the generator towards the real chunk's code (Eqs. 6-10), so the generator never backpropagates through the decoder or tracker.

Evaluation is by "action forcing" (Sec. 4). 32 low-motion contexts from held-out rides, mostly in unseen cities, are each continued under 8 constant compass commands that ignore the context's own motion. Scoring uses a sign-only control test with the same CoTracker-PCA readout plus a near-stasis filter. This is cross-checked with Farneback flow, Pi3X pose and a blinded human study (Table 6, Table 8), and complemented by five quality instruments, each validated against human labels (Table 16).

Main findings:
- Default fails control on 1.2% of 240 rollouts.
- With the critic's gradient switched off at equal compute, failure rises to 85.8%, mostly near-static rollouts (Table 1, Table 17). Human pass rates are 63.4% vs 9.4%.
- Backward control is learned from about 1% reverse footage.
- The stop command holds (Sec. 4.3).
- Eight released world models are reported as reference points. Default's joint pass rate (57.5%) cannot be distinguished from minWM (58.3%) or Matrix-Game 3.0 (54.2%), and the other six are significantly lower (Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

**S1. Simple, well-motivated action space with a measurable origin.** As a reviewer from the latent-action-model (LAM) community, I find the argument in Sec. 2 and App. A precise. Discrete or learned latent codes (Genie, LAPA, AdaWorld and similar) have no intrinsic sign, order, magnitude or no-op origin, and must be grounded post hoc. The PCA-of-tracks coordinates have all four properties by construction (Eq. 5, App. A, Eqs. 11-13). Above all, the same function can be applied to *generated* video. That is what makes the critic possible, and it is the paper's key conceptual move.

**S2. Careful validation of the recovered actions on real footage.**
- Table 4 compares PCA, flow, Pi3X pose and telemetry against 7,567 blinded human window labels on 56 one-minute clips. Direction AUCs are 0.996 (throttle) and 0.980 (yaw), versus 0.996 and 0.901 for telemetry.
- Fig. 1c,d and Fig. 3 show monotone relations with wheel speed and gyro yaw over 1,258 rides.
- 85.7% of sensor-confirmed reversing windows are read as reverse (App. B).
- The observation that recorded commands lag realised motion by 0.4-1.0 s and are missing for about 12% of driving time (Sec. 1, App. B) is a useful, concrete argument that pixel-derived actions can be *better* training targets than logged commands for this kind of data.

**S3. A clean, equal-compute causal ablation of the critic.** No Critic runs the same teacher and trains the same critic, and only λ_act is set to 0 (Eq. 10, Table 26: 862 vs 857 GPU-h). The effect is very large and shows up under every readout:
- CoTracker-PCA: 98.8% vs 14.2% pass.
- Flow: 98.3% vs 16.7%.
- Pi3X: 97.9% vs 16.2% (Table 8).
- Humans: 63.4% vs 9.4%, difference +57.9 [+43.0, +71.5] (Table 6).

Conditioned on moving at all, No Critic passes only 45.3% (Sec. 4.1). So the critic supplies direction, not just "more motion". This is the most convincing result in the paper.

**S4. Counterfactual evaluation that exposes context continuation.** The GT vs FLIP training-time probe (Sec. 4.1, App. G.1, Figs. 7-12) shows that agreement with observed commands is high even for models that ignore the command. The tokens-only and No Critic variants make this concrete (Figs. 9-10). This is a valuable methodological point for the world-model and LAM community, where action-conditioned models are often evaluated by reconstructing the held-out continuation under its own inferred action.

**S5. Unusually thorough and self-critical evaluation.**
- Held-out rides, with 29 of 30 scored contexts from unseen cities (Sec. 4, App. F.1).
- Fixed noise across commands (Sec. 4).
- Three independent readouts and a blinded human study with qualification checks and re-annotation agreement (κ = 0.84; App. B).
- Context-level paired bootstrap (App. L.3).
- 21-setting threshold sensitivity, including the honest finding that the minWM comparison depends on the near-stasis threshold (App. L.3).
- Leave-self-out HF references and drop-one-test analyses (Tables 27-28).
- Explicit acknowledgement that the instrument AUCs are in-sample (Sec. 4.2).
- Clearly stated scope: no claim that unlabelled video beats labels, and no claim that this representation beats pose or latent actions (Sec. 1 "Scope", Sec. 5).

**S6. Learning backward control from rare data.** About 1% sustained reverse footage (5.9% after oversampling) gives reliable reversal: at most 7% failure on any backward command (Table 1), and reverse motion is detected by flow and Pi3X in 98.3% and 95.0% of backward-turn rollouts (Sec. 4.1, App. B). Several released baselines fail exactly here (Table 1, Table 11). The No AdaLN result (7.8% backward pass under identical oversampling) shows that exposure alone is not sufficient.

### Weaknesses

**W1 (major). The strongest independent check puts control quality well below the headline, and compound control is weakly supported.**
- The headline 98.8% comes from a readout the model was trained against. The control criterion is sign-only, with no magnitude floor and no bound on uncommanded axes (Sec. 4.1, lines 315-317).
- Flow and Pi3X confirm it (Table 8). But flow and point tracking both measure image-plane motion, so their agreement is partly correlated rather than independent.
- The human study is the one readout that imposes a visibility floor. There, Default passes 63.4% [51.8, 73.6], statistically identical to minWM (64.0%) and Yume-1.5 (66.0%) (Table 6).
- Default's human-judged diagonals pass 10 of 36, including 0 of 12 backward-left (App. B).
- The paper argues that the diagonal turn is "gentle, not missing" (Sec. 4.1; Table 7; Pi3X passes all 71 study rollouts). That is plausible, but it amounts to saying the turn component of a compound command is often below human visibility. The readout's median diagonal turn (0.310-0.523 for a commanded 0.354) also varies widely across diagonals.
- The contributions list (Sec. 1, item 3) and the conclusion (Sec. 5) describe "simultaneous throttle-yaw control". Readers should take this, as the paper sometimes but not always says, as holding "in readout units" only.

The abstract leads with "people confirm all 35 single-axis rollouts" (correct, but the Wilson interval on 35/35 is roughly [90%, 100%]). It would be more balanced to also state the overall human pass rate and the diagonal result in the abstract.

**W2 (major). No same-data comparison against the obvious alternative action sources, so contribution 1 is not isolated.** The paper explicitly scopes out pose-conditioned or latent-action variants trained on the same data (Sec. 1 "Scope"; Sec. 5). I accept that the claim is "suffices", not "preferable". However:

- **Pose is not ruled out by the paper's own evidence.** Pi3X pose agrees with human labels on real footage as well as PCA does (Table 4: AUC 0.997 and 0.989 vs 0.996 and 0.980). The design argument against pose concerns pose failures on *released baselines'* rollouts (130 of 1,920; Sec. 2, App. B). Yet Pi3X "returned valid poses for all rollouts of our eight variants" (App. B). So the evidence that a Pi3X-based teacher would break on the model's own early samples is indirect.
- **The paper itself says the critic is representation-agnostic.** It notes that "the same critic could supervise a pose-conditioned generator" (Sec. 2). Then the critic, which is the paper's main lever (S3), does not depend on PCA.
- **LAMs are dismissed rather than tested.** Methods like Genie/LAPA/AdaWorld are set aside because they need grounding (Sec. 2). But grounding a 2-D signed axis by inspection, or with a handful of labelled clips, is a well-trodden step. A LAM with a small grounding step would let the community see whether PCA buys anything beyond convenience.

Without one such baseline, the significance of the PCA representation as such is hard to judge. The novelty of using low-dimensional flow subspaces for egomotion is also limited (Roberts et al., 2009, cited in Sec. 2).

**W3 (major). Narrow domain: the recipe hinges on egomotion dominating tracked-motion variance.** Everything is shown on one dataset with one platform and 2 planar DoF (Sec. 5). The approach recovers only camera egomotion axes (App. A, Eq. 14). From the perspective of learning control from unlabelled video, the hard and most valuable cases are actions that are *not* camera motion: manipulation, agent-object interaction, and multi-DoF embodiments. PCA-of-tracks cannot reach them, and even lateral motion and pitch are untested (Sec. 5). The paper is candid about this, but the main title ("Training Controllable World Models on Unlabelled Video") promises more generality than the subtitle and the evidence deliver.

The paper also gives no quantitative guidance on when the method breaks: what share of variance egomotion must have, and what happens in crowded scenes. That limits its usefulness to practitioners deciding whether it applies to their data.

**W4 (major). Whether the critic is necessary, or only an efficiency gain, is left open.** The paper itself says that "if longer training or action guidance closed the gap, the critic would be an efficiency gain rather than a necessity" (Sec. 4.1, lines 354-356), but tests neither. Sampling uses guidance scale 0, i.e. no classifier-free guidance (App. F.1, "Sampling and reproducibility"). Action-CFG is the standard, cheap remedy for weak conditioning in diffusion world models, and it can be run at inference on the existing No Critic checkpoint. Its absence leaves the "critic is the switch" framing (abstract) less settled than it could be.

**W5 (minor). Single training run per configuration.** App. L.2 states one seed per variant, and Table 3 correctly calls ablation differences "indicative". The No Critic effect is large enough to survive this. The finer orderings are not reliable without replication: pca2 vs pca4 vs pca8, Batch16/32/64, No Act Tok (Table 3, Table 15). The paper should avoid design conclusions from them, for example "richer supervision improves convergence" (Fig. 14 caption).

**W6 (minor). Cross-model comparison favours the authors' domain, and the quality instruments are modest.**
- Only Default is evaluated in its training domain (Sec. 4, "Comparisons").
- Turn-matching increments were selected on four evaluation contexts (App. F.2).
- The five instruments reach AUC 0.68-0.78, chosen in-sample (Sec. 4.2, Table 16), and HF's AUC dropped from 0.85 to 0.68 under the deployed reference (Table 23).
- Only Default receives a calibrated stop command (a_null), while baselines receive untuned zero inputs (App. F.2).

The paper frames all of these as reference points, not a ranking (Table 2 caption), which is appropriate, and the joint-pass analysis is carefully hedged. Given that hedging, however, the eight-baseline study contributes relatively little to the core claim. Its main page budget might be better spent on W1, W2 or W4.

**W7 (minor). Generation quality is not compared against real continuations, and Default has notable geometry failures.** No paired fidelity metric is reported under observed commands (Sec. 5). Default's geometric-corruption rate is 15.8% versus 1.2% for minWM (Table 2). Ablation quality rates are confounded with how much each model moves (Sec. 4.2, lines 427-431). Generation runs at 1.11 FPS on a GH200 (App. E), and horizons are 6 s. No downstream use is shown (planning, policy evaluation). This is acknowledged in Sec. 5, but it limits the "world model" claim.

**W8 (minor). The critic sees the conditioning code.** The critic receives y (Eq. 7), and its output is regressed onto y in the generator loss (Eq. 9). In principle, the generator gradient could exploit the critic's dependence on y rather than on rendered motion. The shuffling analysis puts the code's share at 2-6% for throttle and about 10% across all 8 components (Sec. 3.3, App. E), which is reassuring. A critic without the y input would remove the question entirely.

**W9 (minor, presentation).**
- The abstract (about 330 words) is overloaded with numbers and parenthetical caveats.
- The main text relies on many forward references to a 40-page appendix.
- Several claims are restated three or four times: 35/35, 0 of 321, 98.8 to 14.2.
- Key definitions, such as the near-stasis rule and the sign test, sit inside dense paragraphs.

A shorter abstract, a compact figure of the pipeline (teacher, critic, generator), and one consolidated "control evidence" table would make the paper much easier to read. Small issues: the variable symbol "s" means both the PCA scale vector (Sec. 3.2) and the command norm (App. F.1), and "τ" means both flow time (Eq. 7) and a selection threshold (App. F.1).

### Ratings justification

- **Soundness 3 (good).** The method is simple and correct. The key ablation is clean and equal-compute, and the evaluation goes far beyond the norm. It is held back by the self-referential primary readout, the sign-only criterion (W1), the single seeds (W5) and the untested guidance alternative (W4).
- **Presentation 2 (fair).** The content is all there, but the density and repetition (W9) make the main claims harder to extract than necessary.
- **Significance 2 (fair).** The critic idea and the action-forcing protocol are broadly useful. The demonstrated scope, however, is planar egomotion on one rover dataset (W3), and the representation's value over pose or LAM actions is not shown (W2).
- **Originality 3 (good).** PCA of flow for egomotion and perception-based conditioning losses (ControlNet++) both exist. Combining a measurable, data-derived action space with an online latent critic distilled from a non-differentiable readout is new in this setting.

## 3. Scores

- Soundness: 3 (good)
- Presentation: 2 (fair)
- Significance: 2 (fair)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **Action guidance on No Critic (W4).** What happens if you apply classifier-free guidance on the action input, or a modest guidance sweep, to the existing No Critic checkpoint (and to Default)? If guided No Critic recovers most of Default's control, both under the readout and in a small human check, then the critic is an efficiency gain. In that case I would lower my significance assessment of contribution 2. If it stays far behind, the "critic is the switch" claim is substantially strengthened, and I would raise significance.

2. **Same-data baseline for the action source (W2).** Can you report even one same-data variant: a Pi3X-pose-conditioned generator with the same critic, or a LAM (e.g. Genie-style VQ or continuous inverse dynamics) whose two axes are grounded with a minimal procedure? Parity would confirm that the contribution lies in the critic and the evaluation, not the representation. A clear PCA advantage, especially on backward control or teacher robustness early in training, would raise my originality and significance scores.

3. **Magnitude-aware control (W1).** How does Default's pass rate change under a minimum-magnitude criterion on each commanded axis, calibrated, for example, to the human "marked as turning" rates of Table 7? The same question applies to the diagonal turn component. If diagonals still pass at a high rate, the compound-control claim is solid. If they drop towards the human 10/36, the paper should restate compound control as a readout-level property only.

4. **When does PCA recover the right axes? (W3)** Do you have any evidence on another egocentric corpus? Possible sources: walking or driving footage, or a FrodoBots subset filtered for crowded scenes, analysed by how much variance the two leading components explain and whether they still align with telemetry. A stated failure condition, e.g. "egomotion share below X%", would make the method actionable and raise significance. If no such evidence exists, I would ask that the title be narrowed.

5. **Critic without y (W8).** Did you try a critic that does not receive the conditioning code? If control is unchanged, the concern disappears. If control degrades, part of the critic's benefit may come through its use of y, and that would need discussion.

## 5. Limitations

Mostly adequately discussed. Sec. 5 lists the untested axes, platforms, backbones and datasets, the single run per configuration, the sign-only scoring, the missing fidelity evaluation and the missing reverse-oversampling ablation. The impact statement covers dataset licensing, face exclusion and misuse. Constructive suggestions:

- State the human pass rate (63.4%, on par with minWM) and the diagonal result alongside the readout numbers in the abstract and conclusion.
- Add an explicit failure condition for the PCA recovery.
- Note that the evaluation contexts are biased towards low-egomotion starts (App. F.1). This is necessary for action forcing, but it leaves performance from moving contexts untested.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4.** Confident but not absolutely certain. I read the main text and the full appendix carefully, but could not inspect the rollout videos.

## 8. Ethical concerns

None beyond what the paper addresses. The data is public CC BY-SA street footage with bystanders, and the authors state that windows with visible faces were excluded from figures by manual review (Impact Statement).

## 9. Three main reasons for the recommendation

1. **For acceptance:** a clean, equal-compute ablation shows that an online latent critic, distilled from a non-differentiable decoder-tracker-PCA readout, is what turns label-free conditioning into directional control. Failure drops from 85.8% to 1.2%, confirmed by flow, pose and blinded humans (63.4% vs 9.4%). It includes backward control learned from about 1% reverse data (Tables 1, 6, 8).
2. **For acceptance:** the evaluation is exceptionally careful and honest. It uses counterfactual action forcing that exposes context continuation, held-out cities, multiple independent readouts, validated quality instruments, paired bootstrap intervals and sensitivity analyses, with claims scoped to what is shown.
3. **Against (limiting impact):** the scope is planar egomotion on a single rover dataset, and there is no same-data pose or latent-action baseline. The most independent check (people) finds control at parity with released pose-conditioned models, with compound turns mostly invisible. The representation's added value and the method's generality therefore remain unproven.
