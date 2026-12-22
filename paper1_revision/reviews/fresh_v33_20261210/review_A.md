# Review: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

## 1. Summary

The paper fine-tunes a pretrained video DiT (Wan2.1-T2V-1.3B with LoRA) into an autoregressive, action-conditioned world model for a ground rover. It uses no recorded actions, telemetry, camera calibration or camera trajectories. There are three parts.

- **A label-free action space (Sec. 3.2, App. A, B, D).** CoTracker tracks a fixed 10x10 grid over 12-frame chunks. The stacked mean displacements (200-d) are projected onto the leading PCA directions of the training corpus, then scaled and tanh-squashed. The first two components ("throttle", 58.2% of variance; "yaw", 20.2%) are the 2-d command. The first eight components form a richer code `y` used only by the critic. The coordinates are checked against rover wheel speed and gyro readings on 1,258 rides (Fig. 1c,d; Fig. 2), against human labels (Table 5, AUC 0.96-1.0), and against Farneback flow and Pi3X pose.
- **A latent egomotion critic (Sec. 3.3).** At each training step, a one-step clean estimate `x̂_clean` is decoded, tracked and projected by the frozen readout to give `y^teach`. A 59M-parameter 3D CNN critic `D_φ(x̂_clean, τ, y)` learns online to predict `y^teach` from the latent. The generator is then trained through the frozen critic so that its prediction matches the real chunk's code `y` (Eq. 9, weight 0.3). No gradient passes through the decoder or tracker, and nothing runs at inference.
- **A counterfactual evaluation ("action forcing", Sec. 4).** Thirty-two low-egomotion held-out contexts, 29 of 30 scored ones from cities absent from training, are each continued for 6 s under eight constant compass commands (|a| = 0.5, so backward commands lie beyond the training reverse support of about -0.3) and under a no-op. Control is scored by sign agreement under the training readout, Farneback flow, Pi3X pose and blinded human annotators. Quality is scored by five instruments validated against human labels (style shift, geometric corruption, relocation, conjuration, high-frequency loss), which are combined into a joint pass rate.

**Main findings.**
- At equal training compute, removing the critic's gradient (No Critic) raises control failure from 1.2% to 85.8% (Table 2). Pi3X sign-correct rate falls from 97.9% to 16.2% (Table 3), and blinded people confirm 35/35 single-axis rollouts versus 5/32 (Table 7).
- No Critic mostly copies the context or stays near-static (165 of 240 rollouts, Table 19), and its training-time sign-flipped agreement stays negative (Fig. 9).
- The model holds still under a calibrated null command (Sec. 4.3).
- Against eight released world models run outside their training domain, the joint pass rate (57.5%) cannot be separated from minWM (58.3%) or Matrix-Game 3.0 (54.2%), and is significantly above the other six (Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

- **S1. A clean central ablation with a large effect.** No Critic keeps the teacher and critic running and only sets λ_act = 0, so compute is matched (Table 28: 862 vs 857 GPU-h) and the comparison isolates the critic's gradient. The effect is large and agrees across four independent checks:
  - readout failure 1.2% vs 85.8% (Table 2);
  - flow 98.3 vs 16.7 and Pi3X 97.9 vs 16.2 (Table 9);
  - blinded humans, Default minus No Critic +57.9 points [+43.0, +71.5] (App. B);
  - training-time FLIP curves (Figs. 8, 9).

  For the core claim, the critic turns copying into control in this setting, this is about as convincing as a single-run ablation can be.
- **S2. Correct diagnosis of the evaluation pitfall.** The paper shows that agreement with observed commands rewards context continuation (Figs. 7, 10). The tokens-only variant looks good on observed-motion agreement and fails under FLIP. This is a useful methodological point for the action-conditioned video community. Starting the benchmark from rest so that motion is attributable to the command (p. 6) is a sensible design.
- **S3. The action space is well validated against outside signals.** These include monotonic relations to wheel speed and gyro (Fig. 2), 85.7% sign agreement on sensor-confirmed reversing (Sec. 3.2), and human-label AUCs (Table 5). The paper also reports the limitations of the raw telemetry (lag of 0.4-1.0 s, about 12% missing; App. B). This supports the claim that the components are interpretable, signed egomotion axes rather than arbitrary codes.
- **S4. Generalisation beyond the data support.** Only about 1% of the footage (632 windows, about 55 min) is sustained reverse. Backward commands are issued at -0.5, beyond the training reverse support of -0.3. Even so, the model reverses with 0-7% failure on backward-containing commands (Table 2). Human annotators also confirm backward single-axis rollouts (Table 7).
- **S5. Evaluation that is unusually thorough and candid.**
  - Every quality instrument has a human-validation table (Tables 18, 21-25).
  - Threshold sensitivity is reported (App. L.3, 21 settings), along with leave-one-test-out results (Table 30) and leave-self-out HF references (Table 29).
  - Turn-matched baseline settings are explained (Table 13), and the text-prompt neutrality issue is handled (App. F.2).
  - The paper states plainly that it cannot order itself against minWM and Matrix-Game 3.0 (Sec. 4.4). It also concedes that people pass only 10/36 of its diagonals (Table 7) and that the readout passes all 71 rollouts people judged (κ = 0.00).
- **S6. Reproducibility detail.** Sampler settings, seeds, the context-selection rule, command vectors, baseline interface mappings (Tables 13-15), hardware and cost (Table 28) are all specified.

### Weaknesses

- **W1 (major). The cheap alternative remedies are argued, not tested.** The paper claims the critic is "the difference between control and copying" at equal compute (abstract; p. 2). The only alternative tested experimentally is no auxiliary loss at all. Section 3.3 ("Why the critic removes copying...", p. 5) argues that classifier-free action guidance, flip augmentation, context noise and longer training "all train L_flow alone" and so would not fix copying. This is design reasoning with no experiment behind it.
  - Action CFG is a standard baseline that costs nothing to try at inference on an action-dropout-trained model.
  - Longer training is also a plausible confound: No Critic is evaluated at step 5,000, and its FLIP curves for rarer directions are still moving (Fig. 9).
  - A differentiable-reward baseline (backpropagate through decoder and tracker, as in ControlNet++ or reward fine-tuning, Sec. 2) is acknowledged as "another estimator" (p. 5) but not compared.

  Without these, the claim is "critic vs nothing", not "critic vs the obvious fixes", which limits how far the necessity claim reaches.
- **W2 (major). No same-domain baseline, so the action-space contribution is not isolated.** All eight external models are run outside their training domain through authored interfaces. Examples: backward poses constructed for Astra, eight-direction generators for WorldCam and LingBot v2, Matrix-Game backward keys "not exercised in the model's released benchmark protocol" (App. F.2). The paper acknowledges that "only ours is evaluated in its training domain" (Table 4 caption). Contribution 2 (tracked-pixel PCA as the action space) and the critic's generality would both be tested properly by a same-data, same-backbone baseline whose actions come from another label-free source, such as Pi3X or MegaSaM pose pseudo-labels on FrodoBots (the Yume or GEM recipe), with and without the critic. The paper's own analysis already shows Pi3X fails on some generated video (130 of 1,920 rollouts, p. 3), which motivates why the critic needs a readout that works on every sample. It does not show that the PCA command beats pose pseudo-labels as a conditioning signal. As it stands, the external comparison mostly measures domain shift and interface fit, not method quality.
- **W3 (major). The headline control number comes from the training teacher, and human verification is notably weaker.** The 97.9%/98.8% figures use the readout the generator is trained against (the critic is distilled from it) or closely related image-motion estimators. Blinded humans pass Default at 63.4% [51.8, 73.6] (Table 3). Every disagreement is a diagonal people did not mark (Table 7; Default diagonals 10/36, left diagonals 1/21 per App. B). The paper explains this well (Table 8: real turns during travel are hard to see and rarely labelled). Still, the abstract's "sign-correct control ... 97.9%" and contribution 3's "passes 97.9% of rollouts, diagonals included" rest on readouts that pass everything people reject. The diagonal composition itself is weak and asymmetric: left diagonals turn only 0.34 as far as a pure left turn, versus 0.69 on the right (Table 1, Sec. 4.1). This is reported but not explained. One candidate is data imbalance (forward-right 188 min vs forward-left 109 min, Fig. 8 titles), but this is not investigated.
- **W4 (major). The mechanism is unclear.** During training the critic target is the real chunk's code `y`, and the command `a = y_{1:2}` is the same quantity. So the critic supervises the generator to render exactly the motion that the context and command jointly imply, and no counterfactual command ever enters training (p. 5). The explanation for why this breaks copying is that L_act is near zero for a copier when the chunk matches the context, and the command dominates at high noise (p. 5). This is plausible but untested. A per-noise-level analysis (L_act restricted to low or high τ), or a breakdown of the training chunks where the critic's gradient is non-trivial, would turn the central result from an empirical observation into an understood mechanism. This matters for whether the recipe transfers to other domains.
- **W5 (minor). Narrow scope.**
  - The work covers one dataset, one robot, two planar DoF, 6-s rollouts, one 1.3B backbone and one run per variant (App. L.2).
  - Benchmark contexts are deliberately the lowest-egomotion quarter (App. F.1). The "against the context's motion" evidence comes from training-time probes on held-out windows (Figs. 5, 8) rather than the full benchmark with pose and human verification.
  - The paper lists these limitations (Sec. 5). They still bound the significance of a method whose pitch is turning abundant unlabelled video into world models.
- **W6 (minor). The quality instruments are modest.** Human-agreement AUCs are 0.68-0.78 and were validated in-sample on annotations that also informed instrument choice (Sec. 4.2, Table 18). The overall flag matches people's any-visible-error verdict at κ = 0.40. The 30-context bootstrap intervals are about ±15 points (Sec. 4.4), so the benchmark cannot resolve differences of that size. The paper is honest about this. Even so, Default fails at least one quality test on a large fraction of rollouts (geometry 15.8%, relocation 20.0%, HF 16.2%; Table 4).
- **W7 (minor). Presentation is dense.**
  - The abstract and introduction pack many numbers and coined terms ("action forcing", "conjuration", "copycat", "family-balanced reference") into long sentences. The abstract is hard to parse on first read.
  - Several key facts needed to interpret the main results sit in the appendix: the noise level at which L_act is applied (App. E), the critic-input shuffling test, the reason for κ = 0.00, and the context-selection rule.
  - The equal-compute framing should state the cost relative to plain LoRA fine-tuning without the teacher. Table 28 compares only against No Critic, which already pays for the teacher.
  - Eq. 8 weights the throttle and yaw errors by 2 through `W_c`, while Eq. 9 weights the secondary dimensions by 0.3333. Brief justification would help.

### Assessment by axis

- **Soundness: good.** The central ablation is well controlled and checked four ways. The gaps are the untested alternatives (W1), the lack of a same-domain baseline (W2) and the unexplained mechanism (W4).
- **Presentation: fair.** Thorough but hard to read; see W7.
- **Significance: fair to good.** Label-free planar control of a video DiT from real street footage is useful, and the copying diagnosis is valuable. Impact is limited by the single domain and two DoF, and by the lack of evidence that the PCA action space beats alternative label-free signals.
- **Originality: good.** The pieces (PCA of flow for egomotion, Roberts et al. 2009; consistency or reward feedback, ControlNet++ and others) are known. Combining them into an online latent critic that removes the need for a differentiable readout, and applying it to unlabelled real-world world-model training, is new.

## 3. Scores

- Soundness: 3 (good)
- Presentation: 2 (fair)
- Significance: 3 (good)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **Alternative remedies (W1).** At matched compute, how does No Critic perform with (a) action dropout plus action CFG at inference (w in {2, 4}), and (b) training continued to about 2x the steps? Separately, how does a gradient-through-decoder-and-tracker baseline perform? If any of these reaches comparable sign-flipped control, the "critic is the difference" claim would shrink to "one of several fixes, cheaper or more stable", and my significance rating would drop. If all fail clearly, my soundness and significance ratings would rise and I would consider a higher score.
2. **Same-domain alternative action space (W2).** Can you train the same backbone on FrodoBots with pose pseudo-labels (e.g. MegaSaM or Pi3X yaw and forward translation), with and without the critic? Can you also condition on the recorded telemetry as an upper reference, even though it is outside your setting? If PCA plus critic matches or beats pose plus critic, contribution 2 is supported. If pose plus critic does as well, the action space is interchangeable and the contribution is the critic alone. Either answer clarifies the paper. Without one, contribution 2 remains asserted rather than shown.
3. **Mechanism (W4).** Where in the noise schedule and on which training chunks does the critic's gradient act? Does L_act applied only at high τ (or only to chunks whose motion departs from the context) reproduce Default? A clear answer would make the method more transferable and raise my significance rating. If no restriction reproduces the effect, a concise explanation of why supervising toward the chunk's own code breaks copying is still needed.
4. **Diagonals (W3).** What explains the left/right asymmetry in diagonal turning (Table 1) and the 1/21 human pass on left diagonals? Does rebalancing or reweighting forward-left training windows fix it? If it is a data-imbalance artefact that is easily corrected, I would discount W3. If it is structural, contribution 3's composition claim ("diagonals included") should be narrowed.
5. **Moving contexts at benchmark scale (W5).** Can the sign-flipped test on moving held-out contexts (currently training-time curves, Figs. 5, 8) be reported as a benchmark with Pi3X and human verification? Strong results there would directly support "against the context's own motion" (p. 2) and would raise my soundness rating.

## 5. Limitations

Mostly yes. Section 5 explicitly lists the scope:
- egomotion axes present in the data only;
- untested lateral motion and pitch;
- one rover dataset and one backbone;
- readout as training teacher and sign-only scoring;
- weak human pass rate on diagonals;
- in-sample instrument validation;
- out-of-domain baselines;
- single runs.

The impact statement covers face exclusion and misuse for misleading footage.

Suggestions:
- Move the gap between the readout and human verdicts (97.9% vs 63.4%) into the abstract or contributions, so the headline number is not read as human-verified.
- State that the alternative remedies in Sec. 3.3 were not run.
- Note that the benchmark covers only low-egomotion starts.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4: Confident but not absolutely certain.**

## 8. Ethical concerns

None requiring flagging. The training data is public street-level video under CC BY-SA 4.0 and contains members of the public. The authors state that windows with visible faces were excluded from figures and examples by manual review (Impact Statement), which is appropriate.

## 9. Three main reasons for the recommendation

1. **For acceptance: the central claim is shown convincingly.** At matched compute, the latent critic turns a context-copying model (85.8% control failure, 5/32 human single-axis passes) into one that follows commands (1.2%, 35/35), including reversing beyond the training support. Readout, flow, camera pose and blinded humans all agree (Tables 2, 3, 7, 9).
2. **For acceptance: a label-free, validated action space and an evaluation protocol that exposes copying.** Both are useful contributions to action-conditioned video modelling, and the reporting is careful and honest (Figs. 2, 7-10; App. B, L.3).
3. **Against: the evidence that the critic is necessary is missing a key comparison, and the significance is narrow.** The critic is compared only with no auxiliary loss, not with CFG, longer training or a differentiable reward. No same-domain label-free baseline (e.g. pose pseudo-labels) is trained. Human verification falls well below the headline (63.4% vs 97.9%) because of weak diagonals, and quality is statistically tied with the out-of-domain minWM and Matrix-Game 3.0. The work also covers a single domain with two DoF and single runs.
