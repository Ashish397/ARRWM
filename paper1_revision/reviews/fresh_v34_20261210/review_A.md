# Review: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

## 1. Summary

The paper turns a pretrained video DiT (Wan2.1-T2V-1.3B with LoRA) into an action-conditioned world model for ground-rover egomotion, using only unlabelled FrodoBots video (about 88 h, 11 cities). It has two parts.

- **Action space without labels (Sec. 3.2, App. A, B, D).** CoTracker tracks a 10x10 grid over each 0.6 s chunk. PCA of the stacked displacements gives eight components. The first two (58.2% and 20.2% of variance) are tanh-squashed into signed "throttle" and "yaw" coordinates. These coordinates rise monotonically with held-out wheel speed and gyro readings (Fig. 1c,d; Fig. 2), and they agree with blinded human labels (Table 5).
- **Latent egomotion critic (Sec. 3.3, Alg. 1, Eqs. 6–10).** At each step, a frozen teacher (decode, CoTracker, PCA) reads the motion of the one-step clean estimate x̂_clean. A 3D-CNN critic is trained online to predict that readout from the latent, conditioned on τ and the chunk's code y. The generator is then trained through the frozen critic toward the commanded code (λ_act = 0.3). No gradient passes through the decoder or tracker, and nothing runs at inference.

The central claim is that under teacher forcing, an action-conditioned generator learns to continue the motion of its context ("copying", a form of causal confusion), and that the critic removes this. The authors test the claim with an "action forcing" benchmark: 32 held-out low-egomotion contexts × 8 compass commands, plus a stop command.

- **Copying vs. control.** With critic and teacher still running but the critic's gradient into the generator switched off (No Critic, 857 vs. 862 GPU-h), control failure rises from 1.2% to 85.8% (Table 3). Optical flow, Pi3X camera pose and blinded annotators confirm the drop (Table 1). Training-time FLIP probes show the No Critic model following the context rather than the flipped command (Fig. 9).
- **Comparison with released world models.** Eight released world models are evaluated through hand-built interface mappings (App. F.2). Default's joint control-plus-quality pass rate (57.5%) cannot be statistically separated from minWM (58.3%) or turn-matched Matrix-Game 3.0 (54.2%). It is significantly above the other six (Table 4, App. L.3).
- **Supporting evaluation.** Five quality detectors are validated against human labels (App. H, I). The appendix adds threshold-sensitivity and leave-one-test-out robustness checks (Tables 29, 30).

## 2. Strengths and Weaknesses

### Strengths

- **S1. A clear, isolated causal result (soundness, significance).** The Default vs. No Critic comparison is well controlled. Data, action coordinates, teacher and critic are shared, compute is matched (Table 28), and only λ_act differs (Sec. 4.1, Alg. 1 step 5). The effect is very large: 1.2% vs. 85.8% failure (Table 3). It holds under four readouts, three of which the critic never trains against: flow 98.3 vs. 16.7, Pi3X 97.9 vs. 16.2, and people 63.4 vs. 9.4, with a 95% CI of [+43.0, +71.5] on the human difference (Table 1; Table 7; App. B, p. 16). The training-time GT-vs-FLIP curves (Figs. 7–9) give a mechanistic account. In No Critic, agreement with the observed command stays positive while agreement with the sign-flipped command stays negative on common motions. That is copying, not simply weak control.
- **S2. A well-designed benchmark (soundness).** Using the lowest-egomotion held-out contexts (App. F.1) makes copying fail visibly as "standing still", so motion can be attributed to the command. One fixed noise sequence per context is reused across commands (p. 6; App. F.1, p. 20), so the command is the only input that varies. 29 of the 30 scored contexts come from five cities absent from training.
- **S3. Label-free, interpretable action axes, checked externally (originality, soundness).** The PCA axes are signed, have a defined origin (Eq. 5, with the null-command calibration discussed in App. F.2), and can be read back from generated video by the same pipeline. That readback is what makes the critic possible. The telemetry, human and pose agreement in Table 5 and Figs. 1–2 is convincing for throttle and adequate for yaw. Backward driving generalises beyond the training support, from −0.3 to about −0.5 (Fig. 5), even though only about 1% of the footage is sustained reverse (Sec. 4, Setup).
- **S4. Candid reporting of weaknesses.** The paper shows where its own readout disagrees with people. On diagonals, people pass 10 of 36 while the readout passes all of them (κ = 0.00, Table 7). It shows the left/right asymmetry of diagonal turns under pose (Table 2). It states that the joint pass rate does not separate Default from minWM or Matrix-Game 3.0 (Sec. 4.4). The limitations section (Sec. 5) is specific.
- **S5. Unusually thorough instrument validation and robustness analysis.** Each quality detector is chosen against human labels from several alternatives (Tables 21–25). The joint pass rate is re-computed under pose (Table 10), under 21 threshold settings (App. L.3), with leave-own-entry-out HF references (Table 29), and with each test dropped (Table 30). Text-prompt neutrality for the baselines is also handled (App. F.2).

### Weaknesses

- **W1 (major). No comparison with alternative remedies for copying or alternative label-free action sources trained in-domain.** The paper's main claim is that the critic is what turns copying into control. The only in-domain alternative evaluated is No Critic.
  - The paper argues in prose that action-CFG, flip augmentation, context noise and longer training do not fix copying, because they "all train L_flow alone" (Sec. 3.3, "Why the critic removes copying"). None of these is run.
  - The FLIP curves (Fig. 9) show that No Critic's action dependence has the wrong sign on common motions. That makes CFG plausibly ineffective, but it is an inference, not a measurement.
  - Equally, the PCA action space is not compared with two other label-free sources trained on the same FrodoBots data and backbone:
    1. a latent-action model (Genie/LAPO-style);
    2. egomotion pseudo-labels from a pose estimator (as in GEM and Yume, Sec. 2), with and without the critic.

  The released baselines are all out of domain, by the paper's own admission (Sec. 4, Comparisons; Table 4 caption). So "people pass our rollouts at a similar rate to two released world models" mixes the effect of the method with the effect of in-domain training. As it stands, the evidence supports "critic ≫ no critic within this recipe". It does not show that the recipe beats the obvious in-domain label-free alternatives.
- **W2 (major). Headline control numbers depend on a sign-only readout that overstates compound control.** The 98.8% / 1.2% figures (Tables 1, 3) use the training teacher and score sign only (Sec. 4.1, Pass rule).
  - People pass only 63.4% of Default rollouts overall, and 10 of 36 diagonals (Table 7).
  - Under pose, left diagonals turn only about 18° against 52.8° for a pure left turn. People pass 1 of 21 left diagonals (Table 2; App. B, pp. 16–17).
  - The abstract and contribution 3 (p. 2) state the 97.9% pose figure "diagonals included". But a diagonal that turns a third as far, and that people mostly do not see as turning, is weak evidence that translation and steering compose.
  - The explanation via real-footage statistics (Table 8) is reasonable for why people miss small turns during travel. It does not explain the left/right asymmetry.

  Magnitude fidelity (the gain in Fig. 17 and Figs. 5–6) is shown descriptively but never turned into a quantitative claim.
- **W3 (minor–moderate). Single training run per variant; uncertainty covers contexts only.** Every model, including the 862 GPU-h Default and No Critic, is one seed (App. L.2). The bootstrap intervals resample contexts, not training runs (App. L.3, last paragraph).
  - For Default vs. No Critic the gap is so large that this hardly matters.
  - It does matter for the ablation ranking: Batch16, pca2 and No Act Tok differ from Default by 5–7 points of control failure and by 25–40 joint points (Tables 16–17), and the paper itself calls these differences "indicative".
  - It also matters for the claim that Default is "indistinguishable" from minWM and Matrix-Game 3.0 (Sec. 4.4).
- **W4 (minor–moderate). Scope and scale of the evidence.**
  - One dataset (FrodoBots), one robot embodiment and planar egomotion only.
  - Six-second rollouts at 832×480.
  - 5,000 LoRA steps on a frozen 1.3B backbone.
  - 30 scored contexts, all chosen to be low-egomotion starts.

  The held-out moving-window results (Figs. 5–6, 8) partly address the last point, but they are training-time evaluations on held-out windows, not a benchmark with quality checks. The authors list these limits (Sec. 5). They do restrict significance for the "world model" framing: there is no long-horizon consistency, no downstream planning or policy use, and no evidence on other platforms where egomotion is less dominant in tracked-motion variance.
- **W5 (minor). Quality instruments are moderate and in-sample.**
  - AUCs against people are 0.68–0.78 (Table 18), and thresholds were selected on the same annotations (Sec. 4.2, p. 7).
  - The HF detector's family-balanced reference makes scores depend on which models are in the panel (App. H, Table 29).
  - Robustness checks (Tables 29–30) show that conclusions against six baselines are stable. But the joint pass rate, the paper's combined metric, inherits these instruments' noise, which is presumably part of why the three top models cannot be separated.
- **W6 (minor). Presentation is dense and the main text leans heavily on the appendix.**
  - Sec. 4.1–4.4 pack many numbers, readouts and rules into short paragraphs.
  - Key definitions (near-static rule, joint pass, family-balanced reference, turn matching) must be pieced together from App. B, F, H and L.
  - Phrases such as "Pixel-measured action labels on every training chunk do not prevent this" (p. 1) and "the command is defined as the measurement; that is the instance we evaluate" (p. 2) are compressed to the point of opacity on a first read.
  - The method's novelty relative to ControlNet++-style consistency rewards and reward-gradient fine-tuning is explained (Sec. 2). Still, a short explicit statement of what is new would help: the critic is learned, online and latent, and the readout needs no gradient.
- **W7 (minor). Critic design choices are not isolated.** The critic is conditioned on y (Eq. 7), uses τ, is trained online on the generator's own one-step estimates, and supervises six extra components. Only critic dimensionality is ablated (pca2/pca4, Table 16; Fig. 14).
  - The input-shuffle test (App. E) is reassuring: the latent accounts for 91–96% of throttle prediction variance.
  - But no ablation compares an online critic with an offline motion regressor trained on real latents. The paper argues that online fitting matters (Sec. 3.3, end), but the claim is untested.

### Ratings justification

- **Soundness (3).** The core causal claim is very well supported. The comparative and compositional claims are weaker (W1, W2, W3).
- **Presentation (2).** The content is all there, but the main text is hard to follow without the appendix, and some phrasing is cryptic (W6).
- **Significance (3).** A simple, inference-free training add-on that fixes copying in action-conditioned DiTs is useful. The evidence is limited to one domain (W4).
- **Originality (3).** Combining a measurable, signed, label-free action space with an online latent critic is a sensible new combination. The individual pieces (PCA egomotion subspaces, consistency or reward feedback, latent reward models) have precedents.

## 3. Scores

- Soundness: 3 (good)
- Presentation: 2 (fair)
- Significance: 3 (good)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **In-domain label-free alternatives (W1).** Can you report, on the same backbone, data and compute, a model conditioned on Pi3X/MegaSaM-estimated egomotion and/or a latent-action-model code, each with and without your critic? If the PCA+critic model clearly beats pose-pseudo-label conditioning without a critic, and the critic also helps the pose-conditioned model, that would make the critic a general contribution and raise my score. If pose-conditioning alone matches Default, the contribution narrows to "a cheaper action space".
2. **Standard remedies for copying (W1).** Did you train even one model with action dropout and CFG, or with flip augmentation, and no critic? If these give materially worse control than the critic at equal compute, the "why the critic removes copying" argument becomes empirical and I would raise soundness. If CFG closes most of the gap, the novelty claim weakens considerably.
3. **Compound commands (W2).** What explains the left/right diagonal asymmetry under pose (17–18° vs. 28–48°, Table 2), given a near-symmetric null offset? Does a magnitude-aware pass rule (for example, a turn of at least X% of the pure-turn angle) change Default's ranking against minWM or Yume-1.5? If compound control largely fails under such a rule, I would ask that the "diagonals included" wording in the abstract and contribution 3 be removed.
4. **Seed variability (W3).** For Default and at least one ablation (e.g., Batch16 or pca2), what is the spread across two or three training seeds in control failure and joint pass rate? Small spread would let the ablation conclusions (Tables 16–17) be stated more firmly. Large spread would make me discount them.
5. **Online vs. offline critic (W7).** How does a motion regressor trained only on teacher readouts of real latents, then frozen, compare with the online critic? This tests the claim that online fitting to the generator's own estimates is necessary.

## 5. Limitations

Mostly yes. Sec. 5 lists the untested axes (lateral motion, pitch, other platforms and backbones, scenes dominated by independent motion, horizons beyond 6 s, downstream use). It also notes that the readout is the training teacher and scores sign only, and that each model is a single run. The impact statement addresses public-street footage, face exclusion and misuse. Suggestions:

- State in the main text, not only in Table 7 and Appendix B, that the readout and people disagree mainly on diagonals.
- Qualify the "diagonals included" claim in the abstract and contributions accordingly.
- Note explicitly that all external baselines are evaluated zero-shot out of domain while the proposed model is in domain, as a limitation of the cross-model comparison.

## 6. Overall Recommendation

**4: Weak accept.** The core finding is technically solid and well supported: a latent critic on a label-free, measurable action space turns a context-copying generator into a controllable one at equal compute. Impact is limited by a single domain and seed, by the absence of in-domain label-free alternatives and standard copying remedies as comparisons, and by weak compound-command control under independent checks.

## 7. Confidence

4: confident but not absolutely certain.

## 8. Ethical Concerns

None beyond what the impact statement already covers. The training data is public street footage that contains members of the public. The authors state that face-containing windows were excluded by manual review from all shown material, and the dataset licence (CC BY-SA 4.0) is cited.

## 9. Three Main Reasons for the Recommendation

1. **Strong, well-isolated core result.** At matched data, teacher, critic and compute, removing only the critic's gradient raises control failure from 1.2% to 85.8%. Flow, camera pose, blinded people (63.4% vs. 9.4%) and training-time FLIP probes independently confirm the drop (Tables 1, 3, 7; Figs. 7–9).
2. **Missing comparisons limit the method claim.** No in-domain label-free alternative (pose pseudo-labels, latent actions) or standard copying remedy (CFG, flip augmentation) is trained. The released baselines are out of domain, and on joint pass rate the model ties rather than beats the best two (Sec. 4.4, Table 4).
3. **Evaluation caveats temper the headline numbers.** The headline control figures come from a sign-only readout that is also the training teacher. People pass only 10 of 36 diagonals, and left diagonals turn about a third as far as pure turns (Tables 2, 7). Every variant is a single seed on one dataset with 6 s rollouts (App. L.2; Sec. 5).
