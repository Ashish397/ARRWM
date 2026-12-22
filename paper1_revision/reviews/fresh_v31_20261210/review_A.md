# Review: "Action Forcing: A Latent Egomotion Critic Makes World Models Controllable from Unlabelled Video"

## 1. Summary

The paper asks whether a pretrained video diffusion transformer can become an action-conditioned world model for real-world egomotion using only unlabelled video. It has two parts.

(i) **Action space from pixels.** The authors run CoTracker on a 10x10 grid over 0.6 s chunks of FrodoBots rover video (88 h, 11 cities). They stack the mean per-frame displacements into a 200-d vector, take PCA (d = 8), and tanh-squash the scores. The first two components behave like signed throttle and yaw (58.2% and 20.2% of variance; Fig. 1). They check these against telemetry that is never used in training, and against human labels (App. B, Tables 6-7, Fig. 2). Only (g0, g1) condition the DiT, through AdaLN and action tokens.

(ii) **A latent egomotion critic.** At each training step the current velocity prediction gives a one-step clean latent. A frozen "teacher" (VAE decode, CoTracker, PCA) measures the 8-d motion that latent renders (Eq. 6). A 59M-parameter 3D CNN critic learns online to predict that measurement from the latent, the flow time and the code y (Eqs. 7-8). The generator is then trained through the frozen critic toward the real chunk's code y (Eqs. 9-10, lambda = 0.3). No gradient passes through the decoder or tracker, and the critic is not used at inference.

The central empirical claim is that, at matched training compute, the critic turns a model that copies its context into one that follows commands. Evaluation uses Wan2.1-1.3B with LoRA, 5k steps, one training seed per variant, and an "action-forcing" benchmark: 32 low-egomotion held-out contexts (29 of the 30 scored contexts come from cities unseen in training) x 8 compass commands, 6 s rollouts, plus a no-op. Results:
- Control failure is 1.2% for Default against 85.8% for No Critic (Table 2).
- Flow and Pi3X camera pose agree with the training readout (Table 10).
- Blinded annotators pass 35/35 single-axis rollouts for Default against 5/32 for No Critic (Tables 3, 8).
- Diagonal commands under-turn, strongly so on the left side (Table 1).
- On a joint control-plus-quality measure built from five validated failure detectors (Sec. 4.2, App. H-I), Default (57.5%) cannot be separated from minWM (58.3%) or Matrix-Game 3.0 (54.2%), and is significantly above six other released world models evaluated out of their domain (Table 4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

- **S1. A clear diagnosis with a large, well-isolated effect.** The copycat failure of teacher-forced action conditioning is stated clearly (Sec. 1, p. 2; Sec. 4.1). The No Critic ablation changes only lambda_act; the teacher and critic still run, so the cost is equal (862 vs 857 GPU-h, Table 28). The gap is very large: control failure goes from 1.2% to 85.8% (Table 2), and people pass 9.4% vs 63.4% of rollouts (Table 3). The training-time GT-vs-FLIP curves (Figs. 7-9) show the mechanism: No Critic's agreement with sign-flipped commands stays negative while its agreement with observed commands stays positive. This is the most convincing part of the paper, and a single seed is unlikely to explain a gap this size.

- **S2. The evaluation does not lean on the training readout alone.** The obvious risk is circularity: the generator is trained toward the same CoTracker-PCA readout that scores it. The authors address this with:
  - three readouts (Farneback flow, Pi3X pose, CoTracker-PCA) that agree within about 1 point for Default (Table 10);
  - a blinded human study with inter-annotator agreement and re-judgement checks (App. B, Tables 7-8);
  - a near-static rule validated against people (AUC 0.967, p. 17).

  The human study is reported honestly. Every disagreement is a diagonal that people do not mark as turning (Table 8, kappa = 0.00 for Default), and the authors explain it with real-footage statistics (Table 9).

- **S3. Honest reporting of weak spots.**
  - Left diagonals turn only about a third as far as a pure turn under pose (Table 1; abstract).
  - Diagonal human pass rates are low (10/36).
  - Joint pass rates are only 57.5% and do not beat minWM.
  - Baselines run out of domain and are framed as "reference points, not a ranking" (Table 4 caption).
  - Threshold sensitivity, leave-one-instrument-out and leave-self-out analyses are provided (Tables 29-30, App. L.3).

  This is more careful than typical world-model evaluations.

- **S4. A practical, label-free action space.** A PCA of tracked motion gives signed, composable, zero-centred controls with a calibrated null command (Eq. 5). These controls are validated against telemetry the model never sees (Fig. 2: 85.7% of sensor-confirmed reversing windows are read as negative throttle). Backward motion is learned from about 1% of the footage (632 windows, App. E) and generalises to unseen cities (Table 2, ↓ column). That is a notable data-efficiency result.

- **S5. The quality instruments are carefully built.** Each of the five detectors is compared against alternatives and validated against human labels (Tables 18, 21-25). Figures 23-30 give concrete positive and negative examples. The conjuration detector, with its prior-appearance tests (App. H.5), is a useful contribution in its own right.

- **S6. Reproducibility detail is strong.** Exact sampler settings, seeds, baseline interface mappings (Tables 14-16) and compute (Table 28) are given. I did not find an explicit statement about releasing code or checkpoints, beyond the released HF/relocation reference tables (App. H).

### Weaknesses

- **W1 (major). Simpler fixes for copying are not compared.** The paper shows that critic supervision fixes copying relative to plain conditioning. It does not compare against standard, cheaper ways of increasing reliance on the action:
  - (a) action dropout plus classifier-free guidance on the action. Sec. 4.1 (p. 6) dismisses this because it "needs a model trained with the action dropped". That is a cheap training change, not a reason to leave it out.
  - (b) counterfactual data augmentation, such as horizontal flips, which reverse yaw exactly, with the PCA code recomputed.
  - (c) a direct reward gradient through the decoder and the (differentiable) tracker on a subset of steps. This would show whether the critic is a better signal or only a cheaper surrogate.

  Without these, the claim that "what turns label-free action conditioning into a controllable world model is a critic" (abstract) is supported only against the weakest alternative. It is especially relevant that (a) and (b) target the copycat problem directly.

- **W2 (major). The generality claims go beyond the evidence.** The title and abstract present the construction as applying to "any action space that can be measured on generated video" (abstract; Sec. 3.3, "Using the critic with your own action space"; p. 2). The paper tests one readout (CoTracker-PCA), one dataset (FrodoBots), one backbone (Wan2.1-1.3B), two control axes and 6 s horizons. The authors say other readouts "apply by construction and are not measured here" (p. 5). That makes the general claim a conjecture. The title, "Makes World Models Controllable", should be scoped, or a second instance should be shown: for example, pose-based y on the same data, or a second dataset or backbone.

- **W3 (major). Counterfactual commands from moving contexts are not tested on the final benchmark.** The headline benchmark starts from near-static contexts (App. F.1, e(w) <= 0.12). No Critic's failures there are mostly near-static rollouts (165/240, Table 19). So on the benchmark, "copying the context" mostly means "staying still". The stronger claim, following a command that contradicts ongoing motion (e.g. a forward-moving context told to reverse), is supported only by:
  - training-time cosine curves on the training readout (Figs. 7-9);
  - settled-response curves from the last 1,000 training steps (Figs. 5-6).

  Neither has pose or human confirmation, and neither uses the final checkpoint. A small final-checkpoint benchmark from moving contexts, with Pi3X and a few human judgements, would directly test the paper's central "copying vs control" framing.

- **W4 (minor to major). Only one training seed per variant.** This is stated in App. L.2. It is acceptable for the critic vs No Critic gap. It is not sufficient for the ablation conclusions (Table 5, Sec. G.3, e.g. pca2 vs pca8, Batch16, No Act Tok), which the authors themselves call "indicative". The ablation section should be worded with that in mind, and the main text should avoid sentences that read as conclusions from these runs.

- **W5 (minor). The mechanism is not explained.** The critic's target y is the real chunk's own code, the same motion the flow loss already supervises (Sec. 3.3; App. E). It is not explained why supervising the one-step estimate through a learned critic produces generalisation to counterfactual commands when the flow loss does not. Possible explanations include stronger gradients at high noise levels, where x̂_clean is blurry and the flow loss weakly depends on a, or an implicit re-weighting toward rare chunks whose motion differs from the context. Other gaps:
  - No analysis of teacher accuracy against flow time tau. Can CoTracker read motion from heavily blurred one-step decodes?
  - No analysis of how the critic's error evolves during training.
  - App. A's local control-affine hypothesis (Eqs. 11-13) is motivation and is not tested.

- **W6 (minor). Quality cost of the critic.** Default has much higher geometry and relocation failure than No Critic (15.8 vs 2.5, 20.0 vs 1.7; Table 5). The paper attributes this to No Critic barely moving (Sec. 4.2, p. 8). That is plausible, but quality is not compared at matched motion; for example, on No Critic's 75 moving rollouts, or on Default rollouts binned by realised motion magnitude. So a quality cost from critic gradients is not ruled out.

- **W7 (minor). Composition and magnitude.**
  - Diagonal commands compose poorly on the left: 17.7-18.1° vs 52.8° for a pure left turn (Table 1).
  - Diagonal human pass rates are 10/36 (Table 8).
  - Response magnitudes saturate well below unit gain (Fig. 17).

  The abstract reports this, but the contribution list (p. 3, item 3) still describes "simultaneous throttle-yaw control" as confirmed.

- **W8 (minor). The external comparison is of limited value for the paper's claim.** Baselines differ in training data, domain, resolution and interface (App. F.2, Table 12). Several needed authored control extensions, such as backward motion for Astra or trajectory generators for WorldCam and LingBot (App. F.2). The text carefully calls them reference points, but the abstract's sentence about separating the model from "the two strongest of eight released world models" still reads as a ranking. An in-domain label-free baseline would be far more informative: for example, Wan2.1 fine-tuned on FrodoBots with Pi3X/MegaSaM-estimated camera poses as the condition, in the style of Yume or GEM (Sec. 2).

- **W9 (minor). The quality instruments are weak and validated in-sample.** AUCs are 0.68-0.78 (Table 18), thresholds come from the same labelled sets, and the HF and relocation scores are peer-relative to a panel that includes the scored family (App. H). The authors acknowledge this (p. 8, "AUCs range ... so all agreements here are in-sample") and provide leave-self-out analyses (Table 29). Still, small differences in joint pass rate should not be read into.

- **W10 (minor, presentation).**
  - The main text is very dense with numbers and forward references to the appendix. Sec. 4.1 and 4.2 are hard to follow without App. B, F, H and K.
  - There is no qualitative rollout figure in the main paper. Fig. 3 is in App. C, which is unusual for a video-generation paper.
  - Some phrasing is awkward, e.g. annotators "pass" rollouts (abstract, p. 6).
  - Eq. 9 is repeated almost verbatim in App. E.

### Overall assessment by axis

- **Soundness (good):** a strong core ablation and an unusually thorough multi-instrument evaluation. It is held back by single seeds (W4), missing alternative fixes for the copycat problem (W1), and no final-checkpoint test from moving contexts (W3).
- **Presentation (good, with caveats):** the structure and figures are good. Density and appendix dependence hurt readability (W10).
- **Significance (good):** label-free control of real-world video world models is an important direction, and learning reverse control from about 1% of the data is notable. Impact is limited by one domain, two axes, short horizons and modest absolute quality.
- **Originality (good):** training through a learned differentiable surrogate of a non-differentiable perception readout is related to ControlNet++, reward-gradient fine-tuning and VPT-style pseudo-labelling (Sec. 2), and flow-PCA egomotion subspaces are old (Roberts et al., 2009). The new parts are the online latent critic in the command's own units, the copycat diagnosis, and the action-forcing protocol.

## 3. Scores

- Soundness: **3** (good)
- Presentation: **3** (good)
- Significance: **3** (good)
- Originality: **3** (good)

## 4. Key Questions for Authors

1. **Simpler fixes for copying (W1).** Can you report control failure on the Table 2 benchmark for a Default-architecture model trained without the critic, but with:
   - (a) action dropout plus action CFG at inference, and/or
   - (b) horizontal-flip augmentation (flipped frames, recomputed code)?

   If either closes most of the 1.2% vs 85.8% gap at similar compute, the central claim that the critic is what makes control work would be substantially weakened, and I would lower my score. If the critic remains clearly better, or is complementary, I would raise Soundness and Significance.

2. **Moving contexts at the final checkpoint (W3).** For held-out contexts with clear forward motion, how often does the step-5,000 Default model reverse under ↓, and how often does it turn against an ongoing turn, as measured by Pi3X and a few blinded human judgements? Compare with No Critic. A clear positive result would move the copycat claim from training-time curves to a direct test and strengthen my recommendation. A weak result would mean the benchmark mainly tests "starting from rest".

3. **Mechanism (W5).** How accurate is the teacher readout of x̂_clean as a function of flow time tau? Does restricting L_act to low-noise or high-noise timesteps change the outcome? An answer showing where the critic's gradient matters would make the method much better understood and more portable. If the effect depends on reading blurred high-noise estimates, that is important for anyone applying it with other readouts.

4. **Generality (W2).** Have you tried any second instance of the construction? Options include a different readout (e.g. Pi3X-derived y on the same data), a different backbone (e.g. Wan2.2-5B), or another dataset. Even one more instance would substantially support the "any measurable action space" framing. Without it, I would ask that the title and abstract be scoped to tracked-pixel egomotion on a rover dataset.

5. **Quality at matched motion (W6).** Comparing Default and No Critic rollouts with similar realised motion magnitude, are their geometry and relocation failure rates similar? If Default is clearly worse at matched motion, the critic has a quality cost that should be stated as a limitation. If not, the "moves more, so fails quality more" explanation is confirmed.

## 5. Limitations

Mostly adequate. Sec. 5 lists:
- untested lateral and pitch motion, other embodiments, backbones and datasets;
- scenes dominated by independent motion;
- horizons beyond 6 s;
- downstream planning.

The Impact Statement covers misuse and face exclusion. Suggestions:
- (i) State explicitly that results come from single training runs and that ablation differences are indicative. This is currently only in App. L.2 and the Table 5 caption.
- (ii) State the weak diagonal and left-side composition (Table 1) as a limitation in Sec. 5. It is currently framed as a finding.
- (iii) Note that the "any action space" construction has been demonstrated for only one readout.
- (iv) Note that the quality instruments have modest validity (AUC 0.68-0.78) and are validated in-sample.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4.** I am confident but not absolutely certain. I read the main text and the full appendix. I cannot verify results without videos or code.

## 8. Ethical Concerns

None beyond what the authors already address. The data is public street-level video (CC BY-SA 4.0) containing members of the public. The authors state that windows with visible faces were excluded by manual review and that no figure shows an identifiable face (Impact Statement, p. 9). The misuse potential for generating misleading footage of real places is acknowledged.

## 9. Three Main Reasons for the Recommendation

1. **A clear, well-isolated, large effect, independently confirmed.** At equal compute, the latent critic turns context copying (85.8% control failure) into reliable directional control (1.2%), including backward motion learned from about 1% of the data, in unseen cities. Flow, camera pose and blinded humans confirm it (Tables 2, 3, 8, 10; Figs. 7-9).
2. **Unusually careful evaluation.** Multiple readouts, a validated human study, validated quality detectors, bootstrap intervals, threshold and leave-one-out sensitivity checks, and honest reporting of weak diagonal composition and of not beating the strongest baselines (Tables 1, 4, 29-30).
3. **Held back from a higher score by the scope of the evidence.** There is no comparison with cheaper fixes for copying (action-dropout CFG, flip augmentation, a direct reward gradient). There are single seeds, one dataset, readout and backbone, against a general "any action space" framing. And the central counterfactual claim is not tested from moving contexts at the final checkpoint.
