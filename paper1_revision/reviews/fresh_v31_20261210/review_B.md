# Review — "Action Forcing: A Latent Egomotion Critic Makes World Models Controllable from Unlabelled Video"

Reviewer expertise: latent action models, learning control from unlabelled video (inverse dynamics, latent-action world models, video pretraining for robotics).

## 1. Summary

The paper fine-tunes a pretrained video DiT (Wan2.1-T2V-1.3B, LoRA) into an autoregressive world model for a ground rover. The training data is 88 hours of FrodoBots city footage, and no action labels are used. The action space comes straight from pixels. CoTracker follows a fixed 10x10 grid over each 0.6 s chunk. PCA on the resulting 200-d displacement vectors gives components, and the top two (58.2% and 20.2% of variance) are tanh-squashed into signed "throttle" and "yaw" coordinates (Sec. 3.2, Fig. 1, Fig. 4). These two coordinates condition the generator through AdaLN and action tokens.

The central contribution is an online "latent egomotion critic" (Sec. 3.3). At each step, the one-step clean estimate x̂_clean is decoded and tracked, then projected through the same frozen readout to give an 8-d motion code y^teach. A 59M-parameter 3D CNN critic is trained online to predict that code from the latent (Eq. 7–8). The generator then gets an extra loss that pulls the critic's prediction toward the real chunk's code (Eq. 9–10). No gradient passes through the decoder or the tracker, and nothing extra runs at inference.

The paper argues that teacher forcing alone lets the generator "copy its context". Turning off the critic's gradient at equal compute (No Critic) raises 8-direction control failure from 1.2% to 85.8% (Table 2, Table 5). The evaluation has several parts:
- An "action-forcing" benchmark: 32 low-egomotion held-out contexts × 8 compass commands, plus a no-op.
- Cross-checks of the training readout against Farneback flow, Pi3X camera pose and a blinded human study (Tables 1, 3, 8, 10).
- Five custom quality instruments combined into a joint pass rate (Sec. 4.2, App. H/I).
- A comparison with eight released world models used out of domain (Tables 2, 4). Here the method is statistically tied with the two strongest models (minWM, Matrix-Game 3.0) and ahead of the other six (Sec. 4.4, Tables 29–30).

## 2. Strengths and Weaknesses

### Strengths

- **A clean, large-effect central ablation.** Default and No Critic share the data, the action space, the teacher and the critic. They also cost the same (862 vs 857 GPU-h, Table 28) and differ only in λ_act (Sec. 3.3, Table 28). The gap is large and shows up under every readout:
  - CoTracker-PCA readout: 98.8% vs 14.2% direction pass (Table 10).
  - Flow: 98.3% vs 16.7%.
  - Pi3X pose: 97.9% vs 16.2%.
  - Blinded humans, single-axis rollouts: 35/35 vs 5/32 (Table 8).

  The training-time GT-vs-FLIP curves (Figs. 7–9) are a useful diagnostic. They show No Critic tracking the observed motion while anti-tracking the flipped command, which is the copycat signature (App. G.1). This is the most convincing part of the paper.
- **A signed, ordered action space with a defined origin, at almost no cost.** For readers working on latent actions, this is a useful alternative to discrete VQ latent codes. Each axis has a sign, it composes, and it reads back from generated video with the same pipeline. The calibrated null command (Eq. 5) gives a meaningful no-op. Agreement with telemetry is reported carefully:
  - Monotone wheel-speed and gyro curves (Fig. 2).
  - 85.7% of sensor-confirmed reverse windows scored as reverse (App. B).
  - Direction AUC ≥ 0.96 against human labels and telemetry (Table 6).
- **Reverse control from very little data.** Reverse is about 1% of the footage, roughly 55 min (Sec. 4, App. E). Backward and backward-diagonal commands fail at most 7% under the readout (Table 2). Reverse motion is confirmed by flow and pose in 96–98% of backward-turn rollouts (App. B). People pass all backward single-axis rollouts they judged.
- **Honest, extensive validation and reporting.** Several practices here are better than usual in this area:
  - The readout is checked against independent instruments that never enter training (flow, Pi3X, humans), not just reported under the training readout.
  - The paper says where people disagree with the readout (diagonals, Table 8) and that the readout is stricter than people on minWM.
  - It gives bootstrap intervals and threshold-sensitivity sweeps (App. L.3).
  - It states plainly that the joint pass rate does not separate Default from minWM or Matrix-Game 3.0 (Sec. 4.4).
  - The near-static rule (AUC 0.967 vs people, App. B) closes the obvious loophole of "passing" by not moving.
- **The construction is reasonably described for reproduction.** Architecture, loss weights, sampling seeds, interface mappings for every baseline (App. F.2, Tables 14–16) and training infrastructure (App. L) are all given.

### Weaknesses

- **(Major) The causal claim is stronger than the ablation supports.** The abstract and introduction say "what turns label-free action conditioning into a controllable world model is a critic" (abstract; Sec. 1; Sec. 3.3 "the critic is what makes control work"). The only alternative tested is "no auxiliary loss at all", trained for the same 5,000 steps (App. L.1). Standard remedies for copycat or context-reliance in autoregressive video models are not compared:
  - Context noise or corruption augmentation.
  - Action dropout with classifier-free guidance on the action. Sec. 4.1 dismisses this as a "complement", but training with action dropout is cheap, and this is the most common fix.
  - Simply training No Critic longer, or spending the teacher's compute on more flow steps. "Equal compute" is enforced by running an unused teacher.
  - A direct, non-learned version of the same signal, e.g. backpropagating a differentiable flow loss through the decoder, as in ControlNet++/reward fine-tuning (Sec. 2).

  Fig. 9 shows No Critic's FLIP agreement flat or negative to step 5,000, but one 5k-step single-seed run (App. L.2) cannot tell "the critic is necessary" apart from "the critic is one sufficient accelerator". As written, the evidence supports "an online critic suffices, and at this budget the plain flow objective does not".
- **(Major) Cross-model comparison is uninformative about the contribution, and the label-free alternatives that matter are missing.** The eight released baselines differ in training data, domain, backbone (five 1.3B, three Wan2.2-5B), control interface and turn scale. They are scored on FrodoBots contexts that only our model has seen in training (Sec. 4 "Comparisons"; Table 4 caption says "reference points, not a ranking").

  Where the numbers could have been strong, the method is tied with the best baselines:
  - Joint pass 57.5 vs 58.3 (minWM) and 54.2 (Matrix-Game 3.0), with wide intervals (Sec. 4.4, Table 29).
  - Blinded human pass: 63.4% vs minWM 64.0% and Yume-1.5 66.0% (Table 3, Table 8).
  - Single-axis human passes for minWM (24/25) and Yume (22/25) are almost as high as Default's (35/35).

  So the human study does not show a control advantage over out-of-domain baselines. Only the training readout shows a wide one (Table 2).

  From a latent-action perspective, the missing comparisons are in-domain, same-backbone ones:
  - (i) A Genie/AdaWorld-style latent action model trained on the same 88 h, with the same generator.
  - (ii) Pseudo-labels from an off-the-shelf camera-pose estimator (as in Yume/GEM, Sec. 2), with and without the critic. This would test the claim that the critic is instrument-agnostic (Sec. 3.3 "Using the critic with your own action space"), which is asserted but "not measured here".
  - (iii) The recorded telemetry as an upper reference. It is explicitly scoped out (Sec. 1 "Scope"), but without it the reader cannot judge what being label-free costs.
- **(Major) Generality is claimed but not demonstrated.** The abstract says "the construction applies to any action space that can be measured on generated video", and contribution 1 repeats it. Everything else is narrower: one dataset, one robot, two planar egomotion axes, 6 s rollouts, one backbone, one seed per variant (Sec. 5 lists most of these as untested).

  For this community the key limitation is that the "action" is camera egomotion. That is the case where action is almost fully observable from pixels, and pseudo-labelling through tracking or SfM is already standard. The hard latent-action setting is agent actions that are not camera motion (manipulation, other agents), and there the PCA-of-tracks construction does not obviously apply (Sec. 5). The paper should narrow the claim, or show at least one second action space or dataset.
- **(Major) Composition is weak under independent measurement.** Under Pi3X:
  - Left diagonals turn about 1/3 as far as a pure left turn (18° vs 53°).
  - Right diagonals turn about 0.69 as far (Table 1).

  People pass 0/12 backward-left and 1/9 forward-left diagonals, and 10/36 diagonals overall (App. B, Table 8). Every human–readout disagreement is a diagonal the readout passes and people fail (Cohen's κ = 0.00 for Default). This means the readout is lenient exactly on the compound commands that the "composable" action space is meant to serve.

  The left/right asymmetry is reported but not explained. Two candidates to discuss:
  - Training-data imbalance: forward-right 188 min vs forward-left 109 min (Fig. 8 panel titles).
  - The PCA basis not matching J(c) (App. A, Eq. 14).
- **(Minor) Quality instruments are only weakly validated.** The joint pass rate rests on five bespoke instruments:
  - Human agreement AUCs of 0.68–0.78 and F1 0.89 on 37 enriched examples (Table 18).
  - Cohen's κ = 0.40 for "any flagged failure" vs humans (Sec. 4.2).
  - All agreement is in-sample (Sec. 4.2).

  The HF and relocation instruments use a family-balanced reference panel, and the paper takes care with this (App. H, Table 29). This is acceptable for a secondary metric, but it means joint-pass differences of <15 points are not interpretable. The paper largely acknowledges this.
- **(Minor) Benchmark design.** All 32 test contexts are chosen as low-egomotion, start-from-rest windows (App. F.1). This makes attribution clean, but it means the held-out benchmark never tests redirecting ongoing motion, which is the copycat case the paper motivates. That is tested only by training-time FLIP curves on training-distribution windows (App. G.1). A held-out "flip an ongoing motion" test would directly support the headline mechanism.
- **(Minor) Possible critic exploitation.** The generator is optimised against a learned surrogate of the same readout used as the primary metric. External readouts mitigate this (Table 10), but the paper does not discuss whether the generator learns critic-specific motion artefacts. The motion-specific checks above do not cover this; the quality checks do, only indirectly. A short analysis would help, for example the gap between critic prediction and the true y^teach over training on generator samples.
- **(Minor) Presentation.** The main text is very dense with numbers, and several key facts appear only in the appendix (equal-compute accounting, context selection, near-static rule). Some phrases need decoding:
  - "Action forcing" is the title concept but is defined as the evaluation protocol (Sec. 4).
  - The abstract mixes readouts (97.9% under pose vs 98.8% under PCA).
  - Phrases like "people pass 35 of 35 single-axis rollouts" hide that the human sample is 71 rollouts.

  Figures 15–20 (wedge plots) are hard to read at printed size. Sec. 4.1's paragraph on near-static and human strictness could be shortened.

**Justification of fair ratings.**
- **Presentation (2):** the writing is precise but overloaded. Main claims and their caveats are spread across the text and 30 appendix tables, so the reader has to reconstruct which comparisons are significant.
- **Significance (2):** the demonstrated scope is one planar-egomotion dataset. Against released models the method is tied with the top two. The most relevant in-domain label-free alternatives are absent, so the field cannot yet tell how much the critic adds over existing pseudo-labelling or latent-action pipelines.

## 3. Ratings

- Soundness: 3 (good)
- Presentation: 2 (fair)
- Significance: 2 (fair)
- Originality: 3 (good)

## 4. Key Questions for Authors

1. **Necessity vs sufficiency of the critic.** Do you have No Critic results at 2–4× the training steps, or with the teacher's compute reallocated to extra flow steps? Do you have runs with context-noise augmentation or action-dropout + CFG (no critic)?
   - If these still fail badly (e.g. >50% control failure), I would accept the "critic is what makes control work" framing and raise Soundness/Significance.
   - If any of them comes close to Default, the contribution reduces to "a convenient auxiliary loss", and my score would not change or would go down.
2. **In-domain label-free alternative.** Have you trained the same Wan2.1 LoRA generator on the same 88 h with either (a) a latent-action model's codes or (b) camera-pose pseudo-labels (e.g. MegaSaM or Pi3X), with and without your critic?
   - A positive result for (b)+critic would directly support the instrument-agnostic claim (Sec. 3.3), currently "not measured".
   - A clear gap over (a) would show the value of the signed PCA space.
   - Either would substantially raise my Significance rating.
3. **Diagonal asymmetry.** Why do left diagonals turn only about a third as far as right ones under Pi3X (Table 1), when pure left/right turns are symmetric? Is it explained by the forward-left vs forward-right data imbalance (Fig. 8), by the PCA basis, or by the critic's weighting (W_c, Eq. 8)?
   - A diagnosis with a fix (e.g. rebalancing) would address my composition concern.
   - If it is not understood, "composable" should be weakened in the claims.
4. **Held-out redirection.** Can you report, on held-out rides, sign-flipped commands applied to contexts already in motion (the FLIP test of App. G.1, but at evaluation)? This is the copycat case your method targets. A strong Default vs No Critic gap here would make the mechanism claim much more convincing than the start-from-rest benchmark.
5. **Critic exploitation.** During training, how does the critic's error on fresh generator samples evolve, relative to the true y^teach? Is there evidence that the generator produces motion the critic scores well but the frozen readout does not? Evidence that this gap stays small would remove a residual soundness concern.

## 5. Limitations

Partially adequate. Sec. 5 honestly lists untested axes: lateral motion and pitch, manipulation, other platforms and backbones, longer rollouts, and downstream planning. The Impact Statement covers privacy (faces excluded by manual review) and misuse. Suggestions:
- Remove or qualify the "applies to any action space" claim in the abstract and contribution 1, consistent with Sec. 5.
- State explicitly that the method needs the controlled quantity to be the dominant source of tracked-pixel motion. This excludes most agent-action (non-egomotion) settings that latent-action models target.
- State that each variant is a single seed, so ablation differences among the functioning variants (pca4, pca2, Batch16) are indicative only. This is done in Table 5's caption, and should also appear in the conclusions.
- Note the human study's sample sizes (71 Default rollouts, 36 diagonals) next to the headline human results.

## 6. Overall Recommendation

**3 — Weak reject.**

## 7. Confidence

**4** — confident but not absolutely certain.

## 8. Ethical Concerns

None beyond what the paper addresses. Street footage of the public is handled by excluding windows with visible faces through manual review, and the misuse risk of controllable video models is noted in the Impact Statement.

## 9. Three Main Reasons for the Recommendation

1. **Strong, carefully validated core result.** At equal compute, the online latent critic turns a non-following model (85.8% control failure) into one that follows signed throttle/yaw commands, including rare reverse. Flow, camera pose and blinded people all confirm this (Tables 2, 3, 8, 10). This is a genuine merit.
2. **The causal and comparative claims are under-supported.** The critic is compared only with "no auxiliary loss" at one 5k-step budget and one seed. Standard anti-copycat remedies and in-domain label-free alternatives (latent-action codes, pose pseudo-labels, with and without critic) are missing. Against released models the method is statistically tied with the strongest two under both the joint metric and blinded human judgement (Sec. 4.4; Table 3).
3. **Scope is narrow relative to the claims.** The paper covers one dataset, two planar egomotion axes in the setting where actions are nearly observable from pixels, and weak human-judged diagonal composition (10/36; left diagonals turn ~1/3 as far). This sits uneasily with the abstract's "any action space" and "composable" claims.
