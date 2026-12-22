# Review — "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

Reviewer expertise: latent action models, learning control from unlabelled video (inverse dynamics, latent-action world models, video pretraining for robotics).

## 1. Summary

The paper turns a pretrained text-to-video DiT (Wan2.1-T2V-1.3B with LoRA) into an action-conditioned, autoregressive world model for a ground rover. It uses 88 hours of FrodoBots city video and no recorded actions, telemetry, calibration or camera trajectories. It has two components.

**(i) A label-free action space (Sec. 3.2).**
- CoTracker follows a fixed 10×10 grid over each 0.6 s chunk, giving a 200-d mean-displacement vector.
- The vector is PCA-projected and tanh-squashed per component.
- The two leading components (58.2% and 20.2% of variance) are the throttle and yaw commands. Eight components form a richer motion code.
- Validation on real footage: the coordinates are monotone in wheel speed and gyro rate across 1,258 rides (Fig. 1c,d; Fig. 2). They agree with blinded human labels and telemetry at AUC 0.96–0.99 (Table 5).

**(ii) An online "latent egomotion critic" (Sec. 3.3).**
- At each training step, the generator's one-step clean estimate is decoded, tracked and PCA-projected. This frozen, non-differentiable readout is the teacher target.
- A 59M-parameter 3D-CNN critic learns online to predict that readout from the latent, conditioned on flow time and the commanded code.
- The generator is then trained through the frozen critic toward the training chunk's own PCA code (Eqs. 6–10). There is no gradient through the decoder or tracker and no inference cost.

The central claim concerns teacher-forced training. Without the critic, a conditioned generator can lower its loss by continuing the context ("copying"). The critic turns this into command following.

**Evaluation ("action forcing", Sec. 4, App. F.1):**
- 30 scored low-egomotion contexts from held-out rides, 29 of them from five cities absent from training. Each context is continued under eight fixed compass commands plus a null command.
- Controlled ablation (No Critic): the critic and teacher still run and only the critic's gradient is switched off, so training compute is equal.
- Control failure is 1.2% for the default model and 85.8% for No Critic (Table 2). Under Pi3X camera pose, sign-correct control is 97.9% vs 16.2% (Table 3).
- Blinded people pass 35/35 single-axis rollouts of the default model vs 5/32 for No Critic (Table 7).
- Eight released world models are run out of domain through mapped interfaces. Five quality instruments, validated against human labels, are combined into a joint pass rate. On it the method is statistically tied with minWM and Matrix-Game 3.0 and significantly ahead of the other six (Table 4; App. L.3).

## 2. Strengths and Weaknesses

### Strengths

**S1. A clean causal ablation of the critic (Sec. 3.3, 4.1; Table 28).**
- No Critic runs the same teacher and trains the same critic at every step. Only the gradient into the generator is removed (λ_act = 0). GPU-hours are 862 vs 857.
- The effect is very large: 1.2% vs 85.8% failure (Table 2).
- It is consistent across three readouts (CoTracker–PCA 98.8/14.2, Farneback 98.3/16.7, Pi3X 97.9/16.2; Table 3/9) and across blinded people (Table 7).
- Training-time FLIP curves show the mechanism. No Critic's agreement with sign-flipped commands stays negative from about step 1k to 5k on the common source motions, while observed-command agreement stays positive (Fig. 9 vs Fig. 8). This is a convincing diagnosis of the copycat failure that observed-command metrics hide (Fig. 7, 10).

**S2. A simple, well-validated label-free action space (Sec. 3.2; App. B; Fig. 1, 2, 4; Tables 5, 6, 8).**
- From a latent-action perspective, a training-free, signed, origin-anchored and interpretable 2-D action space is a useful counterpoint to learned VQ/continuous latent actions.
- Validation against telemetry and blinded human labels is more careful than is usual in LAM papers. Examples: 85.7% of sensor-confirmed reversing windows get negative throttle (p. 15); annotator agreement is reported (Table 6).
- The authors are candid that PCA only recovers dominant egomotion axes (Sec. 5).

**S3. Evaluation that resists circularity.**
- The main readout is also the training teacher. The authors address this directly with independent Farneback flow, Pi3X pose and blinded human judgements (Sec. 4.1; App. B; Tables 7, 9, 10).
- The near-static rule is checked against people (AUC 0.967, p. 17).
- Each test context is held out at the ride level and almost always at the city level (App. F.1).
- Seeds are fixed across commands, so within a context the command is the only variable (p. 6).

**S4. Data efficiency on rare actions.** About 55 minutes of reverse motion (about 1% of the data; p. 5, App. E) is enough for backward control that passes on all pure-backward rollouts. No AdaLN fails 92% of backward commands with the same oversampling (Sec. 4.1). This supports the claim that signed coordinates let abundant forward data shape the negative branch (App. A).

**S5. Honest reporting.**
- The joint-pass ties with minWM and Matrix-Game 3.0 are stated plainly in the abstract and in Sec. 4.4, with context-bootstrap intervals.
- Leave-one-test-out (Table 30), leave-self-out reference (Table 29) and threshold sensitivity (p. 37) are reported.
- Single-seed status is declared (App. L.2).
- The diagonal and left/right weaknesses are surfaced rather than buried (Table 1).

### Weaknesses

**W1 (major). No learned-latent-action baseline, so the PCA action space and the critic are not disentangled.**
- The paper's argument against LAMs (Sec. 2, p. 3) is that an IDM encoder applied to generated frames "returns a code, but not a signed, ordered measurement anchored at a no-motion origin".
- However, the critic's stated requirements (p. 5, "What the critic needs from an action space") are only two: (i) a readout on every generated sample and (ii) commands in that readout's units. A frozen LAM/IDM encoder (Genie-style, LAPO, AdaWorld) satisfies both.
- So it is untested whether (a) the critic also removes copying for a LAM-conditioned world model, and (b) PCA actions are better or worse than learned latent actions for the same backbone and data. The paper contrasts its approach with these methods in Sec. 2 but does not compare against them.
- Without this comparison, the generality of the critic and the value of the PCA action space are both unclear.
- The "Scope" paragraph (p. 2) excludes recorded-label models, which is reasonable. It does not exclude unlabelled LAM baselines, which are the most direct competitors to contribution 2.

**W2 (major). The case that the critic is *needed* is narrower than the "equal compute" framing suggests.**
- Three alternatives are discussed only by argument (p. 5, "Why the critic removes copying, and what other remedies change"), never run:
  - classifier-free guidance at inference on a No Critic model;
  - a motion regressor fitted offline to real latents (no online fitting to generator samples);
  - a differentiable readout through the decoder.
- The CFG argument is inferred from No Critic's FLIP sign (Fig. 9). It is not an experiment.
- The motion-regressor variant matters most. The paper says it "would supervise the quantity L_act supervises". If it works as well, the online critic, which the paper calls "the core of the method", is not essential.
- Equal compute is guaranteed by construction (No Critic still runs the critic). It does not show that the cost of the teacher would not buy as much if spent on more flow-matching steps. Training lasts 5,000 steps (1.25–5 epochs, Sec. 4). Fig. 9 does look flat, but No Critic was not trained longer.

**W3 (major). Magnitude and compound control are weak, and the headline metric is sign-only.**
- The control criterion scores only the sign of each commanded axis (Sec. 4.1; Sec. 5 limitations).
- Pi3X shows diagonal turns well below pure turns. Right diagonals reach 0.69 of a pure right turn; left diagonals reach 0.34 (18° vs 53°; Table 1). People pass left diagonals in 1 of 21 rollouts (p. 16–17).
- The response curves show sub-unity gain and forward/backward asymmetry. In Fig. 17a, Default reaches about +0.4 at +0.5 and about −0.2 at −0.5.
- The contribution list (p. 3) claims "turning grows with the commanded turn" and a "scalable egomotion input", and App. A argues for the affine composition structure. The evidence supports sign control and monotone throttle response. It supports calibrated, composable magnitudes only partially.
- The authors' explanation (diagonal turns are rare during forward travel in real data; Table 8) is plausible. It also suggests the "composition" inductive bias of App. A is not what the model learns.

**W4 (major). Significance relative to the state of the art is limited by the evaluation design.**
- All external baselines run out of domain, through hand-authored mappings from compass commands to their interfaces (App. F.2). Some use turn-scaling calibrated on evaluation contexts (Table 13), and some need text-prompt neutralisation (p. 23).
- On the joint metric the method is indistinguishable from minWM and Matrix-Game 3.0 (Table 4, L.3), and people pass it at a similar rate to minWM and Yume-1.5 (Table 3).
- So the cross-model evidence shows that a label-free 1.3B model trained on 88 h is *competitive*. It does not show that it is better.
- The decisive evidence stays within one model family, on one robot and one dataset. The action space has 2 DOF (planar rover egomotion) and the horizon is 6 s.
- For the LAM / video-pretraining-for-robotics community, the open question is whether this extends beyond dominant camera egomotion: manipulation, multi-DOF agents, scenes dominated by independently moving objects. The paper explicitly leaves this untested (Sec. 5).

**W5 (minor). Single seed per variant (App. L.2).**
- The Default vs No Critic gap is far too large to be seed noise.
- Some ablation conclusions rest on single runs and differences of a few rollouts: Batch16 6.7% vs Default 1.2% failure; pca2/pca4/No Act Tok joint pass 29–42% (Tables 16, 17; Sec. G.3–G.4). Context bootstrap does not capture training variance (L.3).
- Phrases such as "In these single runs, eight components converge faster" (Fig. 14) are appropriately hedged. Tables 16/17 should carry the same caveat prominently.

**W6 (minor). The quality instruments are weak, and validated in-sample.**
- AUCs range from 0.68 (HF) to 0.78 (geometry). The combined verdict agrees with people's any-error judgement at Cohen's κ = 0.40 (Sec. 4.2; Table 18).
- Thresholds were chosen on the same annotations (acknowledged, p. 8).
- The joint pass rate (the only quantity used to rank against baselines) therefore carries substantial instrument error on top of the wide context-level intervals.
- The robustness analyses (Tables 29, 30; threshold sweep p. 37) help but cannot remove this.

**W7 (minor). Presentation.**
- The paper is dense and number-heavy. The abstract alone quotes about a dozen percentages, and some sentences (e.g. abstract lines 029–045; Sec. 1 p. 2) are hard to parse on first reading.
- Key claims in the main text rely on appendix tables cited out of order (Tables 7, 9, 10, 16, 19, 28 from Sec. 4).
- Coined terms ("action forcing", "copying", "conjuration", "near-static") are introduced quickly.
- The method itself is simple. A short algorithm box for one training step (teacher readout → critic update → generator update) and a compact main-text table with the No Critic ablation across all three readouts would make the core result much easier to see.
- The claim on p. 2 that "Labels do not prevent this" rests on pixel-measured commands, not recorded labels. It should be phrased accordingly.

**W8 (minor). The benchmark's context selection affects how copying shows up.**
- Contexts are the lowest-egomotion windows (App. F.1). A copying model therefore mostly appears as near-static: 165/240 No Critic rollouts (Table 19).
- This is a reasonable design for attributing motion to the command. Redirection against strong context motion, however, is tested only on training-time FLIP probes and on held-out windows in the response curves (Fig. 5, 6, 9), not in the 240-rollout benchmark.
- A held-out "moving context, opposing command" slice of the benchmark would test the copying claim more directly.

### Ratings justification

- **Soundness (3, good):** the core ablation is well controlled and independently corroborated. Lower ratings would require a flaw in that chain, and I found none. The open issues are untested alternatives (W2), sign-only scoring (W3) and single seeds (W5).
- **Presentation (2, fair):** complete and reproducible in detail, but the main text is overloaded with numbers and appendix pointers, and the simple method is harder to extract than it should be (W7).
- **Significance (2, fair):** the in-domain result is clear and useful for video-to-world-model adaptation. Impact is limited by one 2-DOF domain, out-of-domain baselines that end in ties, and no LAM comparison (W1, W4).
- **Originality (3, good):** reading a non-differentiable, label-free motion measurement through an online latent critic is a sensible new combination. Its ingredients are known: reward/cycle-consistency fine-tuning as in ControlNet++ and DRaFT, flow-subspace egomotion as in Roberts et al. 2009, and learned surrogate reward models.

## 3. Scores

- Soundness: **3** (good)
- Presentation: **2** (fair)
- Significance: **2** (fair)
- Originality: **3** (good)

## 4. Key Questions for Authors

1. **LAM baseline / LAM readout (W1).** Can you train the same Wan2.1 + LoRA model on the same 88 h with a learned latent action, using a frozen Genie/LAPO-style IDM encoder as both the conditioning and the critic's readout? Please compare it with and without the critic.
   - If the critic also fixes copying for LAM actions, the critic is a general contribution. I would raise significance, and the PCA space becomes a convenient but optional choice.
   - If LAM actions fail where PCA works, that strongly supports contribution 2.
   - If neither is tested, the claim that the critic "needs" a signed, origin-anchored space (Sec. 2) stays an assertion.

2. **Is the *online* critic necessary (W2)?** How does Default compare with a variant whose L_act uses a motion regressor fitted once to *real* latents (frozen, never trained on generator samples)? How does No Critic do with CFG at sampling time?
   - If the offline regressor matches Default, the "online latent critic" framing should be weakened. I would lower originality.
   - If it fails (e.g. because one-step estimates at high noise are out of distribution for a real-latent regressor), the paper's central design choice is much better justified, and I would raise soundness and significance.

3. **Magnitude and composition (W3).** Why do left diagonals turn only 0.34 of a pure left turn while right diagonals reach 0.69 (Table 1)? Is the cause the data (Table 8), the tanh squashing, or the critic's weighting W_c?
   - Could you report a magnitude-aware metric under Pi3X? For example, realised yaw and translation vs commanded strength across the five protocol levels, with a fitted slope and intercept per model.
   - Evidence of calibrated, approximately affine responses would substantiate the "scalable egomotion input" claim. Otherwise the claim should be reduced to sign control.

4. **Seed variance of the ablation grid (W5).** Even one additional seed for Default and one or two ablations (e.g. Batch16, pca2) would show whether the ordering in Tables 16/17 is stable. If it is not stable, the conclusions in G.3/G.4 should be removed from the paper. That would not change my view of the main critic result.

5. **Beyond dominant egomotion (W4).** Do you have any evidence, even only a PCA spectrum and component fields, that the recipe would yield usable axes on another egomotion corpus (driving, walking, drone)? Do the components remain stable when independent object motion is a larger share of tracked motion?
   - Positive evidence would broaden the significance beyond one rover dataset.
   - Without it, the contribution reads as a strong single-domain case study.

## 5. Limitations

Mostly yes. Section 5 explicitly lists the untested settings: lateral and pitch motion, manipulation, other platforms and backbones, object-dominated scenes, longer horizons and downstream planning. It also lists the evaluation caveats: the readout is also the training teacher, the test is sign-only, the instruments are validated in-sample, and each model is a single run. The Impact Statement addresses misuse and face exclusion.

Two suggestions:
- State in Sec. 5 that the action axes are tied to one camera rig and mounting. A different rig or field of view would change the PCA basis and require re-extraction.
- Say how the critic's training cost (decoding plus tracking at every step, Table 28) scales with resolution and clip length.

## 6. Overall Recommendation

**4 — Weak accept.**

The paper convincingly shows, within one domain, that an online critic reading a label-free pixel-motion measurement turns a copying, teacher-forced video world model into a controllable one at equal compute. The evidence is multi-readout and human-validated, and the reporting is careful and honest. Impact is limited by the single 2-DOF domain, sign-only control with weak compound and magnitude behaviour, ties with the strongest external baselines, and the absence of learned-latent-action and offline-regressor comparisons. These comparisons would tell us whether the critic or the PCA space is the essential ingredient.

## 7. Confidence

**4** — confident but not absolutely certain.

## 8. Ethical concerns

None warranted. The data is public (CC BY-SA 4.0). Windows with visible faces were excluded by manual review (Impact Statement). Misuse is acknowledged.

## 9. Three main reasons for the recommendation

1. **For:** a tightly controlled ablation (No Critic at equal compute, same teacher and critic) shows a large, multiply-corroborated effect: 1.2% vs 85.8% control failure, Pi3X 97.9% vs 16.2%, people 35/35 vs 5/32 on single-axis rollouts. The FLIP training curves give a clear mechanistic diagnosis of context copying.
2. **For:** a simple, training-free, signed action space recovered from unlabelled video, validated against telemetry and blinded humans. It learns backward control from about 1% reverse footage and generalises to unseen cities.
3. **Against (limits the score to weak accept):** significance is narrow. There is one 2-DOF rover domain and a single seed per variant. Control is sign-only, with weak diagonal and magnitude behaviour. The method is statistically tied with minWM and Matrix-Game 3.0 on the joint metric. And there is no comparison against learned latent actions or an offline motion regressor, so the paper does not show which of its two ingredients is essential.
