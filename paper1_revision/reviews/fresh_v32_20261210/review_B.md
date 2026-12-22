# Review: "Action Forcing: A Latent Egomotion Critic Turns Unlabelled Video into a Controllable World Model"

## 1. Summary

The paper trains an action-conditioned video world model on about 88 hours of FrodoBots city-rover video. It uses no recorded actions, telemetry, calibration or camera trajectories. The action space comes from pixels. CoTracker follows a fixed 10x10 grid over each 0.6 s chunk, the per-frame displacements are stacked into a 200-d vector, and PCA is fitted over the corpus. The two leading components, after tanh squashing, become a signed, centred 2-D command. The paper calls them "throttle" (58.2% of variance) and "yaw" (20.2%) (Sec. 3.2, Fig. 1, Fig. 4). Wan2.1-1.3B with LoRA is conditioned on this command through AdaLN and action tokens (Sec. 3.1).

The central component is an online latent critic (Sec. 3.3). A frozen teacher decodes the generator's one-step clean estimate, tracks it and projects it onto the PCA basis. This gives the motion the generator actually rendered (Eq. 6). A 59M-parameter 3D CNN learns to predict that measurement from the latent (Eq. 7-8). The frozen critic then supervises the generator toward the motion code of the real training chunk (Eq. 9-10), so no gradient passes through the decoder or tracker.

The authors argue that, under teacher forcing, a command equal to the context's own motion invites copying (the "copycat" problem). They test this with "action forcing": 32 low-motion contexts from held-out rides, mostly in unseen cities, are each continued under eight constant compass commands and one no-op (Sec. 4, App. F).

The main results are:
- The critic-free ablation, at matched GPU-hours, fails 85.8% of directional rollouts, against 1.2% for Default (Table 2, Table 28).
- Default's control is confirmed by Farneback flow and by Pi3X camera pose, which the critic never trains against (97.9% pass under pose; Table 10).
- Blinded annotators pass Default on 35/35 single-axis rollouts (Table 3, Table 8).
- Default holds still under a calibrated null command (Sec. 4.3).
- Default learns backward driving from about 1% reverse footage.

A suite of five human-validated quality instruments (App. H, I) gives a joint control-and-quality pass rate. On it Default (57.5%) cannot be separated from minWM (58.3%) or Matrix-Game 3.0 (54.2%), and it is significantly above six other released world models (Table 4, Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

**S1. A clean, convincing demonstration of the central causal claim.** Default and No Critic differ only in lambda_act (Eq. 10). The teacher and critic still run in No Critic, so GPU-hours match (862 vs 857, Table 28). The gap is very large: 1.2% vs 85.8% control failure (Table 2, App. Table 17), and No Critic has 165 near-static rollouts (Table 19). The training-time FLIP diagnostic shows the mechanism directly, not only the end result (Fig. 7-9). Under sign-flipped commands, No Critic's agreement stays negative from step ~1,000 to 5,000 while observed-command agreement stays high. Default's FLIP agreement turns positive in all eight source-motion groups. This is a useful methodological point for the latent-action and video-world-model community: agreement with observed commands is not evidence of control (Sec. 4.1, App. G.1), and counterfactual commands from rest are a simple remedy for evaluation.

**S2. A label-free action space that is well validated.** As someone who works on latent actions, I find tracked-pixel PCA a sensible, deliberately low-tech choice. It gives a signed, ordered axis with a defined origin, which discrete or VQ latent-action codes do not (Sec. 2, App. A). The validation is unusually thorough:
- monotone relations to wheel speed and gyro across 1,258 rides (Fig. 1c,d; Fig. 2);
- direction AUC of at least 0.98 against blinded human labels on 7,567 window annotations, matching or exceeding telemetry (Table 6);
- 85.7% of sensor-confirmed reverse windows marked as reverse (App. B).

The calibrated null command (Eq. 5) is a careful detail that makes the stationarity test meaningful.

**S3. The evaluation avoids self-confirmation more than most work in this area.** The generator is trained toward its own readout, and the authors take this seriously. They rescore every rollout with Farneback flow and Pi3X pose (Table 10, Table 11). They run a blinded five-annotator study with inter-rater agreement reported (App. B, Tables 7-8). They check the near-static rule against people (AUC 0.967) and show it is stricter than people on minWM. The test contexts are almost entirely from unseen cities (App. F.1). Sampling noise is fixed per block, so the command is the only input that varies across a context's eight rollouts.

**S4. Out-of-support generalisation.** Training contains only about 55 minutes of sustained reverse footage, oversampled 6x (Sec. 4, App. E). Default still reverses on every backward and backward-diagonal command (failing at most 7% of any backward command, Table 2). Pose and flow detect reverse in at least 95% of backward-turn rollouts (App. B, "Backward turns"). Under held-out forward-moving windows with sign-flipped commands, realised throttle keeps growing past the reverse training support (Fig. 5). This is the most interesting evidence that the model learned a shared signed axis rather than memorised behaviours.

**S5. Honest scoping and reporting.** The paper does not claim to beat the strongest baselines on the joint test (Sec. 4.4, Table 29-30). It states that the cross-model table gives "reference points, not a ranking" (Table 4 caption). It reports the weak left diagonals openly (Table 1). It lists untested axes, platforms and horizons (Sec. 5). It states that each variant is a single seed (App. L.2). It also documents failure modes of the baselines and of its own ablations in detail (App. F.2, J, K).

### Weaknesses

**W1 (major). The only within-backbone alternative is "no remedy at all".** The headline claim is that "at equal training compute, a latent critic ... is the difference between a world model that follows commands and one that copies its context" (Abstract; Sec. 1). The experiments support a narrower claim: the critic, compared with doing nothing. Section 3.3 argues in prose that the obvious cheap remedies do not address the same failure:
- classifier-free guidance "rescales the action-dependence L_flow has learned";
- horizontal-flip augmentation;
- context noise;
- longer training.

None of these is tested. CFG with action dropout and w>1 is the standard tool for strengthening conditioning, and it needs only one extra training choice. A single run of it at matched compute would show whether the critic is necessary or just one sufficient fix.

The equal-compute framing is also somewhat generous. No Critic spends its budget running a teacher and critic it does not use (Table 28). A truly compute-matched No Critic would train for more steps. Figure 9's flat FLIP curves suggest this would not help, but the claim should then rest on the curves, not on matched GPU-hours.

**W2 (major). The independent human evidence does not separate Default from the baselines on control.** The 97.9%/98.8% control figures come from readouts. The readout is the same pipeline the critic is distilled from (CoTracker-PCA). Flow is a closely related image-motion measure. Pi3X is the only geometric check. The blinded human pass rates show something different (Table 3, Table 8):
- Default 63.4% [51.8, 73.6];
- minWM 64.0%;
- Yume-1.5 66.0%.

These are indistinguishable. Most of the readout-vs-human gap for Default comes from diagonals, where people passed 10 of 36. The paper attributes this to people missing small turns during travel (Sec. 4.1; Tables 1 and 9). That explanation is plausible and backed by the gyro data. Still, two points follow:
- The most independent evaluator cannot tell Default from two baselines on overall control. The 35/35 single-axis result is strong, but minWM is 24/25 and Yume 22/25.
- For Default, readout-human agreement is kappa = 0.00 (Table 8).

I do not think this undermines the No Critic comparison (people pass No Critic on 9.4%). It does mean the cross-model control column of Table 2 (e.g. minWM 22.5% failure vs Default 1.2%) should not be read as a human-level difference.

**W3 (major). Composition is weak and asymmetric, and the sign-only criterion is lenient.** Contribution 3 says that "turning grows with the commanded turn". Under pose, however:
- left diagonals turn only 17.7-18.1 degrees against 52.8 degrees for a pure left turn, a ratio of 0.34 against a commanded 0.71;
- right diagonals turn 28.3-48.4 degrees (Table 1).

People pass 1 of 21 left-diagonal rollouts. The authors show that the null offset is negligible and that forward-left and backward-left are equally affected (App. B, "The diagonal turn under flow and pose"). So the asymmetry is real and unexplained.

The control criterion also scores only the sign of each commanded axis plus a near-static check (Sec. 4.1). Any rollout with a small yaw of the right sign passes a diagonal. Magnitude calibration appears only in dose-response curves in readout units (Fig. 5-6, 17) and the Pi3X medians of Table 1. There is no metric-unit or pose-based gain analysis across command strengths. For a "controllable world model", a monotone, symmetric dose-response under an independent measure (pose) would be more convincing than a binary sign test.

**W4 (major). The mechanism is under-explained.** No counterfactual command ever enters training (Sec. 3.3, App. E): y is the real chunk's code, and L_flow already rewards reproducing that chunk. So it is not obvious why distilled motion supervision on the one-step estimate makes the generator depend on a rather than on the context. Several candidate explanations are possible:
- (a) Emphasis on high-noise timesteps, where the context constrains x̂_clean less.
- (b) The minority of training chunks where motion changes between context and target.
- (c) An effective re-weighting of the action-relevant part of L_flow.

The paper describes the critic's effect, but not which samples or noise levels produce it. This matters for originality. If (c) is the explanation, the method is close to reweighted flow matching, or to latent reward feedback in the style of ControlNet++/DRaFT (cited in Sec. 2). The critic input-shuffling test (App. E: latent explains 91-96% of throttle variance) rules out the critic simply echoing y, which is good. It does not explain the generator side.

**W5 (major). Scope and novelty relative to the latent-action literature.** The paper positions itself against latent-action models (Sec. 2). Its argument is that inverse-dynamics codes are not signed, ordered or anchored at a no-motion origin, so they cannot supply the critic's target. Two things are missing to back this up:
- No latent-action baseline is trained on the same data and backbone, for example an IDM/VQ code conditioning Wan2.1, with or without a critic.
- The critic is never shown to help with any action space other than tracked-pixel PCA.

The second gap is notable because the paper presents the critic as a "drop-in" for any readout that "returns a value on every generated sample" (Contribution 1; Sec. 3.3). The evidence covers one readout, one domain (planar rover egomotion), one backbone, 6-second horizons, and low-egomotion starting contexts. Several of these restrictions are acknowledged (Sec. 5). The individual ingredients are known:
- flow subspaces for egomotion (Roberts et al., 2009);
- reward or consistency feedback through one-step estimates (Clark et al., 2024; Li et al., 2024).

The new part is the combination and the online latent distillation. I count that as moderate originality.

**W6 (minor). Single seed per variant.** App. L.2 notes that each variant is a single seed. This does not matter for the Default-vs-No-Critic gap, which is huge. It does make the pca2/pca4/batch/pathway ablations (Table 5, Table 17, Fig. 12-14) hard to interpret, and the paper rightly calls those differences "indicative". The bootstrap intervals resample contexts only (App. L.3).

**W7 (minor). The quality instruments are bespoke and only moderately accurate.** The five instruments have AUCs of 0.68-0.78 (Table 18). They were selected and validated on the same labelled sets (Sec. 4.2 says they are in-sample). Relocation and HF are peer-referenced against a panel that includes the scored model's family (App. H). The threshold sensitivity and leave-one-out analyses (App. L.3, Tables 29-30) are reassuring. Even so, the joint pass rate is a composite of noisy, custom detectors, and its main use (Default ≈ minWM ≈ MG3) is a non-result. I would not ask for more here. I flag it only because it limits what Table 4 can show.

**W8 (minor). Baselines are confounded by domain, interface and authored extensions.** The baselines are out-of-domain. Their backward, diagonal and no-op inputs are authored by the authors (App. F.2, "Authored interface extensions"), and turning is rescaled for three of them (Table 14). The paper is transparent about this. Still, the cross-model numbers mainly show that released models do not transfer to FrodoBots under these mappings, not that the method is better.

**W9 (minor). Presentation.** The writing is dense, and the main text leans heavily on appendix pointers. Several sentences are hard to parse on first reading. Examples are the abstract's "is the difference between a world model that follows commands and one that copies its context" and "nearly all in cities it never saw".

Some key method details are only in the appendix:
- the critic/generator update schedule;
- how x̂_clean is used at all noise levels;
- the reverse-window oversampling.

The main text would read better with:
- one schematic figure of the training loop (teacher → critic → generator);
- fewer inline numbers per sentence in Sec. 4.1.

The figure-heavy appendix is otherwise well organised.

## 3. Scores

- **Soundness: 3 (good).** The core causal claim (critic vs no critic) is well supported by several readouts and by people. Claims beyond it (necessity of the critic, composition, cross-model control advantage) are weaker (W1-W3).
- **Presentation: 2 (fair).** The content is complete and carefully documented, but the main text is very dense and hard to follow without the appendix (W9).
- **Significance: 3 (good).** It is a practical, cheap recipe for label-free control of a real-world video world model. The copycat diagnostic and action-forcing protocol are likely to be reused. Impact is limited by the single domain and readout (W5).
- **Originality: 3 (good).** The ingredients are known, but online latent distillation of a non-differentiable motion readout, used as a remedy for context copying, is a new and well-motivated combination (W5).

## 4. Key Questions for Authors

1. **Alternative remedies (W1).** Have you trained, at matched compute, a variant with action dropout and classifier-free guidance (w>1) and no critic? Alternatively, a No Critic run trained for the extra steps its unused teacher/critic would buy? If CFG alone fixes most of the copying, I would see the critic as one of several remedies and lower significance and originality. If CFG fails as the No Critic FLIP curves suggest, the "critic is the difference" claim becomes much stronger and I would raise my score.

2. **Mechanism (W4).** Which training samples and noise levels drive the effect? For example: restrict L_act to chunks whose motion matches the context, or to low or high tau only, and report FLIP curves. Showing that the critic works mainly through high-noise steps or motion-change chunks would clarify how it relates to reweighted flow matching. A distinct mechanism would strengthen the originality case.

3. **Diagonal asymmetry and magnitude (W3).** Can you explain why left diagonals turn only about a third as far as pure left turns, and report a pose-based dose-response (degrees per unit command, forward and backward) across several command strengths? A symmetric, monotone pose response would support the composition claim in Contribution 3. If the asymmetry traces to the PCA basis (e.g. g1 mixing with roll g6, Fig. 20) or to the data, saying so would make the limitation precise. Either answer would raise my confidence in soundness.

4. **Human-level cross-model control (W2).** People rate Default, minWM and Yume-1.5 the same overall (Table 8). Do you have a larger human sample, stratified by command type, showing where Default's advantage lies? If people confirm a clear advantage on backward or stationary commands, the cross-model control claims would be better grounded. If not, I would ask that Table 2 be framed explicitly as readout-only.

5. **Generality of the critic (W5).** Have you tried the critic with any other action space on the same data? Examples are a learned latent-action (IDM) code or the recorded commands/telemetry you hold out. Evidence that it also removes copying there would substantively support the "drop-in" claim of Contribution 1 and raise significance.

## 5. Limitations

Yes, mostly. Section 5 and the Impact Statement cover:
- only egomotion axes present in the data;
- a single rover dataset;
- 6-second horizons;
- no downstream planning;
- possible misuse to create misleading footage of real places;
- exclusion of face-containing windows by manual review.

Suggestions:
- State the evaluation restriction to low-egomotion starting contexts (App. F.1) in Sec. 5.
- Note the dependence on a dataset where egomotion dominates tracked-motion variance; scenes dominated by independent motion are named, but the failure mode of PCA there is not characterised.
- Mention that the street footage covers specific cities, so generalisation claims are bounded by that geographic and visual coverage.

## 6. Overall Recommendation

**4: Weak accept.**

## 7. Confidence

**4.** I am confident but not absolutely certain.

## 8. Ethical Concerns

None that need flagging. The data is public (CC BY-SA 4.0). Face-containing windows were excluded from figures and evaluation by manual review, and dual-use is acknowledged.

## 9. Three Main Reasons for the Recommendation

1. **The core claim is clearly demonstrated.** At matched GPU-hours, the latent critic turns a context-copying model (85.8% control failure) into one that follows counterfactual commands (1.2%). Training-time FLIP curves, three readouts including Pi3X pose, and blinded people all confirm this, including backward driving learned from about 1% reverse footage.
2. **It is useful to the community.** The tracked-pixel PCA action space and the action-forcing protocol are simple, label-free and carefully validated against telemetry and humans. They expose a copycat failure that observed-command agreement hides.
3. **Impact is limited by gaps in the evidence.** No alternative remedy (e.g. CFG) is tested, so necessity is unproven. Diagonal composition is weak and asymmetric, and control is scored by sign only. People cannot separate Default's control from minWM or Yume-1.5. The work uses one domain, one readout, one seed, and gives no mechanistic account of why critic supervision without counterfactual commands removes copying.
