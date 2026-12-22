# Science court: judgement on "Action Forcing" (ICML 2026, v19)

Record read: the v19 source and PDF, reviews A, B and C, the defence brief, the three replies, the v15 round, CANONICAL_NUMBERS.md and veteran_changes.md. Clerk's facts are accepted as found.

## Preliminary facts

- **Pi3X count (127 vs 130).** Defence right; all three reviewers agree. The .tex already says 130. The sentence should also say which models account for it (Matrix-Game 2.0 38, Astra 32, ABot-World-0 30, Table 7) and that Pi3X read every rollout of the authors' eight variants (Table 6).
- **Reviewer A's P3 (Matrix-Game 3.0 pose n = 240).** A is wrong. Table 6 gives n = 228, and the counts implied by Table 6 sum to 130, matching Table 7 and Sec. 2. No change.
- **Faces (Figs. 23, 27).** Outside this pass (authors' decision). The Impact Statement's "no figure shows an identifiable face" stands or falls with that decision; the authors must make the two agree.
- **No Critic FLIP figure.** Not verified as coming from the reported run, and all three reviewers found the defence's description selective. It does not enter the paper in this pass (see D1).

## Defence arguments

**D1. Critic effect is large, compute-matched and claimed only within budget. Defence wins on scope; reviewers win on necessity.**
The gap holds under all three readouts (98.8/98.3/97.9 vs 14.2/16.7/16.2), compute is matched (862 vs 857 GPU-h), and among moving rollouts No Critic passes 45.3% against 99.2%, so the critic gives direction, not just movement (C withdrew the "anti-stasis" reading). The budget qualifier is in the abstract, Sec. 1, 4.1 and 5; the one unqualified sentence is the Sec. 3.3 parenthetical, and it must be fixed. Necessity is not shown: no longer training and no action guidance, and the paper should say plainly that if either closed the gap the critic would be an efficiency gain. The No Critic FLIP figure would be the best existing evidence. But all three reviewers read rising backward-family FLIP with falling GT agreement in it, which the brief left out, and its provenance is unconfirmed. It goes in only after the authors verify it (see "Left for the authors").

**D2. The contribution is narrower than "label-free control". Split.**
Defence wins that the setting excludes estimated camera trajectories, so Yume, GEM, CameraCtrl and MotionCtrl do not already meet the claim as stated, and that the broad final sentence of Sec. 5 must go. Reviewer A wins that the ablation holds the representation fixed and varies only supervision. So the evidence supports "supervising rendered motion, measured by a frozen readout, yields control at equal compute", not "a shared conditioning/measurement space is the mechanism". B and C are also right that CoTracker-PCA is itself an off-the-shelf motion estimator. "No camera trajectories" is a choice of setting, and calling it calibration-free is accurate; calling it free of estimation is not.

**D3. Same-data runs cannot falsify a sufficiency claim. Defence wins on correctness, telemetry and LAM; reviewers win on pose as significance.**
No alternative run can falsify "PCA coordinates suffice", and all three reviewers accept this. Telemetry is withdrawn by A, B and C (lag 0.4-1.0 s, about 12% missing, yaw AUC 0.901 vs 0.980), and B withdraws the probe-grounded LAM as bringing labels into the setting. Pose is different. A pose-conditioned run is coherent, cheap, and the only way to say what the PCA interface buys, so its absence is a real significance limit and must be stated as one. The v15 precedent is persuasive only where the v19 reviewers independently agreed (telemetry, LAM).

**D4. "PCA critic, pose conditioning" is incoherent under Eq. 9. Reviewer A wins; this is a factual error in the brief.**
In Eq. 9 the critic is conditioned on y and regressed onto y, and y is the PCA code of the real training chunk. The generator's conditioning input reaches the loss only through the rendered latent. A pose-conditioned generator could therefore be trained with the identical critic, readout and target, and no pose-to-PCA map is needed. The r = 0.08 throttle-magnitude correlation is irrelevant to that design. B and C accepted D4 without checking it; that does not make it right. Consequences for the paper: it must not claim a pose-conditioned model could not use the critic; it must say the same critic could supervise one and that this is untested. The reliability argument (Pi3X fails on some generated video, tracking never does) is an argument about the critic's readout, not the conditioning input, and it is design reasoning, not a measurement. Contribution 1's "which makes the critic below possible" overstates what the shared coordinates do and must be reworded.

**D5. Conclusions do not depend on the training readout. Defence wins on automatic circularity; reviewers win on human verification.**
Pi3X is never used in training and reads a different quantity. Table 7 leaves every Sec. 4.4 conclusion unchanged, and the paper reports where Pi3X moves numbers against the authors. A downgrades W3 to moderate and C accepts. But two of three readouts measure the same image motion, the criterion is sign-only with no magnitude floor, and no person has judged direction on a generated rollout. This is the single item all three reviewers name as most likely to change their score, and it needs only annotation. It cannot be done in this pass, so the paper must carry it as a limitation in Sec. 5, not only in Sec. 4.1.

**D6. Quality instruments carry no central claim. Defence wins on the instruments' role; reviewers win on three specific gaps and on paired fidelity.**
Control, reversal, composition, the no-op and the critic effect use none of the five instruments, and the joint pass rate supports only a hedged non-ranking statement; all three reviewers accept this and downgrade. Disclosure is not remedy, though, for three things. (1) The deployed HF variant has the lowest AUC of the three HF variants (0.68 vs 0.78, 0.85) with no stated reason. (2) HY-World 1.5 sits in the frozen panel uncited and unexplained. (3) There is no sensitivity or specificity at the deployed thresholds. The paper can explain (1) and (2) now; the rescoring analyses are for the authors. On fidelity: Fig. 9 is a good argument that agreement with real continuations under observed commands is not a control test, but no reviewer asked for it as one. They asked for it as a test of simulator accuracy, which a paper titled "World Models" invites. The Sec. 4.2 opening sentence is too broad and must be narrowed, and the absence stated.

**D7. Items already in the paper. Mostly defence.**
The telemetry lag, the "<1% (about 6% after oversampling)" parenthetical, the abstract's budget qualifier and the moving-only split are all in v19, and A, B and C withdrew the corresponding points. Two misattributions go to the reviewers. B's W4 was that the sign-only criterion is weak, not that it was hidden. C's Q7 asked about longer training, CFG and per-command chance, not Pi3X coverage. A's W7 stands as minor: No AdaLN shows oversampling is not sufficient, not that it is unnecessary.

## Reviewer weaknesses still standing

- **Generality and title (A W5, B W6). Reviewers win.** One rover, one camera, two planar DoF, one backbone. The conclusion's "This approach can exploit the scale and diversity of real-world footage" is unsupported and must go. "Recovering Underlying Egomotion Bases" in the title reads as general. Proposed title (author's decision): "Action Forcing: Training Controllable World Models on Unlabelled Rover Video by Recovering Planar Egomotion Bases". Because "Action Forcing" names the evaluation protocol in the paper and echoes Diffusion/Self Forcing (B W9, C), the authors may prefer to drop it from the title, e.g. "Controllable Rover World Models from Unlabelled Video via Recovered Planar Egomotion Bases".
- **Paired fidelity (A W4, B W3, C W3). Reviewers win; limitation.** Inference only, but outside this pass.
- **Human direction check (A W3, B W4, C W3). Reviewers win; limitation.** See D5.
- **Single seeds (A W6, C W6). Split.** The headline gap is far beyond plausible seed variance (C's own words). The ablation quality swings (pca2 geometry 40.0 vs 15.8, Batch16 joint 22.1) are not interpretable from one run each. Table 3 must say its differences are indicative, as Sec. 4.1 already does for control.
- **Reverse magnitude and oversampling (A W7, B W9). Reviewers win, minor.** Stated in Sec. 4.1 and 5. A magnitude-aware control rate needs CPU rescoring that is not in the record, so it is left for the authors.
- **Graded response (A W8, C W7). Reviewers win partly.** The abstract and contribution 3 must say "in readout units". The Fig. 2 caption must say it pools evaluations from the final 1,000 training steps and that its two branches use different contexts. Per-axis slopes with CIs are for the authors.
- **Split policy (A W9, C W8). Reviewers win on disclosure.** The paper can say that contexts come from distinct held-out rides, that turn calibration used four evaluation contexts, and that there is no held-out-city result. Whether held-out rides share cities with training is not in the record, so the authors must state it.
- **Usefulness for control (B W2). Defence wins on scope, reviewers on significance.** The claim is command following; no planning or policy use is already stated. Moderate, stays a limitation.
- **Related work and novelty (A Sec. 5, B W8). Reviewers win.** CameraCtrl v1, MotionCtrl and MBRA (same dataset) are in the .bib and must be cited. DRaFT, AlignProp and VADER (differentiable-reward fine-tuning, the critic's nearest relatives), SfMLearner, CityWalker, Nikulin et al. 2025, PPGeo, ACO and AVDC are not in the .bib, so they are left for the authors.
- **Instruments in-sample, peer panels, motion confound (C W1, W2, W4). Defence on role, reviewers on remedy.** Explain the HF choice and HY-World now. Leave-candidate-out HF, relocation against real frames only, leave-one-instrument-out, sensitivity/specificity and per-model realised motion are CPU analyses for the authors. Add the clause that forward speed is not matched.
- **Equal GPU-hours with and without critic (B Q6).** Unexplained. Running decoder, tracker and critic at each step should cost something, and 862 vs 857 invites the question whether No Critic still ran them with lambda = 0. The authors must explain it.
- **Table 2 order (C).** Declined: Default first and a caption saying "not a ranking" is adequate. Peer-relative columns get a mark instead.

## Changes the paper must make (this pass)

1. Sec. 2 pose paragraph: correct the D4 point (same critic could supervise a pose-conditioned generator; untested; what PCA buys over pose as conditioning is unmeasured). State the reliability point as design reasoning about the critic's readout, name the models behind the 130, note our variants were fully readable. Cite CameraCtrl/MotionCtrl and MBRA.
2. Contribution 1: replace "which makes the critic below possible" with a statement that the pipeline also measures rendered motion, which the critic needs.
3. Sec. 3.3: budget qualifier on the parenthetical; write Eq. 9 as the two explicit MSE terms (as App. E); state that training uses observed commands only; unify notation y = (g_0..g_7).
4. Sec. 4.1: equal compute and the efficiency-gain sentence.
5. Sec. 4.2: narrow the full-reference sentence; state paired fidelity is not reported.
6. Tables 2 and 3: mark Reloc. and HF as peer-relative; Table 2 notes that our models are trained towards the control readout, not the quality tests; Table 3 says single runs, indicative.
7. Abstract and contribution 3: "in readout units". Fig. 2 caption: pooled final-1,000-step evaluations, different contexts per branch.
8. Sec. 4 Comparisons: forward speed not matched.
9. Sec. 5: drop the "scale and diversity" claim; narrow the last line to the evidence; add limitations below.
10. Appendix: Pi3X coverage note and non-comparability of pose rates (B); calibration contexts are evaluation contexts (F.2); HY-World cited and its presence explained (H); why the family-balanced HF is deployed despite lower AUC (I.5); remove ranking language and mark the training-data hypothesis as untested (J); App. E points to the explicit Eq. 9.

## Limitations the paper must carry (cannot be answered without new work)

- No human has judged command direction on generated rollouts; control on generated video rests on automatic readouts, two of which measure image motion, under a sign-only criterion with no magnitude floor.
- No prediction fidelity against real continuations under observed commands (simulator accuracy untested).
- No pose-conditioned (or other same-data) alternative, though the same critic would apply; what the PCA interface buys over pose is unmeasured.
- Critic necessity beyond the 5,000-step budget untested (no longer training, no action guidance).
- One seed per configuration; ablation quality differences indicative.
- Reverse oversampling not ablated; reverse response weaker than forward.
- One rover dataset, one backbone, planar 2-DoF, 6 s horizon, no held-out-city result, no downstream planning or policy use.

## Left for the authors (not done; numbers not in the record)

- Human direction study on existing rollouts (all three reviewers' main remaining request; A and C say it moves them to 4).
- No Critic FLIP figure: confirm it is from logs/v14e_nocritic. If it goes in, show all eight panels (it matches Fig. 8, not Fig. 7). Describe it as: FLIP flat and negative from step 1,000 to 5,000 on forward, forward-right, right and forward-left; on backward-source rides FLIP rises toward or above zero late in training while GT agreement falls, consistent with a growing forward bias rather than command following; left oscillates.
- Action-guidance sampling from the existing No Critic checkpoint (generation only); paired fidelity under observed commands (inference only).
- CPU rescoring: leave-candidate-out HF; relocation against real frames only and without HY-World; leave-one-instrument-out joint pass; near-static as a separate category; sensitivity/specificity at deployed thresholds with AUC CIs; conjuration F1 CI; magnitude-aware control rate; per-axis slopes with CIs on the 240-rollout set; per-model median realised motion next to Table 2; Pi3X yaw per command; No Critic pass-among-moving by command; PCA basis refit on city subsets.
- Facts to state: city/GPS overlap between training and held-out rides; how the earlier throttle coordinate used for reverse-window selection differs from the final one; why Default and No Critic cost the same GPU-h; whether L_act is restricted in tau; critic-vs-teacher gap over training (A Q7).
- Pi3X coverage on real windows (the brief's 1,044/1,044 is computed, not canonical); Pi3X vs CoTracker cost.
- Citations not in the .bib: DRaFT, AlignProp, VADER (position the critic as a learned latent surrogate of a non-differentiable reward and say what guards against reward hacking), SfMLearner, CityWalker, Nikulin et al. 2025, PPGeo, ACO, AVDC, UniSim.
- Figure legibility: Figs. 2, 6, 16, 31.
- Faces in Figs. 23 and 27 vs the Impact Statement.
- Note: Sec. 2 says latent-action codes "cannot supply the critic target". An inverse-dynamics encoder applied to generated video does give a readout, so "are not signed, ordered measurements" is the defensible form. No reviewer contested it, so I left it.

## Pass 2 addendum (new evidence from the authors)

- **No Critic training curves.** The launch scripts now establish provenance: the figure comes from the same run whose step-5,000 checkpoint was scored (no weight checksum, so the paper says "the same run" and no more). This settles D1's open item in the defence's favour on the common motions. FLIP stays negative after about step 1,000 on the forward, forward-right, right and forward-left panels while GT stays positive. The figure goes in with all eight panels, described as they are. The coordinator's suggested wording ("in the five common directions FLIP stays negative throughout") is wrong for Left (20 min), which swings to strongly positive and ends positive, so the caption groups Left with the noisy rare motions. On Backward, FLIP rises while GT falls (forward drift). On Backward-Right, both end positive, which could be early learning on that ride. The caption says so and points to the step-5,000 benchmark (70-97% failure on every command). Necessity beyond the budget remains untested.
- **Quality-instrument robustness (C W1/W2/W4).** The HF leave-self-out and drop-one analyses resolve C's "cheap HF fix" and leave-one-instrument-out requests. The conclusions are unchanged: Default is indistinguishable from minWM and Matrix-Game 3.0, and the six others are significantly below. The one exception is that dropping relocation makes Default significantly ahead of Matrix-Game 3.0, and the paper reports it. C W2 is now minor. Relocation against real frames only, relocation without HY-World, and sensitivity/specificity at the deployed thresholds remain undone.
- **Human direction check (D5).** I accept the author's framing as an accurate chain of evidence. Human labels validate all three readouts on real footage; flow and pose are never trained against; and on generated video they agree with PCA within one point for Default and within 2.5 points for No Critic. The coordinator's "about one point for Default and No Critic" overstates No Critic, so the paper gives the numbers. The paper keeps the honest core: direction on generated video is judged by readouts, not by people. I do not change the ruling: the reviewers' request stands as unmet, but the paper now states the evidence rather than a bare gap.
