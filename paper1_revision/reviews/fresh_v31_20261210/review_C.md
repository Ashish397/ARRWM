# Review C — "Action Forcing: A Latent Egomotion Critic Makes World Models Controllable from Unlabelled Video"

Reviewer expertise: evaluation methodology for generative video (metrics, human studies, statistics, benchmark design).

## 1. Summary

The paper fine-tunes a pretrained video DiT (Wan2.1-T2V-1.3B with LoRA) into an action-conditioned, autoregressive world model for a ground rover, using about 88 hours of FrodoBots video and no recorded actions, telemetry, calibration or camera trajectories in training. It has three parts:

- **Action space.** CoTracker tracks a 10×10 grid over 0.6 s chunks. PCA over the stacked displacements gives eight components. The first two, throttle (58.2% of variance) and yaw (20.2%), are tanh-squashed and used as the 2-D conditioning signal (Sec. 3.2, Fig. 1, App. A/D). App. B validates them against telemetry and human labels on real footage.
- **Latent egomotion critic** (Sec. 3.3). A frozen pipeline (decode, track, project) reads the motion of the one-step clean estimate the generator produces during training. A 3D-CNN critic learns online to predict that reading from the latent. The generator is then trained through the frozen critic towards the PCA code of the real chunk (Eqs. 6–10). Neither the decoder nor the tracker is backpropagated through, and the critic adds no inference cost.
- **Evaluation by "action forcing."** Each of 32 low-egomotion, held-out contexts (29 of the 30 scored contexts come from unseen cities) is continued for six seconds under eight constant compass commands and one no-op. Control is a sign test under the training readout plus near-stasis detection. It is cross-checked with Farneback flow, Pi3X camera pose and a blinded human study. Quality is measured with five targeted failure instruments (style shift, geometric corruption, relocation, conjuration, high-frequency degradation), each validated against human labels. These combine into a joint pass rate.

The central result is an equal-compute ablation: switch off only the critic's gradient into the generator (No Critic, λ_act = 0, same teacher and critic still running; Table 28). Control failure then rises from 1.2% to 85.8% (Table 2), and pose-measured sign-correct control falls from 97.9% to 16.2% (Table 10). Most No Critic rollouts are near-static (165/240, Table 19). The paper also compares against eight released world models under authored command mappings (App. F.2). On the joint pass rate it is statistically indistinguishable from minWM and Matrix-Game 3.0 and above the other six (Sec. 4.4, App. L.3).

## 2. Strengths and Weaknesses

### Strengths

1. **The key causal ablation is clean and well controlled.** No Critic runs the same decoder-tracker teacher and trains the same critic at every step. Only the gradient into the generator is removed, and the measured cost is 857 vs 862 GPU-h (Table 28, Sec. 4.1). Both models share one fixed noise sequence per block and the same contexts (Sec. 4). This is the right design to isolate the critic from compute, data and oversampling. The effect is very large: 85.8% vs 1.2% failure (Table 2), and the human-judged difference is +57.9 points [43.0, 71.5] (Table 8, App. B). It is very unlikely to be a seed or noise artefact.

2. **Independent instruments guard against Goodharting the training readout.** The generator is trained towards the CoTracker–PCA readout, so the authors re-score with two readouts it never trains against: Farneback flow (an image-motion measure) and Pi3X pose (a geometric measure). All three agree within about one point for Default (Table 10). Every cross-model conclusion survives replacing the control verdict with Pi3X (Table 11). Pose rollouts that cannot be read are handled explicitly as Fail, Excl. or Unread. This is good practice and is often missing in world-model papers.

3. **The blinded human study is carefully run.** Annotators are non-authors, blind to model and command, and pass a screening set at 94.3–97.1% accuracy. Re-judged rollouts give κ = 0.84, and Wilson intervals are reported (App. B, Table 8). The human pass rule mirrors the readout's sign rule. The near-static detector is calibrated against people's "not moving" judgements (AUC 0.967, App. B). Disagreements between people and the readout are examined case by case, not hidden behind the aggregate κ = 0.00 for Default.

4. **The readout is validated on real footage before it is used to score models.** App. B / Table 6 reports direction AUCs ≥ 0.96 against telemetry and humans on 5,588 windows. Fig. 2 shows monotone relations to wheel speed and gyro rate, Table 7 reports inter-annotator agreement, and the authors frankly discuss telemetry lag and gaps.

5. **The statistical reporting is honest.** The authors bootstrap over contexts, keeping commands paired (App. L.3). They state that the joint pass rate does not separate them from minWM (−0.8 [−15.4, +13.8]) or Matrix-Game 3.0. They report threshold sensitivity over 21 settings, leave-one-test-out results (Table 30), and leave-own-entry-out for the peer-referenced HF score (Table 29). They also say explicitly that intervals ignore seed variance and instrument error (Sec. 4.2, L.3) and that ablations are single runs (Table 5 caption).

6. **The benchmark design avoids a common confound.** Low-egomotion contexts mean any motion is attributable to the command. A fixed noise seed makes the command the only varying input within a context. Held-out cities test generalisation. The no-op uses a calibrated null command a_null rather than a raw zero (Eq. 5, App. F.2). The paper also explains why paired metrics like FVD do not apply to counterfactual continuations (Sec. 4.2, App. H).

### Weaknesses

**W1 (major): The headline control numbers rest on a sign-only criterion that is lenient exactly where the model is weakest, compositional commands.**
- The pass criterion scores only the sign of each commanded axis (Sec. 4.1).
- Under Pi3X, Default's diagonals turn much less than its pure turns: 17.7° and 18.1° on the left diagonals vs 52.8° for a pure left turn (Table 1). People pass only 10 of 36 Default diagonals (Table 8).
- Human pass rates are therefore indistinguishable across Default, minWM and Yume-1.5 (63.4 / 64.0 / 66.0, Table 3). The readout's 98.8% for Default comes entirely from the readout passing diagonals that people fail, which is why κ = 0.00 (Table 8).
- The authors explain this well: tanh squashing compresses large values (App. B, p. 16), and small turns during travel are hard to see on real footage too (Table 9). But this shows that the training readout, after squashing, is a weak measure of composition magnitude.
- The left/right asymmetry (pose turn ratio 0.34 left vs 0.69 right) is a real defect in the model. The null-command offset does not explain it (App. B).
- The abstract and the contributions list ("combines throttle with steering", "turning that grows with the commanded turn") are therefore stronger than the evidence for left-turning composition.
- A magnitude-aware criterion would make the control claim more informative. One option is pose-measured turn relative to the model's own pure turn, as in Table 1, reported for all models.

**W2 (major): The held-out benchmark does not directly test "copying the context."**
- All 32 benchmark contexts are selected for low egomotion (App. F.1). In this benchmark, No Critic's failure therefore shows up as staying still (165/240 near-static, Table 19), not as continuing an opposing motion.
- The evidence that No Critic follows the context *against* a command comes from training-time GT/FLIP curves (Fig. 9, App. G.1) and from response curves on held-out windows (F.3).
- The benchmark itself only shows that No Critic does not start moving from rest, though "When No Critic does move it rarely follows the command" (45.3% of 75, Sec. 4.1) helps.
- The thesis in the title and abstract ("switch off the critic … and the model copies its context") would be much better supported by a held-out moving-context benchmark: commands opposing the observed motion, scored with the same three readouts and some human verdicts.

**W3 (major for the cross-model claim, minor for the main claim): The quality instruments and the joint pass rate have limited validity.**
- Agreement with humans is moderate: AUC 0.68–0.78, and conjuration F1 0.89 on an enriched set (Table 18). The positive counts are small (13–36). Overall flagged-vs-human agreement is κ = 0.40 (Sec. 4.2).
- Instruments were chosen among alternatives on the same labelled sets (Tables 21–25), so the reported AUCs are optimistic (winner's curse). The paper acknowledges these are in-sample (p. 7) but gives no held-out validation.
- The HF instrument's AUC fell from 0.85 to 0.68 when the reference was changed to the family-balanced panel (Table 25). This suggests the deployed version is a weaker measure than the original.
- Two instruments, HF and relocation, are peer-referenced. Their values depend on which models are in the panel (App. H), so the joint pass rate is not an absolute benchmark score. Adding or removing baselines could shift every model's rate.
- The paper does not say who labelled the quality validation sets, whether labellers were blinded, or which models make up the 100-rollout subset.
- Models are scored at native resolutions from 640×352 to 1280×704 (Table 12). Relocation resizes to 640×352 (H.4) and the VLM probe to 640×352 (H.2). For Laplacian-variance HF (H.6) the paper does not state that frames are resized, and Laplacian variance depends strongly on resolution and resampling. The App. F.1 rescoring at 832×480 covers control only.
- Because the paper itself says Table 4 is "not a ranking" and the baselines are out of domain, the abstract's "places it above the other six" is a stronger reading than the design supports.

**W4 (minor to moderate): Replication and variance are limited.**
- Every model is a single seed (App. L.2), and each context-command pair uses one fixed noise sequence (F.1). Neither training-seed nor sampling variance is estimated.
- This does not threaten the Default vs No Critic conclusion. It does mean the conclusions about batch size, number of supervised PCA components and AdaLN vs tokens (G.2–G.4, Figs. 12–14) are anecdotal. The paper mostly labels them "indicative", but App. G.3 still makes directional claims ("delays convergence", "weakens").

**W5 (minor): There is some leakage in baseline calibration.**
- Turn-matching increments for WorldCam, Astra and Matrix-Game 3.0 were chosen on four contexts (1, 7, 16, 23) that are also evaluation contexts (App. F.2).
- Baselines are run through authored command mappings, including authored backward and no-op extensions (F.2). Failures of these out-of-domain baselines on FrodoBots therefore mix model limits with interface choices. The paper says this, but it weakens any comparative reading of Tables 2 and 4.

**W6 (minor): The human evaluation covers direction only.**
- No human judgement is made of overall rollout quality or realism, for example a 2AFC preference against baselines or against No Critic.
- The joint pass rate is never validated against a human "would you accept this rollout" judgement. The 74% "at least one flagged failure agrees" figure (Sec. 4.2) speaks to precision, not to the joint metric's ranking validity.

**W7 (minor, presentation): The writing is very dense and hard to parse on first reading.**
- The abstract packs many numbers and in-house terms ("action forcing", "readout", "near-static", "peer-relative") into short sentences. Key definitions sit in appendices H, L and F.
- Similar numbers appear under different readouts in different places (98.8/14.2 PCA vs 97.9/16.2 pose), which takes effort to reconcile.
- Tables 2/3/4/10/11 are consistent with each other. I checked the human pass counts in Table 8 and the joint rates against the per-rollout counts in Figure 31 (e.g. 138/240 = 57.5%, 140/240 = 58.3%).

**Originality and significance.** The idea of supervising rendered motion through a learned latent critic, rather than backpropagating through a decoder (as in ControlNet++ and reward fine-tuning), is a sensible and novel combination. So is pairing it with a signed, label-free PCA action space. Each ingredient has precedents (low-dimensional flow subspaces, Roberts et al. 2009; reward feedback; latent reward models), and the scope is narrow: one rover dataset, two planar axes, six-second horizons (Sec. 5). Still, showing that a critic at equal compute is the difference between control and copying is a useful and portable finding for the world-model community. The evaluation suite is a contribution in its own right.

## 3. Ratings

- **Soundness: 3 (good).** The core claim is well supported by a controlled ablation and independent readouts. Composition magnitude, moving-context counterfactuals and quality-instrument validity are weaker (W1–W3).
- **Presentation: 3 (good).** The paper is thorough and its caveats are honest, but it is dense and appendix-dependent (W7).
- **Significance: 3 (good).**
- **Originality: 3 (good).**

## 4. Key Questions for Authors

1. **Composition magnitude.** Can you report a magnitude-aware control score for all models? For example, the Pi3X turn on each diagonal divided by that model's own pure-turn median, plus forward travel on diagonals, with context-bootstrap CIs.
   - If Default's left-diagonal deficit is unique to it, the composition claims in the abstract and contributions should be narrowed.
   - If baselines are similar or worse, this becomes a strength of the paper.
   - What causes the left/right asymmetry?

2. **Moving-context counterfactuals at test time.** Can you add a held-out benchmark that starts from contexts with sustained forward or turning motion and commands the opposite? It should be scored by all three readouts plus a small blinded human subset, for Default vs No Critic.
   - A clear Default win would directly substantiate the "copies its context" thesis and raise my soundness assessment.
   - If No Critic fails mainly by stasis there too, the mechanism claim should be restated.

3. **Validity of the quality instruments.**
   - (a) Who produced the human labels in Tables 18 and 21–25? Were they blind to model? Which models make up the 100-rollout subset?
   - (b) Were instrument choices and thresholds selected on the same sets on which the AUCs are reported? Is there any held-out check?
   - (c) Is the Laplacian-variance HF score computed after resizing to a common resolution? If not, please rescore at a common resolution.
   - Answers showing resolution-normalised, held-out validity would make the cross-model joint-pass comparison credible. Otherwise I would discount Table 4 entirely and rely only on the ablation.

4. **Variance.** Can you report at least one additional training seed for Default and No Critic, and several noise seeds per context-command pair, for the control and joint metrics? I expect the main gap to survive. This mainly determines how much weight the ablation conclusions in G.2–G.4 and Table 5 can bear.

5. **Calibration leakage.** Do the cross-model conclusions change if the four turn-calibration contexts (1, 7, 16, 23) are excluded from scoring? A "no change" answer would close this concern.

## 5. Limitations

Mostly adequately discussed (Sec. 5, Impact Statement). Suggestions:

- State explicitly in the main text that human evaluation covers motion direction only, not quality.
- State that the primary control criterion is sign-only, and that the training readout under-measures diagonal turn magnitude.
- Note that peer-referenced instruments make the joint pass rate depend on the panel.
- On societal impact, the statement is reasonable. Manual exclusion of face-containing windows is a good practice worth keeping.

## 6. Overall Recommendation

**4 — Weak accept.**

## 7. Confidence

**4** — confident but not absolutely certain.

## 8. Ethical concerns

None requiring flagging. The training data is public CC BY-SA street footage. The authors report excluding windows with identifiable faces from all displayed material.

## 9. Three main reasons for the recommendation

1. **A well-controlled, large effect.** At equal compute, with the teacher and critic still running, removing only the critic's gradient raises control failure from 1.2% to 85.8%. Flow, camera pose and blinded humans, none of which are used in training, confirm it (Tables 2, 8, 10, 28).
2. **Unusually rigorous and transparent evaluation.** The readout is validated on real footage, the human study is blinded, the bootstrap is over contexts, and the sensitivity and leave-out analyses are thorough. The authors honestly report that the joint metric does not separate them from the strongest baselines (App. B, L.3; Tables 29–30).
3. **Impact is limited by evaluation gaps.**
   - Sign-only scoring hides weak left-diagonal composition: people pass 10/36 diagonals, and left diagonals turn about a third as far as a pure turn (Table 1).
   - The test benchmark uses only still contexts, so "copying" is not tested directly.
   - The quality instruments are moderately valid, selected in-sample and peer-relative.
   - The setting is one domain with a single seed.
