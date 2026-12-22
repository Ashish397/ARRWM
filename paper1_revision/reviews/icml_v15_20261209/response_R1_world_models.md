# Reviewer R1 — Response to the author's reply on W1 (same-data comparison of action sources)

I am answering the substance of the reply. On two of the three parts of W1, the authors are right and I withdraw them. On the third part (pose), I hold a narrower version of the request.

## 1. Telemetry-trained comparison

**I withdraw this as a required comparison.**

The paper frames its question explicitly: "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels" (p. 2, l. ~104-106). Sec. 4.4 says the cross-model table "gives context for our label-free model rather than ranking forms of action supervision" (p. 7). Under that framing, a telemetry-trained model is not a competitor. It is a reference point for a setting the method does not target, and I gave this framing too little weight in my review.

A telemetry run would tell me one thing the paper does not: how much control and quality is lost by going label-free on this data. That number is interesting, but it is not needed to support any claim the paper makes. Telemetry is also not a clean upper bound here. App. B (p. 15, l. 796-805) reports that recorded commands lag realised motion by 0.4-1.0 s and are missing for about 12% of driving time.

The paper already contains the evidence that answers the underlying worry, which is whether the recovered labels are good enough to train on (Table 5, p. 14):
- **Throttle direction against blinded human labels:** PCA AUC 0.996, telemetry AUC 0.996.
- **Yaw direction against blinded human labels:** PCA AUC 0.980, telemetry AUC 0.901.
- **Caveat:** for throttle, signed correlation with humans favours telemetry (r 0.83 vs. 0.73).

## 2. Latent-action-model comparison

**I withdraw this as a required comparison as well**, but not on complexity grounds alone. A more complex method that worked much better would still be worth comparing against. The stronger reason is that a latent-action model does not fit the paper's pipeline:
- Its codes have to be grounded to commands after training. In a truly label-free setting that requires labels or manual inspection.
- It gives no readout of the motion a generated video actually realises, so the paper's critic cannot be built on it.

A like-for-like latent-action comparison is therefore ill-defined in this setting. The paper also does not claim to beat latent-action models. Contribution 1 says the representation is obtained "without ... a learned latent-action model", which is a property, not a performance claim.

## 3. What the paper should say, using evidence it already has, so the question does not arise

Three short additions would have prevented me from asking:

- **Sec. 2, "Actions recovered from video" (p. 3, l. 117-134).** Add one or two sentences on why recorded labels and latent-action models are not comparators:
  - recorded labels fall outside the setting;
  - latent-action codes need grounding and provide no realised-motion readout, so the critic cannot use them;
  - the claim is existence plus a measurable interface, not superiority over either.
  The current text ("requires training a separate action model and grounding its codes") gestures at this but does not draw the conclusion.
- **Sec. 4.1, "Independent checks of the readout" (p. 5, l. ~263-274).** Add one sentence with the Table 5 comparison against telemetry. The recovered labels agree with blinded human direction judgements at least as well as the rover's own telemetry (throttle 0.996 vs. 0.996; yaw 0.980 vs. 0.901), and telemetry lags motion and has gaps (App. B). This substitutes for a telemetry-trained run as evidence of label quality.
- **Contributions list and Sec. 5.** Make sure nothing reads as a superiority claim over labelled or latent-action training. The current wording is close to fine.

## 4. Pose: is the current treatment sufficient?

**Not yet, though the gap is smaller than my original W1 implied.** The paper handles pose in three ways:
- It argues in Sec. 2 (p. 3, l. 136-157) that it recovers only the needed coordinates, without calibration, depth or trajectory reconstruction.
- It cites Pi3X failing on 127/1,920 *generated* baseline rollouts.
- It uses Pi3X as a cross-readout (Table 5, Table 7), and compares against Yume-1.5, a released model trained on MegaSaM poses.

What is missing:

- **The robustness argument is about the wrong data.** The pose failures are on generated rollouts, which bears on evaluation, not on training labels. On real footage, the paper's own Table 5 shows pose agrees with humans as well as PCA does (throttle 0.997 vs. 0.996; yaw 0.989 vs. 0.980). PCA vs. pose throttle AUC is 1.000. Fixes needed:
  - Report Pi3X's valid-pose rate on the *training* windows, especially the 632 mined reverse windows.
  - Otherwise, restrict the "pose breaks" sentence to evaluation.
- **"Without camera calibration" is not a differentiator against Pi3X.** As far as I understand, Pi3X is feed-forward and calibration-free; to verify. The concrete advantages left are compute cost and the 2D readout the critic distils. The paper should quantify cost per window, e.g. CoTracker+PCA vs. Pi3X throughput.
- **The critic does not depend on PCA.** It could distil a pose-derived (forward, yaw) readout just as well. The paper should say this explicitly. The defensible claim is that the PCA basis is a *sufficient and cheaper* action source, not a *better* one.
- **Yume-1.5 does not isolate the action source.** It differs in data, backbone and interface, so it is not a pose comparison.

**My position:**
- If the paper makes the three textual changes above, adds the training-footage pose validity rate and the cost comparison, and scopes the claim to "sufficient and cheaper", I do not need a pose-trained run.
- A pose-trained run (one run, about 860 GPU-h per Table 23) would be needed only if the paper keeps any implication that the PCA basis is preferable to pose *for training*.

## 5. Score after this exchange

**4 (weak accept), confidence 4.** This is up from 3.

W1 was the main reason for my score. On reflection, two-thirds of it (telemetry and latent-action models) asked for comparisons outside the setting the paper explicitly declares, and the paper's existing framing (p. 2; Sec. 4.4) already said so. What remains of W1 is a claim-scoping issue about pose, fixable with the evidence above. I now rate it minor-to-moderate rather than major.

W2 (shared training/evaluation readout, and the critic's cost in geometry and relocation, Table 4) and W3 (the "statistically indistinguishable" wording, and quality confounded with motion magnitude) still stand. They keep me at weak accept rather than higher:
- The W3 wording fix is trivial.
- Quality binned by realised motion can be computed from existing rollouts.
- Human direction labels on a sample of generated rollouts would address W2.

My score is not changing because of the tone of the reply. It is changing because the authors' point about the declared setting is correct for telemetry and latent-action models.

---

## Why I asked

### How the question formed while reading

I read the main text (pp. 1-8) in one pass, then the appendix, and wrote the weaknesses after finishing. Four places, in this order, shaped W1:

1. **p. 1, Introduction:** "Although FrodoBots also provides recorded commands and telemetry, we deliberately exclude them from training and use them only to validate the recovered motion representation."
   This is where the question started. The sentence tells the reader that labels *exist for this exact data*. My immediate thought was "then a labelled reference run is available at no data cost." This is a reflex about what is cheap to run, not about what the claims need. I did not stop to ask whether a labelled run would test any claim the paper makes.
2. **p. 2, Contribution 1:** "... without recorded actions or a learned latent-action model."
   Naming the two alternatives the method avoids read to me as positioning against them. I filed "latent-action model" as an implied competitor.
3. **p. 3, Sec. 2, "Actions recovered from video" and the Yume/GEM paragraph.**
   Latent-action models, VPT, and pose-based approaches (Yume, GEM) are each set up as alternative ways to recover actions. A section structured as "they do X; we instead do Y" invites the reader to expect X vs. Y on equal footing.
4. **p. 5, Sec. 4 "Comparisons":** "... the comparison evaluates controllability and quality under a shared protocol rather than isolating the effect of action supervision." App. L.3 repeats this: "this does not isolate the effect of action supervision."
   This is where the question became a weakness. I read the sentence as the authors admitting a gap, not as a statement of scope. Once a paper says "this does not isolate X", a reviewer's default is to ask for the run that does.

The abstract also contributed. Its last quantitative claim is a comparison: "statistically indistinguishable from those of the two highest-scoring released models". When the headline number is a comparison against models trained with labels, I read the paper as a comparative method paper. I then asked for the controlled version of that comparison.

### What I read but under-weighted

- **p. 2, l. ~104-106:** "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels."
  I read this sentence. It sits in the middle of a paragraph listing results, after the parity claim, so I took it as a hedge on the result rather than a statement of scope. It also mentions only recorded labels. It says nothing about latent-action models or pose, so it did not stop me from bundling all three into one request.
- **p. 7, Sec. 4.4:** "It gives context for our label-free model rather than ranking forms of action supervision."
  I read this too, and again treated it as a hedge. That was a mistake: together with the p. 2 sentence, it is a clear declaration of the setting.
- **App. B, Table 5 and l. 796-805.**
  These show that the recovered labels agree with blinded human judgements at least as well as telemetry does, and that telemetry is lagged and has gaps. I read this as validation of the readout and did not connect it to the telemetry question. It is the paper's answer to what a telemetry comparison would show about label quality.

Part of the cause was reviewer habit, not the paper. "Missing controlled baseline on the same data and backbone" is a template weakness I reach for in method papers. I applied it to three alternatives at once without checking each against the setting the paper declares. The pose part survives that check. The telemetry and latent-action parts do not.

### What the paper should change (no new experiments), ranked by how much each would have prevented the question

1. **Add a scope paragraph to the Introduction (p. 1), right after "We train directly on this difficult regime."** This would have stopped the question where it started. Suggested wording:
   > "Our question is one of existence: can usable egomotion control be learned when no action labels exist? Models trained on recorded labels fall outside this setting, and latent-action models produce codes that must be grounded with labels or inspection and cannot measure the motion a generated video realises. We therefore do not treat either as a baseline. The released world models in Section 4.4 indicate the level current controllable models reach under a shared protocol; they are not controlled comparisons of action sources."
   The existing p. 2 sentence ("We ask whether ... at all") should move here and be extended to cover latent-action models. In its current position, after the results, it reads as a hedge.
2. **Rewrite the telemetry sentence on p. 1 so that it answers the question it raises.** For example:
   > "FrodoBots happens to include telemetry; we treat it as unavailable and use it only as an external check (Appendix B), where the recovered coordinates agree with blinded human judgements at least as well as telemetry does (direction AUC 0.996 vs. 0.996 for throttle, 0.980 vs. 0.901 for yaw)."
   In its current form the sentence advertises a free labelled baseline. In this form it closes the issue.
3. **Reword the "Comparisons" sentence in Sec. 4 (p. 5) and the matching sentence in App. L.3.** Replace "rather than isolating the effect of action supervision" with something like:
   > "Isolating the action source would require action labels, which our setting assumes are absent; the released models instead serve as an external reference under one shared protocol."
   This states the same fact as a consequence of the setting, not as a missing experiment.
4. **Close the Sec. 2 "Actions recovered from video" paragraph (p. 3) with one sentence on why latent-action models are not comparators.** For example:
   > "Because latent-action codes are not measurements of realised motion, they cannot supply the critic target of Section 3.3; the recovered PCA coordinates can."
   This turns the latent-action contrast into a reason, not an implied contest.
5. **Reframe the abstract's closing comparison.** Lead with the existence result. Present the released-model numbers as a reference with the setting stated, e.g.:
   > "As an external reference, its joint pass rate (57.5%) lies in the range of the strongest released world models (58.3%, 54.2%; differences not significant), which are trained with action or pose supervision on other data."
   This removes the comparative headline that primes a reader to want a controlled comparison.
6. **Contribution 1 (p. 2).** Add a clause saying *why* avoiding latent-action models matters, not just *that* the method avoids them. For example: "... without recorded actions or a learned latent-action model; unlike latent-action codes, these coordinates are signed and measurable, which enables Contribution 2."

**What these changes would not prevent.** None of them would have stopped me asking about **estimated pose**. Pose is available without labels, so it is inside the declared setting, and the paper itself argues against it (Sec. 2, p. 3, l. 136-157). For that question, the changes listed in §4 of this response remain necessary:
- report the training-footage pose validity rate and a cost comparison;
- limit the "pose breaks" argument to generated-video evaluation;
- scope the claim to "sufficient and cheaper".
