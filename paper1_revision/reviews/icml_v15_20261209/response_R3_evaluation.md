# Reviewer R3: response to the author's reply on W5 (no same-data comparison)

I have set aside the tone and replied only to the argument. On the main point the author is largely right, and below I say where. On pose I am only partly satisfied. My overall score does not change. The reason is that it never rested on W5.

---

## 1. The telemetry-trained comparison

**I withdraw it as a weakness.** The paper makes an existence claim, and says so plainly:

- p.2, l.103-105: "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels."
- Sec. 4 "Comparisons", l.226-230: the comparison "evaluates controllability and quality under a shared protocol rather than isolating the effect of action supervision."
- Sec. 4.4, l.375-377: the comparison "gives context for our label-free model rather than ranking forms of action supervision."

A telemetry-conditioned model answers a different question: how much is lost relative to labels. Asking for it holds the paper to a claim it does not make, and I should not have labelled it "major".

Telemetry would not even be a clean upper bound. App. B (l.796-803) documents why:

- recorded commands lag the realised motion by 0.4-1.0 s;
- commands are missing for about 12% of driving time;
- the gyro samples only intermittently.

A telemetry-trained model would therefore be a different, noisier label source, not an oracle.

What a telemetry model would add is context, not a test of the claim. It would show how much of the 42.5-point gap between control (98.8%) and joint pass (57.5%) comes from the backbone, LoRA, data and 5k-step budget rather than from the label-free action signal. That would be nice to know, but it is not needed for an existence claim. I move it to "optional; does not affect my score". I am not asking for a new dataset.

## 2. The latent-action-model comparison

**I also withdraw it as a requirement.** The paper does not claim to beat latent action models empirically. Its arguments against them in Sec. 2 (l.118-134) and App. A (l.676-681) are about design:

- a latent action model's codes must be trained, and then grounded to commands;
- latent codes carry no intrinsic sign, magnitude or inverse;
- latent codes cannot double as a measurement of realised motion, which the critic needs.

The author's point about complexity is correct in the sense that matters here. A latent action model needs its own model trained, plus a grounding step. This method only uses a frozen pretrained tracker and PCA.

A latent-action comparison would matter only if the paper claimed that its action space is a better label-free choice than learned latent actions. It does not claim that, so the comparison is out of scope.

## 3. What the paper should say, with no new training, so the question does not arise

Most of the needed text is already in the paper, in the places quoted above. I under-weighted it. The question still arose because the strongest comparative sentence carries no scope qualifier, and because the reader cannot see that the evaluation is in-domain for one side only. Three edits would settle it:

1. **Abstract, the "statistically indistinguishable from the two highest-scoring released models" sentence.** Attach the scope there, for example: "released models trained on different data and domains; this places our label-free model in context and does not compare forms of action supervision." The headline is where readers form the comparative reading, so the qualifier needs to sit in that sentence.

2. **Sec. 4 "Comparisons" paragraph (p.5, l.226-230) and Sec. 4.4.** Add one sentence saying the evaluation contexts are held-out FrodoBots rides, so our model is scored in-domain and the baselines out-of-domain. Style, HF and relocation in particular reward staying close to the rover's appearance. That sentence would turn W5 from "missing control" into "disclosed confound", which is all an existence paper needs. It also answers my remaining reading of Table 3.

3. **Sec. 2 or Sec. 5, one sentence.** State that the recorded telemetry is used only for validation and, per App. B l.796-803, is lagged and incomplete. It is therefore not a clean label-supervised reference. This pre-empts the telemetry question directly.

With these three edits I would not raise the telemetry or latent-action question.

## 4. Pose

My review had two pose points, and I take them separately.

**(a) An estimated-pose-conditioned alternative (W5, item 2).** The paper argues against it in Sec. 2 (l.136-151): pose estimation "breaks on some videos", with Pi3X giving no valid pose for 127 of 1,920 baseline rollouts. I am not fully satisfied, because that evidence comes from the wrong population. It counts failures on generated baseline video, while the relevant question is whether pose labels could be obtained on real training footage. On real footage the paper's own Table 5 shows that Pi3X works well:

- pose vs human direction AUC is 0.997 for throttle and 0.989 for yaw;
- pose vs PCA direction AUC is 1.000 for throttle and 0.951 for yaw.

As it stands, the paper's evidence slightly undercuts its own argument. What is missing, and needs no new training:

- Pi3X coverage on the real windows already processed for Table 5 and Fig. 4. That is the fraction of windows with no valid pose, and how often lens contamination or low texture causes failure.
- A rough cost comparison of Pi3X against CoTracker over the 88-hour corpus.
- One sentence noting that monocular pose has no metric scale, so pose-derived throttle would itself need normalisation.

If pose coverage on real FrodoBots footage is high, the honest framing is different. The paper should say that pose conditioning is a viable alternative, and that this paper's contribution is that the PCA coordinates condition the generator and measure its output in the same space, which the critic exploits. That is a defensible position. "Pose fails" is not, on the current evidence.

**(b) Pi3X as an independent control readout (W1, Q2).** This is the point I care about more. It also needs no new training, only rescoring of existing rollouts. Table 7 reports Pi3X direction pass rates, but:

- Pi3X raises the pass rate for 6 of 8 baselines and lowers it slightly for Default, and the paper's text (p.15, l.821-822) does not engage with that pattern;
- the joint pass rate is never recomputed with Pi3X as the control criterion;
- the paper does not bound the joint pass for missing poses, counting them as failures in one version and excluding them in the other;
- No Critic is missing from Table 7.

Until those are reported, I do not consider the readout-circularity concern addressed.

## 5. Score

**Score stays 3 (weak reject). Confidence stays 4.**

Withdrawing W5 removes a weakness I had mislabelled as major. It was not, however, one of the reasons for my score: my justification and my "+1 point" condition both rested on W1, W2 and W4.

- **W1:** the control metric is the training target, with no human check on generated video.
- **W2:** the quality checks are authored, selected in-sample on small label sets, and only moderately valid.
- **W4:** "statistically indistinguishable" is over-read from a ±15-point interval.

None of these is touched by this exchange.

The path to 4 is unchanged:

- a blinded human evaluation of command following and pass/fail on a stratified sample of generated rollouts for every model;
- the Pi3X-readout joint pass, which is a rescoring, not new training;
- either rewording "statistically indistinguishable" or backing it with an equivalence test.

I am updating my record of the review accordingly: W5 now reads "minor: disclose the in-domain advantage and the scope of the comparison in the abstract and Sec. 4", and the telemetry and latent-action requests are withdrawn.

---

## Why I asked

### Where the question came from, in reading order

1. **Intro, p.1, l.~45-49.** "Although FrodoBots also provides recorded commands and telemetry, we deliberately exclude them from training and use them only to validate..." This is where the question formed, before I reached the method. The sentence told me that the dataset has labels and that the no-label regime is imposed rather than given. My reflex as an evaluation reviewer was immediate: if labels exist and are held out, a label-trained model on the same data is a free reference point. Nothing near that sentence says why such a model would be uninformative.

2. **Abstract, last sentences, and Sec. 4.4.** "Statistically indistinguishable from those of the two highest-scoring released models (58.3% and 54.2%)" sets the headline next to models trained with labels or poses. That primed a "label-free ≈ labelled" reading. Once I read the result as a comparison of supervision types, a same-data comparison looked like the missing control.

3. **Sec. 2, "Actions recovered from video" (p.3, l.118-151).** The paragraphs on latent action models and estimated-pose methods are written comparatively: "these require training a separate action model", "pose estimation also breaks on some videos (Pi3X returns no valid pose for 127 of the 1,920...)". App. A (l.676-681) adds that a generic latent action representation "does not provide an intrinsic notion of neighbourhood, magnitude, addition, or inverse". I read these as claims that the method is preferable, and in an evaluation-focused review a preference claim without a head-to-head test is the kind of gap I flag. This is where the latent-action and pose items joined the telemetry one.

4. **Sec. 4 "Comparisons" (p.5) and App. L.3 (p.34, l.1841-1844).** L.3 says: "minWM is trained with action labels, whereas Default is trained on unlabelled video... because training data and domains also differ, this does not isolate the effect of action supervision." I read this as the authors naming a confound, and the textbook remedy for a named confound is a matched control. **That sentence crystallised W5.**

### What I read but under-weighted

I had read every sentence that answers the question, and I quoted most of them in my first response:

- p.2, l.103-105: "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels."
- Sec. 4, l.226-230: the comparison is under a shared protocol "rather than isolating the effect of action supervision".
- Sec. 4.4, l.375-377: the comparison gives "context ... rather than ranking forms of action supervision".
- App. B, l.796-803: telemetry lags realised motion by 0.4-1.0 s and is missing for about 12% of driving time.
- Sec. 5, last line: the existence statement.

I did not miss them. I gave them less weight than the numerical headline, and I conflated two distinct concerns:

- **(a) Is the released-model comparison confounded by domain?** This is a real concern, and it is in scope.
- **(b) Does the recovered action space beat labels, latent actions or pose?** This is out of scope for an existence claim.

The remedy I wrote belongs to (b), even though my actual concern was (a). Part of this was also a template reflex: "missing same-data baselines" is the default request for world-model papers, and I applied it without checking it against the claim.

### What the paper should change, ranked by how much each would have prevented the question

All of these are text changes, with no new experiments.

1. **Intro, p.1, the "deliberately exclude them" sentence. Highest impact: this is where the question formed.** Give the reason in the same place. Suggested wording:

   > "FrodoBots also records commands and telemetry; we hold them out of training so that they remain an independent check on the recovered coordinates (Appendix B). We do not train a telemetry-conditioned model: our target is video for which no such signal exists, and the recorded signals here lag realised motion by 0.4-1.0 s and are missing for about 12% of driving time."

   The "independent check" argument is the strongest one available, and the paper never makes it explicitly: training on telemetry would destroy the validation instrument.

2. **Abstract, the released-model sentence.** Attach the scope to the number itself, for example:

   > "...is statistically indistinguishable from those of the two highest-scoring released models, which are trained on other data with action or pose labels; this places a label-free model in context and is not a comparison of supervision types."

   It would also help to state the claim as an existence claim in the abstract. At present that statement appears only at the end of Sec. 1 and in the last line of Sec. 5.

3. **Move p.2, l.103-105 up and make it a scope statement.** Put "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels" either directly after the FrodoBots paragraph on p.1, or as a one-line "Scope" item after the contribution list. It currently sits after the results preview, where it reads as a hedge rather than as the research question.

4. **Sec. 2, the latent-action and pose paragraphs.** Recast them as design differences, not implied superiority, and say so. For example, close the paragraph with:

   > "These are differences of interface, not empirical claims; we do not compare against latent-action or pose-conditioned models trained on FrodoBots."

   For pose, either replace the 127/1,920 failure count on generated baseline video with Pi3X coverage on real FrodoBots windows, or drop the "breaks on some videos" argument. That count is the wrong population, and Table 5 shows pose works well on real footage.

5. **App. L.3, l.1841-1844, and the Sec. 4 "Comparisons" paragraph.** Remove or rephrase "minWM is trained with action labels, whereas Default is trained on unlabelled video". That clause sets up exactly the supervision contrast the paper does not intend. In the Sec. 4 "Comparisons" paragraph, lead with the purpose and with the domain disclosure, for example:

   > "Evaluation contexts are held-out FrodoBots rides, so our model is scored in-domain and the released models out-of-domain."

   That sentence addresses the in-scope concern (a) directly.

6. **Table 3 caption (lowest impact).** Add a note that the rows differ in training data, domain and supervision, so the Joint column is context rather than a leaderboard. The title needs no change: "on Unlabelled Video" states the setting accurately.

With changes 1-3 alone, I believe I would not have raised the telemetry question. With change 4 added, I would not have raised the latent-action or pose-conditioning questions either.
