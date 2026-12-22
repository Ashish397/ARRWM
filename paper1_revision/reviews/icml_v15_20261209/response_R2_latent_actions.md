# Reviewer R2: response to the authors' reply on W1 (same-data comparison)

I am answering the substance of the reply. The reply makes one correct point, and I accept it. The issue was partly caused by how I wrote W1, so I start there.

My W1 listed three alternative action sources:
- (a) estimated pose;
- (b) a latent action model (LAM);
- (c) recorded commands or telemetry as an "upper reference".

The resolution I asked for was "at least one of (a) or (b)". Telemetry was never required. But putting it in the same list as the other two made it read as a request to compete against labels, which contradicts the paper's stated scope (p. 2: "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels"). That was my error in framing.

## 1. Does the telemetry comparison still matter?

**No, not for this paper's claim.** A telemetry-conditioned model would tell me one thing the paper does not: the cost of being label-free, meaning how much control and quality is lost against labels on the same footage. That is a question about efficiency against supervision. The paper says explicitly that it does not ask it.

App. B also notes that FrodoBots telemetry lags the motion by 0.4-1.0 s and is missing for about 12% of driving time. Even a perfect version of that experiment would partly measure label quality, not the method. I withdraw telemetry entirely. Withdrawing it does not change my score, because the score never depended on it.

## 2. Does the LAM comparison still matter?

**Not as a requirement.** The authors are right that a LAM is the more complex solution to the same problem: it trains an IDM and FDM and then needs a grounding step. They are also right that the paper's claim is existence, not superiority. Lower complexity alone does not show that a LAM would not do better. But the paper does not need that to support "label-free egomotion control can be learned from real video". I drop it from W1.

There is one remaining issue, and it is about wording, not experiments. Two passages read as empirical claims about LAMs that the paper does not test:
- App. A (p. 13): "A generic categorical or learned latent action representation can in principle learn the same relationships ... Under limited data, those relationships must be inferred separately."
- Sec. 2 (p. 3): "which requires training a separate action model and grounding its codes".

The first is a hypothesis, and the second is a true description. If App. A is phrased as motivation ("we expect", "we do not test this"), I have no objection.

## 3. What would stop me raising the question at all, using only existing evidence

The question goes away if the paper states plainly that it claims a working label-free action space plus critic, and does not claim that PCA beats pose or LAMs. It should then state its advantages over those alternatives as design properties backed by evidence it already has. Concretely:

1. **Sec. 4, "Comparisons" paragraph (p. 5).** Add one sentence: the cross-model table gives context for an existence result. It does not compare action sources, and no same-data alternative action source (labels, estimated pose, learned latent actions) is trained. This moves the existing p. 2 scope sentence to where readers look when they read Table 3.

2. **Sec. 2, "Actions recovered from video" (p. 3).** Present the distinction from LAMs and pose as properties, not as advantages that were tested:
   - signed and composable axes with a defined origin;
   - no grounding step;
   - the same readout applies to training video and to generated video, which is what makes the critic possible.

   That last property is the strongest argument the paper has, and it is currently buried.

3. **Sec. 5, Limitations (p. 8).** Add one line: "We do not compare against estimated-pose or learned-latent-action conditioning on the same data; our claim is that this representation suffices, not that it is preferable."

4. **App. A (p. 13).** Reword the limited-data sentence about latent actions as a stated expectation.

With these four edits, I would move the question from Weaknesses to Questions, and it would not affect my score.

## 4. Is the paper's current treatment of pose sufficient?

**Partly.** The paper addresses pose in two places:
- Sec. 2 (p. 3) argues against reconstructing trajectories. It notes that Pi3X returns no valid pose for 127 of the 1,920 baseline rollouts, while tracking gave a readout for every rollout.
- Tables 5 and 7 use Pi3X as an independent check.

Three things are missing or misaimed:

1. **The robustness evidence is about the wrong videos.** The 127/1,920 failures are on generated baseline rollouts. Adding up Table 7's n column, all 127 come from the external models; all of the paper's own variants have n = 240. That supports CoTracker-PCA as an evaluation readout. It says nothing about pose as a source of training labels on real FrodoBots footage, which is the alternative design. The paper should report how often Pi3X gives a valid pose on real training windows. That is an analysis run, not a training run.

2. **On real footage, the paper's own data shows pose is as good a direction signal as PCA.** Table 5: pose vs human AUC is 0.997 (throttle) and 0.989 (yaw), against PCA vs human at 0.996 and 0.980. The paper should acknowledge this, not leave the reader to find it. It means pose labels are viable for training. PCA's case then rests on cost, calibration-free use and the shared readout for the critic. The paper should also add "Pose vs telemetry" rows to Table 5 for symmetry; the data appears to already exist.

3. **The cost argument has no numbers.** "Without camera calibration, depth estimation or metric trajectory reconstruction" (p. 3) is a cost claim. Per-chunk wall-clock for CoTracker+PCA against Pi3X on the same hardware would make it concrete. This is a measurement, not a training run.

With items 1-3 and the scoping sentences in Section 3 above, the pose point is adequately handled for an existence paper. A pose-conditioned training run would still be welcome, but I would not require it.

## 5. Score after this exchange

**4 (weak accept), confidence 4, conditional on the scoping edits in Section 3 and the pose additions in Section 4. These are text and analysis changes on existing data, not new training.**

Reasoning: I called W1 "the main issue" in my review. On reflection, I weighed it against a claim of superiority that the paper does not make. Judged against the claim the paper does make (existence, validated by three independent readouts and human labels), W1 is a scoping and wording problem, and the authors' objection to its telemetry and LAM parts is correct.

Two things stop me going higher:

- **W2 remains major.** The critic's necessity is confounded with the 5k-step budget and with zero guidance: No Critic is near-static in 165/240 rollouts (Table 14). Contribution 2 depends on this. No Critic with action classifier-free guidance at inference needs no new training and would settle much of it.
- **W3 is now a limitation rather than a flaw for an existence claim**, but I still want it addressed. Paired held-out prediction error under GT codes, also inference-only, would strengthen "controllable world model" substantially.

If the scoping edits are not made and the text keeps implying that PCA is preferable to pose or LAMs, my score stays at 3.

## Why I asked

### How the question formed while I read

I read the main text in order and then used the appendix to check claims. The request came from four places, in this order.

1. **p. 1, Introduction, second paragraph: "Although FrodoBots also provides recorded commands and telemetry, we deliberately exclude them from training."** This is where the telemetry question started. My first thought was that labels exist for this exact footage, so a labelled reference costs one training run. The sentence says the labels are excluded. It does not say why excluding them is the point of the experiment, not just a choice. Without that reason, "deliberately exclude" reads as a constraint the authors picked, and an excluded resource that is available looks like a comparison waiting to be run.

2. **p. 1, the same paragraph and the one before: LAMs "require training and grounding a separate action model"**, and contribution 1 on p. 2: "without recorded actions or a learned latent-action model". These define the method by what it avoids. I review LAM papers. When a paper defines itself against LAMs, my reflex is to look for the LAM baseline on the same data. The LAM question started here.

3. **p. 3, Sec. 2: "Rather than reconstructing a full camera trajectory, we recover only the dominant motion coordinates … Pose estimation also breaks on some videos …"** This is a comparative design argument (ours is cheaper and more robust than pose) backed by one statistic, not by an experiment. It made me want the experiment, and it is the origin of the pose request, which I still think is partly fair.

4. **Abstract and Sec. 4.4 / Table 3: "statistically indistinguishable from those of the two highest-scoring released models".** Leading with a ranking against eight released models put me in fairness mode: are these comparable systems? Once I saw they differ in data, backbone and domain, I asked what a fair comparison would look like, and the answer that came to mind was "same data, different action source". The Sec. 4 sentence "the comparison evaluates controllability and quality under a shared protocol rather than isolating the effect of action supervision" read to me as an admission of a gap, not as a statement of scope.

### What I read but underweighted, or missed

- **p. 2, left column: "We ask whether such a model can be trained at all, not whether unlabelled video outperforms recorded labels."** I did read it; my summary describes the paper as an existence result. But it sits at the end of a paragraph that otherwise presents comparative results ("Alongside eight released world models …"). By then, items 1 and 2 had already formed the question, and I read this sentence as a hedge on the result, not as a reason the comparison was out of scope. I then wrote W1 anyway. That is the core of my mistake: I recorded the scope in my summary and did not let it limit my weaknesses.
- **App. L.3 (p. 34): "because training data and domains also differ, this does not isolate the effect of action supervision."** I read it, and treated it the same way.
- **The paper's own answer to "does the representation matter?"** The thesis is that the representation's value is that it can be measured: the same readout conditions the generator and reads back its output, which is what makes the critic possible (p. 2, "The central advantage …"; contribution 2). The No Critic ablation (Table 1) is therefore partly a test of the representation's role. I treated the critic and the action space as separate ingredients to be separated by swapping the action source. Within the paper's framing, the critic ablation already answers much of that question. It answers it only partly, because a LAM's inverse dynamics model, or a pose estimator, could in principle serve as a readout too. That is why pose survives as a question.
- **I conflated two different questions in W1.**
  - (i) Does the claim require comparison to labels or other action sources? It does not, given the existence claim.
  - (ii) What drives the result? That is a legitimate attribution question, but most of it is already covered by the critic and pca2/pca4 ablations.

  I merged them into one "same-data comparison" demand, and listed telemetry beside pose and LAMs, which made the whole weakness read as "compete with labels".

My reviewer brief (care most about whether control is "fairly compared") and my LAM background both pushed towards this request. The paper's framing gave those defaults several footholds, but the scope sentence was there, and I should have weighed it more.

### What the paper should change so the question does not arise (ranked by how much each would have prevented it; no new experiments)

1. **Give the reason for excluding telemetry at the moment it is first mentioned (p. 1, Introduction, second paragraph).** This would have stopped the telemetry question where it formed. Replace "we deliberately exclude them from training and use them only to validate the recovered motion representation" with something like:

   > "Our target is video that has no such signals. We chose FrodoBots because it also records commands and telemetry, which lets us check the recovered actions against held-out sensor data; these signals are never used in training, and a labelled model is not a baseline for the setting we address."

   This turns "labels are available but unused" into "labels are the answer key".

2. **Add a short, separate "Scope" paragraph directly before "Our contributions" (p. 2, right column).** Move the existing scope sentence out of the results paragraph into its own paragraph with a bold run-in head, so it reads as a stated rule and not a hedge:

   > "**Scope.** We ask whether a controllable world model can be trained from unlabelled real video at all. We do not compare against training with recorded labels, nor against other label-free action sources (estimated camera pose, learned latent actions) trained on the same data. Our claim is that this representation suffices, not that it is preferable. Released world models are reported as reference points, not as controlled comparisons."

   This blocks both the telemetry and LAM questions before the contribution list frames the method by contrast.

3. **Reframe the cross-model result as context in the Abstract and at the start of Sec. 4.4 (p. 7).**
   - Abstract: change "the share of our rollouts that pass … (57.5%) is statistically indistinguishable from those of the two highest-scoring released models" to "as a reference point, 57.5% of our rollouts pass control and all quality checks, comparable to the two highest-scoring of eight released models (58.3% and 54.2%), which are trained on different data and with different control interfaces."
   - Table 3 caption: add the sentence "Models differ in training data, domain and backbone; this table gives context and does not compare action sources."

   This removes the cue that put me in fairness mode.

4. **State the method's positive properties in Sec. 2, "Actions recovered from video" (p. 3), and contribution 1 (p. 2), instead of defining it by what it avoids.**
   - Replace "which requires training a separate action model and grounding its codes" with "Our aim differs: we want axes that are signed and composable, have a defined origin, and can be read back from generated video with the same pipeline that labels the training data."
   - For pose, keep the robustness statistic, but say what it measures: "on generated rollouts, Pi3X returns no valid pose for 127 of 1,920 baseline rollouts". Add one sentence acknowledging that on real footage pose agrees with human labels as well as PCA does (Table 5), and that the choice of PCA rests on cost and on having one readout for training and generated video.

   This removes the comparative tone that invites "show it".

5. **Say explicitly that the critic ablation tests the representation's role (Sec. 4.1, "Control depends on the critic", p. 6).** Add:

   > "This ablation is also our test of the action representation's role: the critic exists only because the conditioning coordinates can be measured on generated video by the same pipeline that produced the training labels."

   This would have answered the attribution half of W1 (question ii) in the main text.

6. **Add the missing comparison to Limitations (Sec. 5, p. 8):** "We do not train same-data variants conditioned on estimated pose or learned latent actions; whether they would match this representation is untested." A reviewer then sees that the authors made a deliberate scoping decision, not an oversight, and the item becomes a question, not a weakness.

7. **Reword App. A (p. 13)** so that the sentence about latent actions under limited data reads as an expectation ("we expect … must be inferred separately; we do not test this"), not as a finding.

Items 1 and 2 alone would most likely have kept telemetry out of my review entirely. Items 3 and 4 would have kept the LAM request to a question. Items 4 and 6, plus the pose additions in Section 4 above, address the part of W1 I still consider fair.
