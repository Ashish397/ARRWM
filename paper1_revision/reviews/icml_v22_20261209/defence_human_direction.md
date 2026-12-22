# Can the human-direction demand be challenged? Defence assessment for v22

Sources: the v22 PDF, the three v22 re-reviews (read in full), and CANONICAL_NUMBERS.md. "(computed)" marks my own arithmetic.

## First, a correction to my v19 brief

Reviewer C is right that my D4 was wrong. The critic regresses onto y, the real chunk's PCA code (Eq. 9). That code exists whatever the generator is conditioned on, so the same critic could supervise a pose-conditioned generator. v22 says exactly this in Sec. 2. C has withdrawn the acceptance it gave D4, and the defence should not repeat that argument.

## 1. The strongest honest case that the paper does not need a human direction study

**What the reviewers fear.** The generator was optimised against a learned critic that distils the scoring readout. The fear is that it learned to produce video the readout scores as the commanded motion, while a person would not see that motion. Two ways this could happen:

- texture sliding, warping or zoom-like changes that CoTracker and flow read as egomotion;
- a sign-only criterion passing small or ambiguous drift.

Reviewer A calls the flow agreement "only automatic agreement" (v19 W3). Reviewer C (v22) objects that "One of them is the training target, and a second (flow) measures the same image quantity."

**Why the existing evidence largely rules this out:**

- **Validated readouts.** All three readouts were checked against blinded human direction labels on real footage. Direction AUC is at least 0.980 on both axes:
  - PCA 0.996 / 0.980;
  - flow 0.996 / 0.989;
  - Pi3X 0.997 / 0.989.

  The critic never trains against flow or Pi3X.
- **Pi3X is a geometric check.** It estimates camera pose, not image motion. To fool it, a video would have to show consistent 3D camera motion in the commanded direction that a person nonetheless sees differently. That is close to a contradiction: such a video simply shows camera motion in that direction.
- **The readouts agree rollout by rollout, not just in total.** Default passes 98.8% (PCA), 98.3% (flow) and 97.9% (Pi3X). So PCA and Pi3X agree on at least 96.7% of Default's rollouts (computed: 98.8 + 97.9 − 100). Across the 13-model panel, flow and pose agree with the PCA verdicts on 91–92% of rollouts (canonical).
- **The readouts discriminate.** No Critic gets 14.2 / 16.7 / 16.2 under the three readouts. Among its 75 moving rollouts it gets 45.3 / 53.3 / 52.0, against 99.2% for Default. Pi3X rates Default lower than PCA does and rates six of eight baselines higher, so the readouts are not rubber-stamping generated video, and not rubber-stamping ours.
- **People have already looked at generated rollouts.** Annotators labelled 97–112 generated rollouts per quality instrument, and 37 for conjuration (Table 14). Human judgement of generated video is therefore part of the paper.
- **Human direction labels are not gold either.** On real clips, pairs of annotators agreed on yaw in only 72–93% of windows (Table 5). Most of that disagreement was about whether the rover was turning at all.

**Where the case stops.** The human labels for quality never asked about direction. The real-footage validation covers footage that has none of the generated-video failure modes. And whatever agreement the readouts show, it is agreement between machines.

## 2. The reviewers' best answer

- **Validation on real footage does not transfer to generated video.** The generated video has failures real footage never has. Default alone shows geometric corruption in 15.8% of rollouts, relocation in 20.0% and HF degradation in 16.2% (Table 2). On exactly those frames, no readout has been validated against a person.
- **Flow shares CoTracker's failure modes.**
- **Pi3X's coverage is unequal.** It also has never been validated on generated video.
- **The optimisation creates a Goodhart risk.** The generator was optimised against a learned proxy of one of the three judges. The only judge fully independent of that loop is a person.
- **The cost argument is weak.** The study needs no training and no generation, the authors already have an annotation protocol (App. B), and two reviewers have named it as the single item that moves them to 4. Declining a cheap check that the reviewers say would decide their score reads as avoidance, whatever the evidence above.

I think an area chair would side with the reviewers. The existing evidence makes a bad outcome unlikely, but it is not human evidence, and the request is specific, cheap and pivotal.

## 3. Verdict

**Do not challenge it. Run the check.**

- A and C each say this study alone moves them to 4:
  - A: "This alone would move me to 4".
  - C: "If humans broadly agree with the readouts, I would move to 4, even without paired fidelity".
- It also satisfies half of B's condition.
- Given 98.8 / 98.3 / 97.9 agreement, the expected outcome is confirmation. The risk is small and the gain is two scores.

**The yes/no design as proposed is not adequate.** Both A and C ask for the App. B protocol, and C asks that annotators be blind to command. A yes/no check with about 25% wrong statements has three problems:

- **It shows the annotator the command.** For 75% of clips the statement is the true command, which invites acquiescence. An annotator who answers "yes" to everything would score 100% on true statements.
- **The decoys are too few to correct for that.** At 160 rollouts per model, 25% decoys means 40 decoys per model, so the false-yes rate could only be estimated to about ±13 points (computed, rough). That is too wide to tell an attentive annotator from one who says "yes" by default.
- **It departs from the protocol both reviewers named.** It invites a "biased design" reply.

**Same cost, adequate design: clip-level forced choice, which is App. B at clip level.**

- Show only the generated 6 s, with no statement.
- Ask two questions:
  - "Camera travel: forward / backward / not clearly either."
  - "Turn: left / right / not clearly either."
- This is one judgement per 6-s rollout. It is not window-by-window annotation like App. B's 7,567 window labels. It costs two clicks instead of one, needs no decoys, and is blind to the command by construction.
- Score a rollout as passing when every commanded axis gets the commanded label. "Not clearly either" on a commanded axis is a fail, which mirrors the near-static rule.

If the authors insist on yes/no:
- use 50% decoys;
- make the decoys plausible, for example the command with one axis flipped;
- report the yes-rate on true statements and the reject-rate on decoys separately.

**Sample:**
- Default and No Critic: all 240 rollouts each.
- Two baselines: 20 per command, 160 each.
- Total: 800 clips (computed).
- The minimum the reviewers' own numbers would accept is 20 per command for all four models, 640 clips.
- At about 98% pass and n = 160, the 95% Wilson interval is roughly [94.5, 99.3] (computed). At n = 240 it is tighter.

**Which baselines:**
- **Yume-1.5.** It has the largest disagreement between readouts (PCA 70.8 vs Pi3X 80.3), and its backward turns are the case where image contraction misleads (App. B).
- **minWM or Matrix-Game 3.0.** These are the nearest models on joint pass rate.

Choosing baselines where the readouts disagree shows the authors are not avoiding hard cases.

**Annotators:**
- At least two per clip, or three on a shared 20% subset, as in App. B.
- Preferably not the authors.
- Blind to model. Resize every clip to a common resolution and frame rate, because native resolutions (832×480 vs 1280×704) reveal the model. Randomise the order and strip file names.

**Report, whatever the result:**
- Per model: the human-judged control pass rate with Wilson CIs, next to Tables 1 and 6.
- Per command family, with backward and diagonals shown separately.
- Rollout-level agreement between the human verdict and each readout (PCA, flow, Pi3X), with Cohen's kappa.
- Inter-annotator agreement.
- How often humans say "not clearly either" on rollouts the ORB rule calls near-static. No Critic has 165 of these, which also checks the stasis rule.
- Fix the scoring rule before looking at the results.

**Cost.** About 15 s per clip gives about 3.3 hours per annotator for 800 clips, roughly 7 annotator-hours for two annotators (computed; the 15 s is my assumption).

**The magnitude floor.** With the human study done, the floor is not needed for A or C's +1, and B accepts either of the two. C would still "expect" a magnitude-aware rate "to accompany it", but as a standard, not as the condition for 4. The authors rejected the floor in September because it put minWM ahead. If that rate ever becomes known, a judge may read the rejection as avoidance. The defence is that the paper claims sign control, not magnitude, and does not rank models.

## 4. B's real-continuation request

- **It is the only route to 4 for B.** B requires paired fidelity, plus either the human study or a magnitude rate. B is at "the top of 3".
- **It is inference only and small.** Thirty held-out rides x 3 models (Default, No Critic, action-free) is 90 rollouts, about 2.2 GPU-h at 86 s each on a GH200 (computed; timing from App. E). It needs no training.
- **It needs different contexts.** The action-forcing contexts were chosen for low egomotion, so their observed commands are near zero. Paired fidelity needs held-out windows with real motion.
- **The action-free continuation B asks for is the right control.** Fig. 9 shows that GT agreement can come from continuing the context's motion. The gap to the action-free continuation, not the raw score, is what shows the command mattered.
- **Lead with trajectory error, not pixels.**
  - Pixel metrics at 6 s mostly measure stochastic divergence. L.2 also reports that generation from the same weights and seeds on different GPU hardware diverges by a factor of about 30 by chunk 8 (frame-mean difference 0.43 at chunk 1 vs 13.08 at chunk 8).
  - Lead with Pi3X ATE/RPE after scale alignment, since monocular pose has no metric scale.
  - Report LPIPS or DreamSim per chunk, not one 6-s number.
- **A's alternative route also uses this run.** A pairs paired fidelity with No Critic sampled with action guidance. The authors have excluded guidance, so for A the human study is the route.

## Required whatever the scores

- **Faces.** Figs. 24 and 28 (formerly 23 and 27) still show a pedestrian and a child. Reviewers A and B flag them again, and the Impact Statement still says no face is shown. Replace the windows.
- **The 130.** Say "at least 130": near-static rollouts without a pose are not counted in Table 7 (C, v22).
- **The 862 vs 857 GPU-h.** Explain why the critic is nearly free, or whether No Critic still ran the teacher with λ_act = 0. The equal-compute argument now leans on it (A and B).
- **Latent actions.** Fix the overstatement (B, v22). A latent-action inverse-dynamics model does return a code for generated frames. The accurate statement is that the code is not signed or anchored at no motion, so it cannot be the critic's target without grounding.
