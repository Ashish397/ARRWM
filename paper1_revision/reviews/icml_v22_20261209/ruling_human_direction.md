# Ruling: the human direction check (v22 re-reviews)

All three re-reviews read in full. A and C hold at 3 and name a blinded human direction check as their single route to 4. B holds at 3 and needs paired fidelity plus either the human check or a magnitude-aware rate.

## 1. Can the demand be challenged?

No. An area chair would not accept the existing evidence in its place, for four reasons.

- **Table 5 validates the readouts on real footage, not on generated video.** The risk the reviewers name is specific to generated video: a generator trained through a distilled readout may render artefacts that the readouts score as motion. Agreement on real footage cannot rule that out.
- **The quality-instrument labels are not direction labels.** They show that annotators looked at generated rollouts, but not which way those rollouts moved.
- **Only one readout is geometrically independent.** Flow measures the same image motion as the training readout. Pi3X is the only independent readout, and it fails on some generated video.
- **The reviewers agree, and the cost is small.** All three converged on this item, and it needs annotation only, no training or generation.

The author's chain of evidence is accurate and stays in the paper. What it supports is "probably right", which is what A and C already concede. They want the claim verified, and a reasonable AC would side with them.

Pressing the challenge would not change their position. Running the check, at roughly a day of annotator time, plausibly moves two reviewers.

## 2. Is the yes/no design adequate?

Yes, if it is built as follows. It then answers what A and C asked: throttle sign and turn sign, judged blind.

### Design
- **Models:**
  - Default and No Critic.
  - minWM (the nearest reference).
  - Yume-1.5, the baseline where the readouts disagree most (PCA 70.8, Pi3X 80.3). It tests whether the readouts themselves are valid.
- **Sample:** 12 rollouts per command per model, i.e. 96 per model and 384 rollouts in total. Stratify over the 30 contexts, with fixed random seeds.
- **Statements:**
  - Each sampled rollout is shown once with its true statement, e.g. "The camera moves backward and turns left".
  - 25% decoys are added (128 items). Each decoy flips one axis of the true statement, so it tests sign rather than motion detection.
  - The answer is yes or no. Annotators are told that no visible motion means "no".
  - Annotators are blind to the model, the command and which statements are decoys.
  - Order is randomised across models.
- **Annotators:** three, using the App. B annotators if possible. A rollout passes on a majority yes.

### What to report (all of it, whatever the outcome)
- The human pass rate per model with a Wilson 95% interval, next to Tables 1 and 6.
- Agreement of the human verdict with the PCA, flow and Pi3X verdicts, as percentage and Cohen's kappa.
- Annotator agreement as Fleiss' kappa.
- The false-yes rate on decoys, per annotator and pooled.
- A per-command table for Default and No Critic.

### Conditions for the study to settle the objection
- The decoy false-yes rate must be low, around 10% or less. Otherwise acquiescence bias invalidates the study.
- Humans must broadly agree with the readouts.

## 3. B's real-continuation accuracy check

This is second in priority to the human check, but it is the most important remaining piece of world-model evidence.

- It does not bear on the central control claim. Fig. 9 shows why: agreement with the real continuation is not a control test.
- It is the gap a fresh reviewer of a "World Models" paper is most likely to raise.
- B conditions his 4 on it, and A offers it as an alternative route.
- It needs inference only. If done, include Default, No Critic and an action-free continuation, and report readout motion error against horizon.

Do the human check first and this second.

The magnitude-aware floor is not needed once the human check exists, since B accepts either. The paper must keep "by sign only". If the floor is ever reported, it must be reported as it comes out.

## 4. Small text fixes the reviewers listed

### I would make these
- **Sec. 4.4:** name Matrix-Game 3.0 as indistinguishable (A).
- **L.3 sentence:** "favours Default" applies against minWM only (B).
- **G.1 body:** match the Fig. 9 caption on the backward panels (B).
- **Pi3X count:** "at least 130", because near-static rollouts without a pose are not counted (C).
- **Latent-action wording:** in Sec. 2 and Scope, change it to "not signed, ordered measurements anchored at a no-motion origin" (B; I flagged this in pass 1).
- **I.5:** "no variant of ours is scored against another" (C, accurate form).
- **Abstract:** name the sign-only criterion at 98.8% (C).
- **Reference formatting:** fix Xiao et al., Hirose et al. and HunyuanWorld (B).

### These need facts or bibliography entries from the authors
- **Table 26:** Matrix-Game 3.0 intervals, which must first be added to the canonical file.
- **862 vs 857 GPU-h:** an explanation of the near-equal cost (A and B; required, because Sec. 4.1 relies on it).
- **Reverse-window encoder:** how the earlier encoder differs from the final one.
- **Citations:** DRaFT, AlignProp and VADER.

### Declined
- Making HF-LSO the reported score (it would change existing values).
- Reordering Table 2.
- A method figure (no space).

### Authors' items
- Figure legibility.
- Faces in Figs. 24 and 28.
