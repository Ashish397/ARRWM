# Putting the human direction study into the paper: defence proposal for the judge

**Sources.** Every number comes from the two newest sections of `rebuttal/CANONICAL_NUMBERS.md`: "Human direction study on generated rollouts" and "Forward-plus-turn motion in real FrodoBots footage".

**Paper text rule.** Method and results only (author's rule). The draft text below says nothing about who the annotators are, how the sample size was reached, the labelling process or the interface.

## 1. Where the study goes, with draft text

### 1a. Main text, Sec. 4.1, "Checks of the readout"

Replace the whole paragraph. This version is about the same length as the current one: it adds the human result and moves two sentences to the appendix (see 1e).

> **Checks of the readout.** Because the training labels come from the same readout and the critic distils it, the generator is optimised towards the control measurement itself. On real footage, the readout agrees with blinded human annotations of 56 one-minute rover clips (AUC $0.996$ for forward versus backward and $0.980$ for left versus right), at least as well as the rover's own telemetry does (AUC $0.996$ and $0.901$; Table 4), and Farneback flow and Pi3X camera pose, which the critic never trains against, agree with the same labels at least as closely. On generated video, Default passes 98.3% and 97.9% of rollouts under flow and pose (CoTracker–PCA 98.8%), and No Critic 16.7% and 16.2% (14.2%); recomputing the joint pass rate with Pi3X verdicts changes no conclusion of Section 4.4 (Appendix Table 7). Five non-expert annotators, blind to model and command, also judged 235 randomly selected rollouts under the same sign rule (Appendix B.x). They pass every single-axis command of Default (35 of 35 rollouts, backward included) and confirm the effect of the critic (Default 63.4% against No Critic 9.4%; difference $+57.9$ points, $[+43.0, +71.5]$). They pass only 10 of Default's 36 diagonal rollouts, all of which the readout passes: they see the forward or backward part of the motion but judge the camera not to be turning. Overall, people do not separate Default (63.4%) from minWM (64.0%) or Yume-1.5 (66.0%). We interpret response magnitudes as relative image-space motion (Table 4).

### 1b. Main text, Sec. 4.1, "Control under compound commands"

Insert after "...its realised reverse motion is weaker than its forward motion (Figure 2)." This adds about 55 words.

> People see the forward or backward part of Default's diagonals but rarely their turn. In readout units the turn is about the commanded size, and optical flow shows it from the first second at a third to a half of a pure turn. A turn of this size during forward travel is a gentle curve: on real footage, App. B labellers marked it as turning in 23% of chunks, against 80% when the rover turned on the spot (Appendix B.x).

### 1c. Main text, Sec. 5 Limitations

Replace "Direction on generated video is judged by readouts validated against human labels on real footage, not by people, and by sign only."

> Control is scored by sign. On a random subset of rollouts, people confirm it for every single-axis command but see the turn in only 10 of 36 diagonal rollouts, so steering combined with throttle is weak in visible terms.

### 1d. Table 1 caption

Add: "Human judgements on a random subset: Appendix B.x."

### 1e. Page budget

1a is about neutral in length, and 1b and 1c add about 60 words. To keep the main text ending on page 8:
- move "Flow measures image motion like the training readout; pose does not" and the "small advantage" sentence to App. B, which already contains the latter;
- move the LingBot v2 sentence ("LingBot v2, whose reported training data ... 95.6% (86/90)") from "Control under compound commands" to App. F.2.

Together these save about 80 words. The judge should confirm with a compile.

### 1f. New appendix section B.x, "Human judgements of generated rollouts" (after "Generated rollouts" in App. B)

> Five non-expert annotators, blind to model and command, judged 235 randomly selected rollouts: Default 71, No Critic 64, minWM 50 and Yume-1.5 50. Each rollout contributes three 1-s windows, the last second of each third of its generated span, and each window is judged by a different person. For each window the annotator judged travel (forward, backward or not moving) and turning (left, right or not turning), each with a strength, or answered that they could not tell; strength is not scored. A rollout's sign on an axis is the sign given by at least two of its three windows, and the rollout passes when every commanded axis has the commanded sign, the rule of the readout sign test (Section 4.1). Each annotator also judged 30 real-footage check clips on which all three App. B labellers agree; an annotator below 80% accuracy would have been excluded, and all scored 94.3–97.1%. On 25 rollouts judged a second time by different people, rollout verdicts agree in 92.0% of cases (κ = 0.84), and window signs agree in 90.4% for throttle (κ = 0.84) and 93.2% for turning (κ = 0.89) over 73 windows. "Cannot tell" accounts for 0.0–2.9% of windows per model.

**Table B.x. Human and readout control pass rates (%) on the same rollouts.** Single-axis and Diagonals give people's passes as counts. Agreement is the share of rollouts on which people and CoTracker–PCA give the same verdict, with Cohen's κ.

| Model | Rollouts | People [95% CI] | Single-axis | Diagonals | PCA | Flow | Pi3X | Agreement with PCA (κ) |
|---|---|---|---|---|---|---|---|---|
| Default | 71 | 63.4 [51.8, 73.6] | 35/35 | 10/36 | 100.0 | 98.6 | 100.0 | 63.4 (0.00) |
| minWM | 50 | 64.0 [50.1, 75.9] | 24/25 | 8/25 | 80.0 | 78.0 | 80.0 | 56.0 (−0.06) |
| Yume-1.5 | 50 | 66.0 [52.2, 77.6] | 22/25 | 11/25 | 66.0 | 66.0 | 74.0 | 96.0 (0.91) |
| No Critic | 64 | 9.4 [4.4, 19.0] | 5/32 | 0/32 | 10.9 | 14.1 | 12.5 | 89.1 (0.40) |

Intervals are 95% Wilson intervals. Agreement with flow and Pi3X, percent (κ):
- Default: 62.0 (−0.03) and 63.4 (0.00).
- minWM: 58.0 (0.00) and 56.0 (−0.06).
- Yume-1.5: 88.0 (0.73) and 84.0 (0.62).
- No Critic: 85.9 (0.32) and 87.5 (0.36).

> People and the readouts agree closely where motion is clear in both directions, as for Yume-1.5 (κ = 0.91 with CoTracker–PCA). For Default every disagreement is a diagonal that the readout passes and people fail; κ is 0.00 because the readout passes all 71 rollouts. Default's diagonal passes are 0 of 12 backward-left, 1 of 9 forward-left, 3 of 8 forward-right and 6 of 7 backward-right. On these diagonals people see the forward or backward part the right way in 94%, 97% and 100% of first, second and third windows, but see the turn in 33%, 56% and 6%, against 94%, 100% and 89% on pure turns. The other models fail diagonals differently: on minWM's diagonals people see the forward or backward part in only 44%, 28% and 28% of windows, and Yume-1.5 loses the backward part of backward diagonals. The difference between Default and No Critic is $+57.9$ points ($[+43.0, +71.5]$; context bootstrap, 20,000 resamples). Overall, people do not separate Default from minWM or Yume-1.5.
>
> **The diagonal turn is present but small.** Farneback affine flow over 0.125-s frame pairs shows Default turning toward the commanded side from the first second on every diagonal, at about a third to a half of its pure-turn rate. The median turn per second is 0.12–0.20 on pure turns, and on diagonals: forward-left 0.04–0.07, backward-left 0.04–0.08, forward-right 0.08 falling to 0.03 by the sixth second, and backward-right 0.08–0.16. The readout's median turn on diagonals is 0.31–0.52 against a commanded 0.354; on pure turns it is 0.674–0.685 for a command of 0.5.
>
> **Real footage shows the same.** In 62 real FrodoBots clips (6,200 chunks of 0.6 s, CoTracker–PCA readout above 0.1), forward travel with turning is the most common motion (49.1% of chunks). The other categories are forward only 17.2%, still 25.8%, turning only 5.6%, backward with turning 1.7% and backward only 0.6%. Table B.y shows that during forward travel, App. B labellers rarely mark a turn of the diagonal command's size, and the gyroscope agrees less often on its direction, at about half the rotation rate of a turn on the spot. In the recovered basis, a turn of the diagonal's size combined with forward motion is therefore a gentle curve in the training footage itself. Default renders a turn of about the commanded size (readout 0.31–0.52). Backward-left, where people pass none of 12, combines the scarcest motion in the data (backward with turning, 1.7%) with Default's smallest diagonal turn (0.310). Whether larger turn components under forward motion would be visible to people is untested. App. B labels come from labelling whole one-minute clips, a different task from judging 1-s windows, and the gyroscope is available for 3,343 of the 6,200 chunks.

**Table B.y. Turn by PCA turn size on real footage, driving forward vs turning on the spot.**

| PCA turn size | App. B labellers marked a turn (%), forward / on the spot | Gyroscope agrees on direction (%), forward / on the spot | Median gyroscope reading, forward / on the spot |
|---|---|---|---|
| 0.20–0.35 | 13 / 59 | – | – |
| 0.35–0.50 | 23 / 80 | 63 / 86 | 5.8 / 10.8 |
| 0.50–0.70 | 40 / 85 | 76 / 82 | 12.4 / 17.8 |
| ≥ 0.70 | 78 / 92 | 90 / 91 | – |

The gyroscope noise floor (PCA turn below 0.1) gives agreement of 49–57% and a median reading of 3.6–4.3.

## 2. How to frame the diagonal finding, and what A, B and C will say

**Framing.** Report the result first; give the explanation as "consistent with", not as a proven cause.

1. People confirm single-axis control without exception (35/35, backward included), and they confirm the critic's effect.
2. On diagonals, people see the throttle part but rarely the turn.
3. The turn exists: it shows in the readout and in an independent flow measure, from the first second.
4. It is small in visible terms because, in this basis, a 0.354 turn during forward travel is the kind of gentle curve people also rarely mark on real footage (23% vs 80%). The gyroscope also registers it weakly (63% vs 86% direction agreement).

**What not to claim:**
- that the readout is right and the people wrong;
- that larger diagonal turns would be visible (untested);
- that Default does better than minWM or Yume-1.5.

**Expected reactions:**

- **Reviewer A** asked for exactly this study, and their condition was that it be done, not that it come out a particular way. A will credit the single-axis confirmation and the critic contrast. A will say the composition claim (their C5, "Supported under the sign criterion") now holds only in readout units, and that 98.8% overstates visible control by 35 points.
  - *Answer:* the gap is entirely in one command type, with a measured cause, and the text is narrowed accordingly (Section 3).
  - *Risk:* A asks for the joint pass rate under human control. It cannot be computed beyond the 235-rollout subset, and that is not in canonical.

- **Reviewer B** will say this confirms their W4: the sign-only criterion passes motion too small to see, so a magnitude-aware rate is needed. B's other condition, paired fidelity against real continuations, is still unmet. Expect B to stay at 3.
  - *Answer:* the paper now says plainly that combined steering is weak in visible terms. It claims sign control in readout units, and people confirm single-axis sign control.

- **Reviewer C's condition was "If humans broadly agree with the readouts".**
  - *Against:* on Default, agreement is 63.4% with κ = 0.00. C will call this the sign-only leniency of their W7.
  - *For:*
    - agreement is broad where motion is visible: Yume-1.5 κ = 0.91, No Critic 89.1%, Default single-axis 35/35;
    - the disagreement is confined to one command type with a measured cause;
    - people agree with each other (κ = 0.84), so the result is reliable.
  - *Honest estimate:* C's condition is at best half met. C may move only if the claims are narrowed as in Section 3.
  - C may also call the flow and real-footage analyses post hoc. The "consistent with" wording and presenting the real-footage numbers as a description of the data are the mitigation.

- **All three** will note that people do not separate Default from minWM and Yume-1.5. The existence framing absorbs this, because the paper ranks no models. Do not defend the joint-pass ordering against Yume-1.5 with the human data. Under the readout it holds; under people it was not tested on joint pass.

## 3. What the current text overstates, and replacements

| Where | Current | Replacement |
|---|---|---|
| Abstract | "removing it lowers directional control, scored with the same readout, from $98.8\%$ to $14.2\%$ of rollouts" | Keep, and add: "($63.4\%$ to $9.4\%$ as judged by people on a random subset)". Without it, the abstract's only control number is 35 points above what people see on Default. |
| Abstract | "and it combines throttle with steering." | "and, in readout units, it combines throttle with steering." |
| Abstract | "on generated rollouts, optical flow and camera pose largely agree with the control verdicts." | "on generated rollouts, flow and camera pose agree with the control verdicts, and blinded human judges confirm every single-axis command but often see no turn when steering is combined with throttle." |
| Sec. 1 | "this critic raises directional control from $14.2\%$ to $98.8\%$ of rollouts" | "this critic raises directional control, as scored by the readout, from $14.2\%$ to $98.8\%$ of rollouts" |
| Sec. 1 | "learns backward control, combines it well with steering, and holds still under a no-op command" | "learns backward control, combines it with steering in readout units, and holds still under a no-op command" |
| Contribution 3 | "and against flow and pose on generated rollouts" | "and against flow, pose and blinded human judgements on generated rollouts" |
| Contribution 3 | "simultaneous throttle--yaw control" | "simultaneous throttle--yaw control in readout units" |
| Sec. 4.1 | "On generated video, direction is judged by these readouts, not by people:" | Now false. Replace with 1a. |
| Sec. 4.1, criterion | (definition of pass control) | Add after "...bound motion on uncommanded axes.": "Appendix B.x reports human judgements under the same rule." |
| Sec. 5, first paragraph | "with which we learn backward control, composable steering and a stable no-op" | "with which we learn backward control, steering that combines with throttle in readout units, and a stable no-op" |
| Sec. 5, Limitations | "Direction on generated video is judged by readouts ... not by people, and by sign only." | 1c |
| Sec. 5, last line | "a world model can learn to follow commands recovered and supervised in unlabelled video" | Supported for single-axis commands by people and for combined commands in readout units. Keep it, since 1c qualifies it, or narrow it to "follow single-axis commands, as people confirm," at the judge's discretion. |

**Not overstated, keep as is:**
- "Our model reverses in sign under both pure and diagonal backward commands" (Sec. 4.1). People see the forward or backward part of Default's diagonals the right way in 94–100% of windows, and every single-axis rollout passes, backward included.
- The Sec. 3.1 and App. A wording on composition. It describes an inductive bias, not a result.
