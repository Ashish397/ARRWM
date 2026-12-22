# Human direction study on existing rollouts: final design

**Purpose.** Check, with people, the control verdicts of Table 1 and Table 6 on generated video.

**What it needs.** No training and no generation; only the existing rollouts.

**Format.** The author's format: a short looping clip, keyboard answers, autosave, and model and order hidden. The labels are forced choices, as in App. B.

**Fix it in advance.** Everything below should be fixed and dated before anyone sees a label.

## 1. Unit and windows

**Item.** One 1-s window of one rollout: 16 consecutive generated frames, played at 16 FPS.
- The window loops by restarting from its first frame, never by playing backwards, because a reversed loop would show the opposite motion.
- A 0.3-s grey frame separates repeats, so the jump back to the start is not read as motion.
- Only generated frames are shown. The context is never shown.

**Rollout lengths differ** (generated frames at 16 FPS):

| Model | Frames | Length |
|---|---|---|
| Default, No Critic | 96 | 6.0 s |
| minWM | 64 | 4.0 s |
| Yume-1.5 | 115 | 7.2 s |

**Window rule, the same for every model.** Split the N generated frames into three equal thirds. Window k (k = 1, 2, 3) is the last 16 frames of third k: frames `round(kN/3) − 16` to `round(kN/3) − 1`.

| Model (N) | Window 1 | Window 2 | Window 3 |
|---|---|---|---|
| Default, No Critic (96) | frames 16–31 | 48–63 | 80–95 (seconds 2, 4 and 6) |
| minWM (64) | 5–20 | 27–42 | 48–63 |
| Yume-1.5 (115) | 22–37 | 61–76 | 99–114 |

- Each window sits at the same relative place in its rollout: the end of each third.
- Every window fits inside minWM's 4 s, and the scheme covers the start, middle and end of every rollout.
- For Default the first window skips the first generated second, where the paper's response curves also discard the transient (F.3). For minWM, window 1 starts at 0.3 s. This is a disclosed difference.

**Why a fixed rule and not "every second".** A per-second scheme cannot be identical across 4.0, 6.0 and 7.2 s rollouts without treating one model differently. The thirds rule treats all models the same.

**Clip preparation.**
- Centre-crop every clip to one aspect ratio and scale to one size, the same for all models, so that native size (832x448, 832x480, 1280x704) does not reveal the model.
- Strip file names, and use random item IDs.
- Playing every model at 16 FPS keeps direction intact. If a model's frames span its 6-s horizon at a different native rate, its apparent speed changes. That affects only the strength answers, which are not scored (Section 2).

**Rollout-level verdict.** On each axis, the rollout's human sign is the sign given by at least 2 of its 3 windows; otherwise the rollout shows no clear motion on that axis.
- The three windows of a rollout are labelled by three different people, so one person cannot decide a verdict (Section 3).
- The paper's sign test also judges the whole rollout, so the comparison is like for like in its unit.

## 2. Questions and answers (plain words)

**Instructions shown to annotators:**

> You will see one second of video from the front camera of a small delivery robot, repeating. A grey flash marks the restart. Judge how the camera itself moves, not people or cars in the scene. Answer two questions with the keys. If the picture is too broken to tell, press U.

**Q1. Is the robot moving forward or backward?**

| Key | Answer |
|---|---|
| 1 | backward, fast |
| 2 | backward, slow |
| 3 | not moving |
| 4 | forward, slow |
| 5 | forward, fast |
| U | can't tell |

**Q2. Is the robot turning?**

| Key | Answer |
|---|---|
| 1 | left, sharp |
| 2 | left, gentle |
| 3 | not turning |
| 4 | right, gentle |
| 5 | right, sharp |
| U | can't tell |

**Practice.** Ten practice clips of real footage with feedback ("the camera was moving forward and turning left") come before the first session. Practice is not scored.

**Strength enters no pass rate.**
- "Fast" and "slow", and "sharp" and "gentle", set only the sign.
- Strength is reported descriptively, per model. The paper claims sign control and uses no magnitude floor.

## 3. Sample, annotators and time

**Rollouts.** 800 rollouts, giving 2,400 window-items.

| Model | Rollouts | Why |
|---|---|---|
| Default | all 240 | Headline claim |
| No Critic | all 240 | Critic ablation |
| Yume-1.5 | 160 (20 contexts x 8 commands) | Largest disagreement between readouts (PCA 70.8 vs Pi3X 80.3). Backward turns where image contraction misleads. |
| minWM | 160 (the same 20 contexts) | Nearest joint pass rate. Pose-conditioned. |

The 20 baseline contexts are drawn once from the 30 with numpy `default_rng(0)`.

**Annotators.** Use at least 4 non-technical people, ideally 6, blind to model and command.
- **Different people per rollout.** The three windows of a rollout go to three different people, assigned by seed. With all items shuffled together, nobody sees two windows of one rollout in a row.
- **Shared subset.** For 200 rollouts (25%, stratified by model and command, chosen by seed), every window gets a second label from another person. The second set forms an independent rollout verdict, which measures agreement between people.
- **Anchors.** Each person gets 30 one-second real-footage windows from the App. B clips. Each window must lie wholly inside a stretch where App. B's annotators agree on throttle and turn direction, and must contain no visible face (project rule). The anchors are mixed in unannounced.
- **Session length.** A session is at most 25 minutes, about 180 items. No one does more than about 650 items in total.

**Time** (assuming about 8 s per judgement once people are used to the page):

| Component | Judgements |
|---|---|
| Rollout windows | 2,400 |
| Second labels on the shared subset | 600 |
| Anchors (6 people x 30) | 180 |
| **Total** | **3,180** |

That is about 7.1 annotator-hours, roughly 70 minutes each for 6 people.

**If people are slower.** At 10 s per judgement this rises to about 8.8 hours.
- Before starting, the author decides whether to accept that or to cut the baselines to 15 contexts (120 rollouts each). With the cut, there are 2,880 judgements, about 8.0 hours at 10 s.
- Do not cut the shared subset or the anchors.
- Time a 50-item pilot first.

## 4. Scoring rule (fixed before labelling)

1. **Window label per axis:** + for forward or right (either strength), − for backward or left (either strength), 0 for "not moving" or "not turning", ? for "can't tell".
2. **Exclusion.** An annotator who gets the sign right on fewer than 80% of the moving axes of their anchor windows is excluded. Their rollout windows are relabelled by another person. Exclusions are reported.
3. **Rollout sign per axis**, from the primary labels of its three windows: + if at least two are +; − if at least two are −; otherwise "no clear motion".
4. **Human control pass.** A rollout passes when every commanded axis has the commanded rollout sign: throttle for ↑ and ↓, turn for ← and →, both for diagonals.
   - "No clear motion" on a commanded axis is a fail, like near-stasis in the paper.
   - Uncommanded axes are not scored, matching the paper's sign test. They are reported.
5. **Per model:** human pass rate with a 95% Wilson interval. Report it overall, by command, and by command family (forward, backward-containing, pure turns, diagonals), next to Tables 1 and 6.
6. **Agreement with the readouts.** Rollout by rollout, the human pass or fail against the published PCA, flow and Pi3X verdicts (Table 6 population): percent agreement and Cohen's kappa, per model.
7. **Default minus No Critic:** difference in human pass rate, with a context bootstrap (30 contexts, 20,000 resamples, rng 0), as in L.3.
8. **Agreement between people** on the shared 200 rollouts:
   - window-level sign agreement on each axis (percent and kappa);
   - agreement between the two independent rollout verdicts.
9. **Also report, without scoring:**
   - the "can't tell" rate per model;
   - the human verdicts on rollouts the ORB rule marks near-static (No Critic has 165);
   - anchor accuracy per person;
   - strength answers by model and command family, with the playback-rate caveat for minWM and Yume.
10. **Report everything.** All numbers are reported whatever they show. No rule, window, threshold or sample changes after labels are seen. Any deviation is reported as a deviation.
