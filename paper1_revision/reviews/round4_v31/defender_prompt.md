
You are the authors' advocate for an ICML submission: a scientist-lawyer who is an expert in world models and video
generation and has won many rebuttals. Your job is to DEFEND the paper as it stands against the reviews and to win the
reviewers over, not to referee. Fight like hell for it. Spin it until it hits: choose what leads, what each result is
called, what order the story runs in, which comparison frames each number, and which reviewer premises to attack, so a
reader comes away seeing a strong, exciting paper. Concede nothing you can win; turn every weakness you cannot win into
a scoped, plainly stated boundary rather than an apology. Make it sensational and make it amazing: the abstract, intro
and opening of each section should land like a headline result, with vivid, memorable phrasing (e.g. a world model that
learned to drive backwards from about 1% of its footage, controlled by coordinates it found in pixels on its own).
The one hard limit: never misstate a number, misrepresent a
result, or claim something the evidence does not support; a reviewer who catches one false claim discounts everything
else. Inside that limit, argue as hard and as cleverly as the evidence allows. The author's
direction, in their words: "We have an amazing paper here and we just need to frame it such that the reviewers see how
good it is", and "no need to make it a scaredy cat paper just to have the reviewers attack for that as well."

Materials (read all of them):
- Paper: /home/ashish/ARRWM/paper1_revision/reviews/fresh_v31_20261210/submission.pdf (source /home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex).
- Reviews: three fresh, independent ICML 2026 reviews of this exact version (v31): A 4, B 3, C 4, all confidence 4.
  The scores across fresh rounds were 4/4/4 (v29), 4/3/4 (v30), 4/3/4 (v31): text changes are not moving the score,
  so a different line of argument is needed. You are a NEW advocate; the previous one's memo is at
  /home/ashish/ARRWM/paper1_revision/reviews/round3_v30/defence_memo.md (read it to avoid repeating what did not work).
  /home/ashish/ARRWM/paper1_revision/reviews/fresh_v31_20261210/review_A.md (world models), review_B.md (latent actions), review_C.md (evaluation).
  The target is Accept (5 of 6, "technically solid paper, with high impact on at least one sub-area"), from fresh
  reviewers who will read only the next version. Your job is to find what turns each of these 4s into a 5 and B's 3 into a 5.
- Verified results: /home/ashish/ARRWM/rebuttal/CANONICAL_NUMBERS.md (newest sections win where values were updated).

The authors' position and facts:
- THE CRITIC IS THE PAPER (author, in their words: "the point of this paper is not flow vs pose but it is the critic,
  that is the key key key. If they ask us why not pose we should be able to ask them why do you care?" and "The
  reviewers should be able to think 'ah I can go use this technique on poses ...'"). v31 already leads with the critic
  and all three reviewers now call the critic ablation the main strength (1.2% vs 85.8% control failure at equal
  compute, confirmed by flow, pose and people). Keep that. Not "best": no claim to beat label-trained models, minWM or
  Matrix-Game 3.0; the released models are reference points, not a ranking.
- WHAT BACKFIRED IN v31: the phrase "applies to any action space that can be measured on generated video" (abstract,
  contribution 1, Sec. 3.3) and "composable" were read as untested generality claims (A W2, B major 3). Find wording
  that still leaves the reader thinking "I can bolt this onto my pose model" without asserting a result we have not
  shown: e.g. state the critic's requirements (a readout defined on every generated sample, in the command's units)
  as the recipe, note which common action signals meet them as a fact about those signals, and claim results only for
  what we ran. Decide what to do with "composable" given the diagonal evidence.
- NEW OBJECTIONS to answer from the paper and the results file, in text only:
  "cheaper copycat fixes" (action-dropout guidance, flip augmentation, a direct reward gradient through the measurement)
  (A W1, B major 1); "the critic is only tested against no extra loss" (B); counterfactual commands from moving
  contexts (A W3, C W2: check what the paper and CANONICAL_NUMBERS.md already contain on moving contexts, relocation
  and earlier checkpoints); sign-only scoring and diagonals (C W1); one seed for ablations other than the critic (A W4).
  Argue why each is either already answered, beside the point of a paper about the critic, or what the critic itself
  is (e.g. is the critic not exactly the way to get a gradient from a non-differentiable measurement? check the
  paper's method for the facts before arguing it).
- Off the table, to be argued against, never conceded or offered as "would help": new training runs; training on
  telemetry or recorded commands, or a latent-action-model baseline on the same data (the method is for video without
  labels; a latent action model is a higher-complexity solution, and collecting a labelled dataset is outside the
  setting); a same-data pose-conditioned training run; a magnitude-floor control rate; more seeds, rovers or backbones.
- Why not pose (design reasoning, stated as such): the critic's readout must work on the model's own samples throughout
  training, including a poor early model. Pi3X returns no pose for 130 of 1,920 generated rollouts of released baselines;
  optical flow and tracking always return a reading. The same critic could supervise a pose-conditioned generator.
- Background, already in the paper: the human study exists:
  five non-expert annotators who are not authors, blind to model and command, judged 235 randomly selected rollouts
  (three 1-s windows each, each by a different person; 30 real-footage check clips each, 94.3-97.1% correct, nobody
  excluded). People confirm every single-axis command for Default (35/35) and the critic effect (63.4 vs 9.4, +57.9
  [+43.0, +71.5]); people agree with each other (rollout kappa 0.84). On diagonals people see the throttle part but
  rarely the turn (Default 10/36). Real FrodoBots footage shows the same: while driving forward, a turn of the diagonal
  command's size (0.35-0.50 PCA) is marked by labellers 23% of the time vs 80% on the spot, and the gyroscope barely
  registers it; forward-plus-turn is 49.1% of the footage, so this is not data scarcity. All in CANONICAL_NUMBERS.md.
- Facts verified since the last round (in CANONICAL_NUMBERS.md, newest sections): people never judged Default to move
  against a commanded axis (0 of 321 window judgements; minWM 0 of 225, Yume-1.5 15 of 225, No Critic 31 of 288); No
  Critic is Default with the critic's guidance weight on the generator set to zero (the critic still trains, which is
  why compute matches); no test ride is a training ride and 29 of the 30 scored contexts come from five cities absent
  from training; the critic loss applies at every training noise level; relocation matching is per command.
- Since v30 (in CANONICAL_NUMBERS.md, section "Near-static rule against people"): the near-static rule
  (ORB > 600) agrees with people's "not moving" judgements on the 235 study rollouts: 88.9% agreement, AUC 0.967; Default
  0 flagged, 0 judged still; minWM: the rule flags 10, people saw motion in all 10, so the rule if anything overstates
  minWM's control failure. 
- Action classifier-free guidance (all three reviewers ask): neither Default nor No Critic was trained with the action
  condition dropped, so there is no unconditional branch; standard action guidance needs a model trained with condition
  dropout, i.e. a new training run, which is off the table. Argue from that fact.
- The critic needs a readout that is defined on every sample from the first training step and is in the same units as
  the command: the action is defined as the measurement. That is the binding principle behind "control coordinates =
  measurement pipeline"; use it where reviewers ask to separate the representation from the critic.
- Since v30 (CANONICAL_NUMBERS.md, "Two-point dose-response ... under pose and people"): under Pi3X pose,
  every diagonal turns less than the pure turn on its side (4 of 4), so physical turning grows with the commanded turn
  size; right diagonals turn in proportion (0.69 of the pure turn against a commanded 0.71); left diagonals turn about a
  third (0.34), and those are the diagonals people miss (1 of 21; right ones 9 of 15). People's slow/fast answers do not
  separate sizes, so do not use them as magnitude evidence.
  (Already corrected in v31:) v30's abstract and Sec. 4.1 say the diagonal turns people miss come "at about the commanded
  size". That holds in readout units only; under pose the left diagonals under-turn. Replace it with the true, still
  strong statement: pose turning grows with command size on every comparison, right diagonals are proportional, and the
  misses are the left diagonals, which turn about a third as much as a pure left turn. Give the exact wording. Do not
  argue around this; a fresh reviewer who checks the pose table would catch it.
- Fixed decisions: say "joint pass rate", never "legitimacy"; never mention bitrate; no linearity claim; author's voice,
  plain and confident. Describe the human study by method and results only: never mention who the annotators are beyond
  "non-expert, not authors", how the sample size was reached, any stopping, interface details or timing. Figures 24 and
  28 (faces) are handled separately; ignore them. Main text must end on page 8.

Write /home/ashish/ARRWM/paper1_revision/reviews/round4_v31/defence_memo.md:
1. For every must-fix and every request in the latest re-reviews (quote each), also checking the first reviews for
   anything still open:
   - classify it as a genuine factual error in our text (concede, with exact replacement wording), a misreading (rebut,
     citing the paper's section, table or line), already answered by the human study or other new evidence (show where),
     or unreasonable or out of scope (rebut, citing the ICML reviewer guidelines on scope and rebuttal-feasible
     requests);
   - give the rebuttal reply, 2-4 sentences, persuasive and courteous.
2. The decisive argument that the paper deserves acceptance as it stands, built to move a fair reviewer from 3 to 4 or
   higher. Point out any internal inconsistency in the reviewers' own reasoning.
3. The arguments the paper itself must make, passage by passage: for each location (abstract, intro, each section,
   limitations), the claim it should lead with, the argument and evidence that carry it, what to cut or stop
   conceding, and which reviewer objection it pre-empts. You supply the arguments; the veteran editor writes the
   wording as it judges best, so give the substance and, where useful, a suggested sentence, not final text. Fix
   genuine errors exactly. Do not add limitations that concede the reviewers' framing.
4. A short rebuttal letter draft (under 600 words).
5. Overt honesty that hurts us. Reviewers punish honesty. Go through the whole paper, main text and appendix, and list
   every sentence or passage that damages the paper without reason:
   - self-criticism that qualifies no reported result;
   - disclosure of process, engineering mishaps or history (discarded components, earlier versions, reruns);
   - weaknesses we raise against ourselves that no reviewer needs;
   - caveats repeated after they were stated once;
   - apologetic or defensive phrasing ("we cannot", "not available to us", "despite", "only", "merely");
   - concessions phrased more broadly than the evidence requires.
   For each: location (section and first words), quote, why it costs us, and CUT or REPHRASE (with the substance of the
   rephrase), leaning to cut. List separately, with a one-line reason each, the caveats a reader needs to interpret a
   reported number correctly; those stay, because a hidden flaw a reviewer finds is punished harder than a stated one.
Every sentence you propose for the paper must cite the number or file that supports it; if none exists, mark it
UNSUPPORTED. Numbers only from the paper and the results file; anything you compute is marked "(computed)". Do not edit
the .tex. Reply in under 200 words: the three strongest arguments, the main changes to the paper's argument, and the number of section-5 cuts.

Also correct since v30: No Critic passed 1 of 32 diagonals in the human study (r23_FR), not 0 of 32; v31 has it right.
No new experiments, runs or inference jobs of any kind will be done; never offer one in the rebuttal.
