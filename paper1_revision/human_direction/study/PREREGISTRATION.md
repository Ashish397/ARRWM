# Human direction study: fixed before labelling (2026-12-09)

No labels existed when this file was written. Nothing below changes after labels are seen.

Design: design_fixed_20261209.md (copy of reviews/icml_v22_20261209/human_study_design.md).

## How the build differs from the design document (all decided before labelling)
1. **Assignment on request, not from fixed per-person lists.** The number of annotators wasn't known in advance, so
   serve.py hands out windows as people ask for them, drawn at random (seeded by person and count) from the windows
   that person may label. The design's constraints are enforced: the three primary windows of a rollout come from
   three different people, the three second labels likewise, and a second label never comes from the window's
   primary labeller. Where possible a person labels at most one window of a rollout in any role.
2. **Check-clip exclusion runs as people go.** Accuracy is the sign accuracy on the moving axes of the check clips
   answered so far. A person is excluded once at least 10 are answered and accuracy is below 80%. Their rollout
   labels are set aside and those windows are relabelled. Check clips come one in every 6 items, so all 30 fall in a
   person's first ~180 items.
3. **Check and practice clips.** 1.0-s windows of the App. B clips labelled by all three earlier labellers, lying
   wholly inside two 0.6-s chunks on which all three agree on the sign of throttle and turn. The agreed real footage
   has no backward-right stretch, so the backward diagonal is backward-left. Check clips (30): forward 9, still 4,
   backward 4, backward-left 1, right 3, forward-right 3, left 1, forward-left 5. Practice (10): forward 1, still 1,
   backward 2, backward-left 1, right 1, forward-right 2, left 1, forward-left 1. Real clips are resampled from 20 to
   16 fps.
4. **Faces.** An annotator who sees a face presses F. That rollout window is withdrawn for everyone and the rollout
   is reported as missing (not relabelled).
5. **People who stop early.** Their labels count if they aren't excluded under rule 2. Rollouts without three valid
   primary windows are reported as missing.

## Fixed inputs (sha256)
    03adb66234c808178819907ac68f38bb6e04daab599457a237384bd1d44bd731  design_fixed_20261209.md
    e48672fe75d5bc3c0392e1b04f1405074c21b1912f9fa5a8389123febaf84e73  serve.py
    f3384f35973ffbc310c21608f6a0dbca3f5e92301a376224708c370a7a211a7a  score.py
    2edc903a61cca31d4aa242b995cb119ea469517c89a41dabd7a7b61582d93393  site/index.html
    291e8f9fcf1c4040be100f1809bbe64b72c144ee3da026f9391a0b5e74e6088c  key/items.csv
    e9447ae0f6a1d55cb2a0e5407d0a6265be395b9242294fc159df934fe766883a  key/anchors.csv
    4d8b1dce11bec5d51795b310e93a2c464d517e1bde1ad908f2f381508b48a550  key/baseline_contexts.txt
    6988cdfcbd845bff97dedcfc5f54d0d39572c1066b644a6e805381a1fa7390a2  key/target_rollouts.csv
    c5b5a67886aa412d2a8dd126c5c7ed9cb9517ed53fb91425b92c25318104b9c7  key/target_second.csv
    0af5b65ad7ae627669932055b713f4fde0a79b779a715e0acb037a5ac0fc4cd6  ../build_study.py
    610ed4babf7a9761f8916be3529e4f2c9f032cb5d81a2e953a9678cf235e97e9  ../clip_index.py

## Sample
235 rollouts drawn at random by the server across the four models (key/target_rollouts.csv): Default 71, No Critic 64,
minWM 50, Yume-1.5 50. Each rollout has three 1-s windows, labelled by three different people. Second labels on all
three windows of 25 of them (key/target_second.csv) measure agreement between people.
