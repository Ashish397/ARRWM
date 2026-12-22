# Questions for Ashish (rebuttal work, 2026-10-24)

Work continues on everything that doesn't need these answers.

1. **Real-clip validation and the face rule.** *Update: for your labelling set I am applying (a), conservative automatic exclusion; please skip any clip where you still see a face.* Original question: To measure how accurate each motion checker is (PCA, SIFT,
   optical flow, camera pose), I want to run them on a few hundred real 6 s FrodoBots clips where the gyro and
   wheels give the true motion. Only numbers come out; no frames are shown or published. CLAUDE.md says segments
   with visible faces must not be used for evaluation windows, and that exclusion is by review, not by a blur filter.
   Options:
   (a) automatic *exclusion* with a face detector (over-triggering only drops more clips, so it errs safe; misses are possible);
   (b) you or someone reviews a contact sheet of candidate clips;
   (c) skip real-clip validation of SIFT, flow and pose, and rely on the sensor validation of PCA plus agreement between checkers.
   Which?

2. **Human direction study (C1, C13).** *Update: you will label ~1 h of real FrodoBots video yourself (`human_labels/`, being built; WASD big, arrows small, combinations allowed). That covers the real-video ground truth. Still open: do you also want blinded labels on generated rollouts from raters other than you?* Original note: Four reviewers named blinded human judgments. Proposed: ~216 generated clips
   plus 24 real gold clips with sensor truth, 5 raters, two 3-way questions (forward/backward/neither; left/right/
   none, plus "can't tell"), about 2–3 hours each, using only clips without visible faces. Do you have raters, and
   should I prepare the clip set and rating sheet?

3. **How to frame legitimacy (decision).** With fair reference sets (cUmd Q2), Default's legitimacy lead over minWM
   shrinks and is not significant at the context level (details: `INTERNAL_NOTES.md` section 10; e.g. fair scene
   reference + SIFT control: 59.2 vs 50.4, +8.8 [−5.8, 22.5]). My recommendation: report the fair-reference
   numbers honestly; claim "on par with or above the strongest baseline under every rule variant"; rest the
   comparative case on reverse-while-turning, not freezing, and label-free training. OK?

4. **URGENT, Isambard storage.** The /scratch project quota (pid 822802) is full: 5.002 TB of 5 TB. Writes there
   fail, which may affect your h9l/h9n jobs. Our rebuttal files there are tiny (~36 MB), and all rebuttal work now
   writes to /projects/u6ye (200 TB quota). Freeing scratch space is your call; I have not deleted anything.
   *Update (flow checker, `INTERNAL_NOTES.md` §11):* with a turn-robust optical-flow checker, minWM and WorldPlay
   follow direction and reverse as well as we do (once a label swap in our local minWM copy is fixed; the paper's
   numbers were unaffected). Yume, WorldCam and Astra do not reverse; Matrix-Game 2.0 does partially. Proposed
   framing: "a label-free model that matches the strongest labelled baseline on direction, reverse and legitimacy
   (within noise), does not freeze (minWM freezes in 22% of rollouts), and clearly beats the other five". The
   abstract's "most evaluated systems fail to reverse" becomes "three of six baselines (Yume, WorldCam, Astra)
   fail to reverse on rover footage".

5. **Isambard login certificate expires ~23:29 BST tonight.** Jobs keep running after that (LingBot v1 finishes
   ~01:50 BST), but I can't reach Isambard to collect results or launch scoring until you run `clifton auth` again.

---
**Status (Ashish, 24 Oct ~20:30):** Q4 and Q5, Ashish is handling them. Q1 noted (r03 has people; no figures from it).
Q2, Ashish will label in a while. Q3, to discuss later; drafts stay on hold for the comparative framing.

**Status (25 Oct ~02:00):** Ashish will label the 60 clips (Q2) and decide on/run the human study tomorrow; framing (Q3) together tomorrow; ABot-World-0 dropped; LingBot v1 dropped (no 14B comparison).
