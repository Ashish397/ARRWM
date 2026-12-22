# Canonical rebuttal numbers (2026-10-31)

Protocol for every headline number (user decision 2026-10-31): per-axis PCA direction test, ORB>600 stillness,
ONE-SEAT references (one reference seat per model family), 240 feature-valid rollouts. Submitted-reference numbers are
kept below only for reference; do not quote them as headlines. Turn-matched: WorldCam, Astra, MG3. Others at released settings. WorldPlay dropped.
Flow, pose and one-seat references are robustness checks only and are labelled as such wherever quoted.

| Model | Direction % | Backward % (B, BR, BL) | Legitimacy % | One-seat legitimacy % | Ours minus model, submitted [95% CI] |
|---|---|---|---|---|---|
| Ours | 98.8 | 97.8 | 71.7 | 57.1 | — |
| minWM | 77.5 | 71.1 | 59.2 | 56.7 | +12.5 [-1.7, 26.7] n.s. (one-seat +0.4 n.s.) |
| MG3 (matched) | 67.5 | 85.6 | 46.2 | 45.8 | +25.4 [15.8, 35.4] (one-seat +11.2 [-0.4, 23.3] n.s.) |
| Yume | 70.8 | 24.4 | 34.6 | 32.5 | +37.1 [27.9, 45.8] |
| WorldCam (matched) | 68.8 | 38.9 | 33.3 | 31.2 | +38.3 [26.7, 49.2] |
| LingBot v2 | 86.2 | 95.6 | 25.4 | 22.1 | +46.2 [36.7, 55.8] |
| Astra (matched) | 50.8 | 28.9 | 15.0 | 14.6 | +56.7 [47.5, 65.4] |
| ABot | 86.7 | 70.0 | 15.0 | 13.3 | +56.7 [47.5, 65.0] |
| MG2 | 90.8 | 77.8 | 2.5 | 2.1 | +69.2 [60.0, 77.5] |
| No-Critic | 14.2 | — | 9.2 | 8.3 | +62.5 [51.7, 72.9] |

Robustness (ours): direction under flow 98.3, pose 97.9. Flow/pose agree with PCA verdicts 91-92% (13-model panel).
Context bootstrap: 30 contexts, 20,000 reps, numpy default_rng(0).

## Headline (one-seat references): ours minus model [95% CI]
minWM +0.4 [-14.2, 15.0] n.s.; MG3 matched +11.2 [-0.4, 23.3] n.s.; Yume +24.6 [15.0, 34.2]; WorldCam matched +25.8 [15.0, 35.8];
LingBot v2 +35.0 [24.2, 45.8]; Astra matched +42.5 [32.9, 51.7]; ABot +43.8 [33.8, 53.8]; MG2 +55.0 [44.6, 65.0].
No-Critic one-seat (computed 2026-12-08, pca8-seat rule as for the other ablations; paper1_revision/new_figs_tables/nocritic_oneseat.py):
control failure 85.8% (per-axis, 240; Default 1.2%), style 0.0, geom 2.5, reloc 1.2, conj 1.2, HF 17.5, legitimacy 8.3% (20/240) [conj rescored 2026-12-09; see ../CANONICAL_NUMBERS.md].
Paper uses the per-axis pair 1.2% -> 85.8% (user decision 2026-12-08); the submitted 0.4% -> 77.3% is old-protocol only.
