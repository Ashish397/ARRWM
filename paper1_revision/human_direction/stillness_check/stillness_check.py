"""Reviewer question: does the near-static rule (ORB/RANSAC inliers between first and 6-s frame > 600) agree with
people's 'not moving' answers? Uses the frozen human answers (primary windows, first valid labeller, face skips after
an answer ignored, as in score.py) on the 235 study rollouts, and the per-rollout static inlier counts
(grids/eval/fleet_static_inl.csv; No Critic: grids/eval/out/nocritic_final_eval.csv).
Human 'still' for a window: both questions answered 3 (not moving / not turning). Rollout: still in at least 2 of its
3 windows (the study's majority rule). Also 'commanded axes not moving': every commanded axis answered 3."""
import json, numpy as np, pandas as pd
from pathlib import Path
S = Path.home() / 'ARRWM/paper1_revision/human_direction/study'; E = Path.home() / 'ARRWM/grids/eval'
rec = {}
for l in open(S / 'labels/answers.jsonl'):
    a = json.loads(l); k = (a['id'], a['role']); p = rec.get(k)
    if p is not None:
        if a['who'] != p['who']: continue                       # first valid labeller keeps the window
        if a['q1'] == 'face' and p['q1'] != 'face': continue      # face skip after an answer is ignored
    rec[k] = a
A = pd.DataFrame(rec.values()); A = A[(A.role == 'primary') & (A.q1 != 'face')]
I = pd.read_csv(S / 'key/items.csv'); T = pd.read_csv(S / 'key/target_rollouts.csv')
X = A.merge(I, on='id').merge(T, on=['model', 'scene'])
NEED = {'F': (1, 0), 'B': (1, 0), 'L': (0, 1), 'R': (0, 1), 'FR': (1, 1), 'FL': (1, 1), 'BR': (1, 1), 'BL': (1, 1)}
X['still'] = (X.q1 == '3') & (X.q2 == '3')
X['cmd_still'] = [all(q == '3' for q, need in ((r.q1, NEED[r.cmd][0]), (r.q2, NEED[r.cmd][1])) if need) for r in X.itertuples()]
R = X.groupby(['model', 'scene']).agg(n=('still', 'size'), still=('still', 'sum'), cmd_still=('cmd_still', 'sum')).reset_index()
R['h_still'] = R.still >= 2; R['h_cmd_still'] = R.cmd_still >= 2
f = pd.read_csv(E / 'fleet_static_inl.csv')[['scene', 'model', 'static_inl']]
nc = pd.read_csv(E / 'out/nocritic_final_eval.csv')[['scene', 'static_inl']].assign(model='ours_nocritic')
R = R.merge(pd.concat([f, nc]), on=['model', 'scene'], how='left'); assert R.static_inl.notna().all() and len(R) == 235
R['orb_static'] = R.static_inl > 600
def auc(score, y):
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
rows = []
for name, g in [('all', R)] + list(R.groupby('model')):
    for lab in ['h_still', 'h_cmd_still']:
        y = g[lab].values; o = g.orb_static.values
        rows.append(dict(group=name, human_label=lab, rollouts=len(g), human_yes=int(y.sum()), orb_static=int(o.sum()),
                         both=int((y & o).sum()), orb_only=int((o & ~y).sum()), human_only=int((y & ~o).sum()),
                         agreement_pct=round(100 * (y == o).mean(), 1), auc_inliers=round(auc(g.static_inl.values, y), 3)))
out = pd.DataFrame(rows); out.to_csv('stillness_agreement.csv', index=False); R.to_csv('stillness_per_rollout.csv', index=False)
print(out.to_string(index=False))
