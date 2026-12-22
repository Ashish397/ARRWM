"""Two-point dose-response for Default (ours_pca8) without new generation: the benchmark commands have component size
0.5 (pure F, B, L, R) or 0.354 (each component of a diagonal). Independent of the training readout:
(1) Pi3X camera pose (rebuttal/analysis/pose/pose_panelA_combined.csv): yaw (deg over 6 s) on the turn axis, forward
    translation (scale-free, so only within-scene ratios are meaningful) on the throttle axis, signed toward the command;
(2) people (human study, primary windows): 'fast/sharp' (1 or 5) vs 'slow/gentle' (2 or 4) on the commanded axis.
240 feature-valid rollouts (wet-lens contexts r11, r21 excluded); pose only where Pi3X status is ok."""
import json, numpy as np, pandas as pd
from pathlib import Path
H = Path.home() / 'ARRWM'
p = pd.read_csv(H / 'rebuttal/analysis/pose/pose_panelA_combined.csv')
p = p[(p.model == 'ours_pca8') & ~p.window.isin([11, 21])]
SG = {'F': (1, 0), 'B': (-1, 0), 'L': (0, -1), 'R': (0, 1), 'FL': (1, -1), 'FR': (1, 1), 'BL': (-1, -1), 'BR': (-1, 1)}
p['thr_cmd'] = p.dir.map(lambda d: SG[d][0]); p['turn_cmd'] = p.dir.map(lambda d: SG[d][1])
ok = p[p.status_pi3x == 'ok'].copy()
print('Pi3X readable:', len(ok), 'of', len(p))
# yaw sign: check on pure L/R which sign corresponds to right
print('median yaw_pi3x, R:', round(ok[ok.dir == 'R'].yaw_pi3x.median(), 2), ' L:', round(ok[ok.dir == 'L'].yaw_pi3x.median(), 2))
ok['turn_toward'] = ok.yaw_pi3x * ok.turn_cmd          # degrees turned toward the commanded side (positive yaw = right)
ok['fwd_toward'] = ok.fwd_pi3x * ok.thr_cmd
rows = []
for d in ['L', 'R', 'FL', 'FR', 'BL', 'BR']:
    g = ok[ok.dir == d]; rows.append(dict(axis='turn', command=d, size=0.5 if len(d) == 1 else 0.354, n=len(g),
        median=round(g.turn_toward.median(), 1), mean=round(g.turn_toward.mean(), 1)))
for d in ['F', 'B', 'FL', 'FR', 'BL', 'BR']:
    g = ok[ok.dir == d]; rows.append(dict(axis='throttle', command=d, size=0.5 if len(d) == 1 else 0.354, n=len(g),
        median=round(g.fwd_toward.median(), 4), mean=round(g.fwd_toward.mean(), 4)))
T = pd.DataFrame(rows); print(T.to_string(index=False))
# pooled ratio diagonal / pure, per side, by median
def ratio(axis, pure, diag):
    a = T[(T.axis == axis) & T.command.isin(pure)]['median'].mean(); b = T[(T.axis == axis) & T.command.isin(diag)]['median'].mean()
    return round(b / a, 2)
print('pose ratio diagonal/pure (commanded ratio 0.71): turn left', ratio('turn', ['L'], ['FL', 'BL']), 'right', ratio('turn', ['R'], ['FR', 'BR']),
      '| throttle fwd', ratio('throttle', ['F'], ['FL', 'FR']), 'back', ratio('throttle', ['B'], ['BL', 'BR']))
T.to_csv('pose_two_point.csv', index=False)
# people: strength on commanded axis
S = H / 'paper1_revision/human_direction/study'
rec = {}
for l in open(S / 'labels/answers.jsonl'):
    a = json.loads(l); k = (a['id'], a['role']); q = rec.get(k)
    if q is not None and (a['who'] != q['who'] or (a['q1'] == 'face' and q['q1'] != 'face')): continue
    rec[k] = a
A = pd.DataFrame(rec.values()); A = A[(A.role == 'primary') & (A.q1 != 'face')]
X = A.merge(pd.read_csv(S / 'key/items.csv'), on='id').merge(pd.read_csv(S / 'key/target_rollouts.csv'), on=['model', 'scene'])
X = X[X.model == 'ours_pca8']
out = []
for axis, q, strong, weak in [('turn', 'q2', {'1', '5'}, {'2', '4'}), ('throttle', 'q1', {'1', '5'}, {'2', '4'})]:
    for kind, cmds in [('pure', ['L', 'R'] if axis == 'turn' else ['F', 'B']), ('diagonal', ['FL', 'FR', 'BL', 'BR'])]:
        g = X[X.cmd.isin(cmds)][q]; moving = g.isin(strong | weak)
        out.append(dict(axis=axis, kind=kind, windows=len(g), seen_moving=int(moving.sum()),
                        strong_of_moving_pct=round(100 * g.isin(strong).sum() / max(1, moving.sum()), 1)))
O = pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv('people_strength.csv', index=False)
