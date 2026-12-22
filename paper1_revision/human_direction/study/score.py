#!/usr/bin/env python3
"""Score the human direction study. Rule fixed before labelling (human_study_design.md section 4, PREREGISTRATION.md).

    python3 score.py [labels_dir]      # default: labels/ next to this file; writes results/ inside labels_dir

1. Window label per axis: + forward / right (either strength), - backward / left, 0 not moving / not turning, ? can't tell.
2. People: sign accuracy on the moving axes of the check clips they answered; excluded below 80% once >= 10 answered.
   Excluded people's rollout labels are not used. Practice clips are never used.
3. Rollout sign per axis from its three primary window labels: + if >= 2 are +, - if >= 2 are -, else no clear motion.
   A rollout with a missing primary window (withdrawn for a face, or unlabelled) is reported and left out.
4. Human control pass: every commanded axis has the commanded rollout sign (diagonals: both); uncommanded axes unscored.
5. Per model: pass rate with 95% Wilson interval; by command and by command family.
6. Rollout agreement of the human verdict with the published PCA, flow and Pi3X verdicts (percent, Cohen's kappa).
   PCA: master.csv f_ctrl. Flow: checker_per_rollout.csv obey_flow (No Critic: flow_nocritic.csv, same sign rule),
   failing near-static rollouts (ORB). Pi3X: obey_pi3x with near-static failing; rollouts Pi3X cannot read count as fails
   (Table 7 convention) and are also reported excluded.
7. Default minus No Critic: context bootstrap (30 contexts, 20,000 resamples, rng 0).
8. Between people, on the 200 shared rollouts: window sign agreement per axis (percent, kappa) and agreement of the
   two independent rollout verdicts (primary set vs second set).
9. Also: can't-tell rate per model; human verdicts on ORB near-static rollouts; check-clip accuracy per person;
   strength answers by model and command family; windows withdrawn for faces.
"""
import json, sys
from math import sqrt
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; KEY = HERE / 'key'
LAB = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'labels'; OUT = LAB / 'results'; OUT.mkdir(exist_ok=True)
H = Path.home() / 'ARRWM'; AN = H / 'rebuttal/analysis'; NF = H / 'paper1_revision/new_figs_tables'
NEED = {'F': (1, 0), 'B': (-1, 0), 'L': (0, -1), 'R': (0, 1), 'FR': (1, 1), 'FL': (1, -1), 'BR': (-1, 1), 'BL': (-1, -1)}
FAMILY = {'F': 'forward', 'B': 'backward-containing', 'BL': 'backward-containing', 'BR': 'backward-containing',
          'L': 'pure turn', 'R': 'pure turn', 'FL': 'forward diagonal', 'FR': 'forward diagonal'}
NAME = {'ours_pca8': 'Default', 'ours_nocritic': 'No Critic', 'minwm': 'minWM', 'yume': 'Yume-1.5'}
SG = {'1': -1, '2': -1, '3': 0, '4': 1, '5': 1, 'U': np.nan}
STR = {'1': 2, '2': 1, '3': 0, '4': 1, '5': 2}
MIN_CHECKS, PASS = 10, 0.80
T = lambda s: s.astype(str).eq('True')

def wilson(k, n, z=1.959964):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))

def kappa(a, b, levels):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0: return np.nan
    po = np.mean(a == b); pe = sum(np.mean(a == v) * np.mean(b == v) for v in levels)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)

# ---- answers (last answer per person and item wins)
rec, first = {}, {}
for n, line in enumerate(open(LAB / 'answers.jsonl')):
    if line.strip():
        a = json.loads(line); k = (a['who'], a['id']); prev = rec.get(k)
        if a.get('q1') == 'face' and prev is not None and prev.get('q1') != 'face':
            continue          # face skip on a clip already answered: ignored, earlier answer stands
        first.setdefault(k, n); rec[k] = dict(a, first=first[k])
A = pd.DataFrame(rec.values())
items = pd.read_csv(KEY / 'items.csv'); anchors = pd.read_csv(KEY / 'anchors.csv')

# ---- 2. people and check clips
chk = A[A.role == 'anchor'].merge(anchors[['id', 'thr', 'turn']], on='id')
chk['s1'] = chk.q1.map(SG); chk['s2'] = chk.q2.map(SG)
people = []
for w, g in A.groupby('who'):
    c = chk[chk.who == w]
    hits = [(t == s) for t, s in zip(c.thr, c.s1) if t != 0] + [(t == s) for t, s in zip(c.turn, c.s2) if t != 0]
    acc = np.mean(hits) if hits else np.nan
    people.append(dict(who=w, answered=len(g), practice=int((g.role == 'practice').sum()), checks=len(c),
                       rollout_windows=int(g.role.isin(['primary', 'second']).sum()),
                       check_accuracy=round(100 * acc, 1) if hits else np.nan,
                       excluded=bool(len(c) >= MIN_CHECKS and acc < PASS),
                       median_s=round(g[g.role != 'practice'].ms.median() / 1000, 1)))
P = pd.DataFrame(people); P.to_csv(OUT / 'people.csv', index=False)
excl = set(P[P.excluded].who)

# ---- window labels
W = A[A.role.isin(['primary', 'second']) & ~A.who.isin(excl)].sort_values('first')
W = W.drop_duplicates(['id', 'role'], keep='first').merge(items, on='id')      # first valid labeller keeps a window
faces = W[W.q1 == 'face']; W = W[W.q1 != 'face'].copy()
withdrawn = set(A[(A.q1 == 'face') & A.id.isin(items.id)].id)
W['thr'] = W.q1.map(SG); W['turn'] = W.q2.map(SG)
W['thr_str'] = W.q1.map(STR); W['turn_str'] = W.q2.map(STR)

def verdicts(role):
    x = W[W.role == role]; rows = []
    for (m, s), g in x.groupby(['model', 'scene']):
        if len(g) < 3 or set(g.k) != {1, 2, 3} or g.id.isin(withdrawn).any(): continue
        d = g.cmd.iloc[0]; sign = {}
        for ax in ('thr', 'turn'):
            v = g[ax].values; sign[ax] = 1 if np.sum(v == 1) >= 2 else (-1 if np.sum(v == -1) >= 2 else 0)
        nt, ny = NEED[d]
        ok = (nt == 0 or sign['thr'] == nt) and (ny == 0 or sign['turn'] == ny)
        rows.append(dict(model=m, scene=s, cmd=d, thr_sign=sign['thr'], turn_sign=sign['turn'], human_pass=ok))
    return pd.DataFrame(rows)

V = verdicts('primary'); V2 = verdicts('second')
V.to_csv(OUT / 'rollout_verdicts.csv', index=False)

# ---- readout verdicts (6)
M = pd.read_csv(NF / 'master.csv')
src = (NF / 'readout_extra/readout_extra.py').read_text().split('# (1) No Critic')[0]
g_ = {'__name__': 're', '__file__': str(NF / 'readout_extra/readout_extra.py')}; exec(src, g_)
ok_fn, frame = g_['ok'], g_['frame']
cp = pd.read_csv(AN / 'flow/checker_per_rollout.csv'); fn = pd.read_csv(AN / 'flow/nocritic_20261209/flow_nocritic.csv')
fn['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(fn.window, fn.dir)]
R = []
for m in NAME:
    x = frame(m); st = x.static.values
    x['pca_pass'] = ~T(M[M.model == m].set_index('scene').loc[x.scene, 'f_ctrl']).values
    if m == 'ours_nocritic':
        f = fn.set_index('scene'); fl = np.array([ok_fn(d, f.loc[s, 'div_mean'], f.loc[s, 'yaw_mean']) for s, d in zip(x.scene, x.dir)])
    else:
        f = cp[cp.model == m].set_index('scene'); fl = (f.loc[x.scene, 'obey_flow'] == 1).values
    x['flow_pass'] = ~st & fl
    x['pi3x_readable'] = (x.status_pi3x == 'ok').values | st
    x['pi3x_pass'] = ~st & (x.obey_pi3x == 1).values
    x['static'] = st; x['model'] = m; R.append(x[['model', 'scene', 'static', 'pca_pass', 'flow_pass', 'pi3x_pass', 'pi3x_readable']])
R = pd.concat(R)
assert round(100 * R[R.model == 'ours_pca8'].pca_pass.mean(), 1) == 98.8 and round(100 * R[R.model == 'ours_pca8'].flow_pass.mean(), 1) == 98.3
VR = V.merge(R, on=['model', 'scene'], how='left')

# ---- 5. pass rates
rows = []
for m, g in VR.groupby('model'):
    k, n = int(g.human_pass.sum()), len(g); lo, hi = wilson(k, n)
    r = dict(model=NAME[m], rollouts_scored=n, human_pass=round(100 * k / n, 1), ci_lo=lo, ci_hi=hi,
             pca_pass_same_rollouts=round(100 * g.pca_pass.mean(), 1), flow_pass_same_rollouts=round(100 * g.flow_pass.mean(), 1),
             pi3x_pass_same_rollouts=round(100 * g.pi3x_pass.mean(), 1))
    for rd in ('pca', 'flow', 'pi3x'):
        h, o = g.human_pass.values, g[f'{rd}_pass'].values
        if rd == 'pi3x': r['pi3x_unreadable'] = int((~g.pi3x_readable).sum())
        r[f'agree_{rd}'] = round(100 * np.mean(h == o), 1); r[f'kappa_{rd}'] = round(kappa(h, o, (True, False)), 2)
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(OUT / 'pass_rates.csv', index=False)
fam = []
for (m, f_), g in VR.assign(family=VR.cmd.map(FAMILY)).groupby(['model', 'family']):
    k, n = int(g.human_pass.sum()), len(g); fam.append(dict(model=NAME[m], family=f_, n=n, human_pass=round(100 * k / n, 1), ci=wilson(k, n)))
for (m, d), g in VR.groupby(['model', 'cmd']):
    k, n = int(g.human_pass.sum()), len(g); fam.append(dict(model=NAME[m], family='command ' + d, n=n, human_pass=round(100 * k / n, 1), ci=wilson(k, n)))
pd.DataFrame(fam).to_csv(OUT / 'pass_by_command.csv', index=False)

# ---- 7. Default minus No Critic, context bootstrap
c = VR.assign(ctx=VR.scene.str[:3]).groupby(['model', 'ctx']).human_pass.mean().unstack(0)
diff = None
if {'ours_pca8', 'ours_nocritic'} <= set(c.columns):
    d = (c['ours_pca8'] - c['ours_nocritic']).dropna().values; rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
    diff = dict(diff=round(100 * d.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1), contexts=len(d))

# ---- 8. between people (shared rollouts)
two = W.pivot_table(index='id', columns='role', values=['thr', 'turn'], aggfunc='first').dropna()
between = {}
for ax in ('thr', 'turn'):
    a, b = two[(ax, 'primary')].values, two[(ax, 'second')].values
    between[f'window_{ax}_agree'] = round(100 * np.mean(a == b), 1) if len(a) else np.nan
    between[f'window_{ax}_kappa'] = round(kappa(a, b, (-1, 0, 1)), 2); between['windows_compared'] = len(a)
vv = V.merge(V2, on=['model', 'scene'], suffixes=('_1', '_2'))
between.update(rollouts_compared=len(vv), rollout_verdict_agree=round(100 * np.mean(vv.human_pass_1 == vv.human_pass_2), 1) if len(vv) else np.nan,
               rollout_verdict_kappa=round(kappa(vv.human_pass_1.values, vv.human_pass_2.values, (True, False)), 2) if len(vv) else np.nan)

# ---- 9. descriptive
ct = W.groupby('model').apply(lambda g: round(100 * np.mean(g.thr.isna() | g.turn.isna()), 1), include_groups=False).rename(index=NAME).to_dict()
ns_rows = {}
for m, g in VR[VR.static].groupby('model'):
    nt = g.cmd.map(lambda d: NEED[d][0]).values; ny = g.cmd.map(lambda d: NEED[d][1]).values
    nomo = ((nt == 0) | (g.thr_sign.values == 0)) & ((ny == 0) | (g.turn_sign.values == 0))
    ns_rows[NAME[m]] = dict(near_static=len(g), human_pass=round(100 * g.human_pass.mean(), 1), human_no_motion_on_commanded_axes=round(100 * nomo.mean(), 1))
strength = W.assign(family=W.cmd.map(FAMILY)).groupby(['model', 'family'])[['thr_str', 'turn_str']].mean().round(2).reset_index()
strength['model'] = strength.model.map(NAME); strength.to_csv(OUT / 'strength.csv', index=False)

summary = dict(people=P.to_dict('records'), excluded=sorted(excl), windows_withdrawn_face=len(withdrawn),
               rollouts_missing=int(items.groupby(['model', 'scene']).ngroups - len(V)), pass_rates=S.to_dict('records'),
               default_minus_nocritic=diff, between_people=between, cant_tell_pct=ct, near_static=ns_rows)
json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=str)
pd.set_option('display.width', 250)
print(P.to_string(index=False)); print(); print(S.to_string(index=False)); print()
print('Default minus No Critic:', diff); print('between people:', between); print("can't tell %:", ct); print('near-static:', ns_rows)
print('withdrawn (face):', len(withdrawn), ' rollouts without three valid primary windows:', summary['rollouts_missing'])
