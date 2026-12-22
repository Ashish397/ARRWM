import glob, sys, numpy as np, pandas as pd
A = '/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/out/af_es'
tags = sys.argv[1:]; ref = tags[1] if len(tags) > 1 else None
d = pd.concat([pd.read_csv(f) for t in tags for f in glob.glob(f'{A}/af_{t}_g*.csv')], ignore_index=True)
d['win'] = pd.cut(d.t_start_s, [-1, 15, 30, 45, 61], labels=['0-15 s', '15-30 s', '30-45 s', '45-60 s'])
pd.set_option('display.width', 200)
print('ACTION FOLLOWING: % of 3 s segments where the camera moved as commanded')
g = d.groupby('tag', sort=False)
print(pd.DataFrame({'pass %': (100*g.passed.mean()).round(1), 'segments': g.size(), 'rides': g.ride.nunique()}).to_string()); print()
print((100*d.pivot_table(index='tag', columns='win', values='passed', aggfunc='mean', observed=False, sort=False)).round(1).to_string()); print()
print('throttle-axis pass % / steer-axis pass %:')
print((100*g[['pass_thr','pass_steer']].agg(lambda s: s.dropna().astype(bool).mean())).round(1).to_string()); print()
P = d.groupby(['tag','ride']).passed.mean().unstack(0); rng = np.random.default_rng(0)
for t in tags:
    if t == ref or t not in P or ref not in P: continue
    x = (P[t]-P[ref]).dropna().values; bs = [rng.choice(x, len(x)).mean() for _ in range(10000)]
    print(f'{t} minus {ref}: {100*x.mean():+.1f} pts [95% CI {100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}] (n={len(x)} rides)')
# strength: motion along the commanded direction (div for throttle, yaw for steer), sign-corrected; larger = stronger response
c = d.cmd.str.strip('()').str.split(',', expand=True).astype(float); d['thr'], d['st'] = c[0], c[1]
d['thr_resp'] = np.where(d.thr != 0, d['div'] * np.sign(d.thr), np.nan)
d['st_resp'] = np.where(d.st != 0, d['yaw'] * np.sign(d.st), np.nan)
print(); print('response strength (mean motion in the commanded direction; div for throttle, yaw for steer):')
print(d.groupby('tag', sort=False)[['thr_resp', 'st_resp']].mean().round(4).to_string())
P2 = d.groupby(['tag','ride'])[['thr_resp','st_resp']].mean()
for t in tags:
    if t == ref: continue
    for k in ['thr_resp','st_resp']:
        try: x = (P2.loc[t][k] - P2.loc[ref][k]).dropna().values
        except KeyError: continue
        bs = [rng.choice(x, len(x)).mean() for _ in range(10000)]; base = P2.loc[ref][k].mean()
        print(f'{t} minus {ref} [{k}]: {x.mean():+.4f} ({100*x.mean()/base:+.0f}% of ref) [95% CI {np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]')
