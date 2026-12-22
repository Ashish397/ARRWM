"""Summarise action_follow CSVs: pass rate per model, per time window, per command; plus the per-ride command sequences
for the video overlay (Dec-10)."""
import glob, json, sys, numpy as np, pandas as pd, torch
from pathlib import Path
A = Path('/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis')
d = pd.concat([pd.read_csv(f) for f in glob.glob(str(A / 'out/af/af_g*.csv'))], ignore_index=True)
d.to_csv(A / 'out/af/action_follow_all.csv', index=False)
d['win'] = pd.cut(d.t_start_s, [-1, 15, 30, 45, 61], labels=['0-15 s', '15-30 s', '30-45 s', '45-60 s'])
pd.set_option('display.width', 200)
print('ACTION FOLLOWING: % of 3 s segments where the camera moved as commanded (per-axis sign rule; first chunk skipped)')
print((100 * d.groupby('tag').passed.mean()).round(1).to_string()); print()
print((100 * d.pivot_table(index='tag', columns='win', values='passed', aggfunc='mean', observed=False)).round(1).to_string()); print()
print((100 * d.pivot_table(index='tag', columns='cmd', values='passed', aggfunc='mean')).round(1).to_string()); print()
print('throttle axis pass / steer axis pass:')
print((100 * d.groupby('tag')[['pass_thr', 'pass_steer']].agg(lambda s: s.dropna().astype(bool).mean())).round(1).to_string())
# paired per ride: model minus A5.1G4
rs = [t for t in d.tag.unique() if t.startswith('rs')]
P = d[d.tag.isin(rs)].groupby(['tag', 'ride']).passed.mean().unstack(0)
if 'rs800_cg1a51g4' in P:
    rng = np.random.default_rng(0)
    for t in P:
        if t == 'rs800_cg1a51g4': continue
        x = (P[t] - P['rs800_cg1a51g4']).dropna().values; bs = [rng.choice(x, len(x)).mean() for _ in range(10000)]
        print(f'{t} minus rs800_cg1a51g4: {100*x.mean():+.1f} pts [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}] (n={len(x)} rides)')
seqs = {}
for f in sorted((A / 'out/long/rs800_cg1a51g4').glob('*_long.pt')):
    r = torch.load(f, map_location='cpu', weights_only=False); seqs[r['context_id']] = r['action_seq']
json.dump(seqs, open(A / 'out/af/randseg_sequences.json', 'w'))
