#!/usr/bin/env python3
"""Conjuration = branch A only for every model (user decision 2026-12-09). The July fleet (our variants, minWM, other
July baselines) was scored with branch B on; everything scored later (turn-matched clips, LingBot v2, ABot, MG3) with the
released code (USE_BRANCH_B = False). All 19 branch-B flags in grids/eval/out/popin_fleet_all/popin_fleet_all.csv are
single-event rollouts, so dropping them gives the branch-A verdict exactly. Updates master.csv in place (backup kept)."""
from pathlib import Path
import pandas as pd
H = Path.home() / 'ARRWM'; HERE = Path(__file__).resolve().parent.parent
r = pd.read_csv(H / 'grids/eval/out/popin_fleet_all/popin_fleet_all.csv'); b = r[(r.flag == 1) & (r.branch == 'B')]
assert (b.n_events == 1).all()
M = pd.read_csv(HERE / 'master.csv'); key = set(zip(b.model, b.scene))
hit = [(m, s) in key for m, s in zip(M.model, M.scene)]
assert M.loc[hit, 'f_conj'].astype(bool).all()
L = lambda M: M.dropna(subset=['legit']).assign(legit=lambda d: d.legit.astype(str).eq('True')).groupby('model').legit.mean().mul(100).round(1)
before = L(M)
M.loc[hit, 'f_conj'] = False
q = ['f_ctrl', 'f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf']
ok = M[q].notna().all(axis=1)
M.loc[ok, 'legit'] = ~M.loc[ok, q].astype(bool).any(axis=1)
M.to_csv(HERE / 'master.csv', index=False)
after = L(pd.read_csv(HERE / 'master.csv'))
print('dropped', sum(hit), 'branch-B flags'); print(pd.DataFrame({'before': before, 'after': after}).to_string())
