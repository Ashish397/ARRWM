#!/usr/bin/env python3
"""Threshold sweep + per-baseline leads (rebuttal/analysis/turnmatch/threshold_sweep_mg3m.py and threshold_sweep_leads.py)
with conjuration = branch A only: the 19 single-event branch-B flags are cleared from the assembled flag sets before
scoring. Outputs go to this folder; the original scripts and CSVs are untouched."""
from pathlib import Path
import pandas as pd
TMD = Path.home() / 'ARRWM/rebuttal/analysis/turnmatch'; HERE = Path(__file__).resolve().parent
src = (TMD / 'threshold_sweep_mg3m.py').read_text()
anchor = "for m in ['yume', 'abot', 'matrixgame']: SETS[m] = assemble(m, False)"
assert src.count(anchor) == 1
patch = anchor + """
_r = pd.read_csv(H / 'grids/eval/out/popin_fleet_all/popin_fleet_all.csv'); _B = set(zip(_r[(_r.flag == 1) & (_r.branch == 'B')].model, _r[(_r.flag == 1) & (_r.branch == 'B')].scene))
_n = 0
for _k, _o in SETS.items():
    _b = _k.split(' ')[0]; _hit = [(_b, s) in _B for s in _o.scene]
    if 'f_conj' in _o and any(_hit): _o.loc[_hit, 'f_conj'] = False; _n += sum(_hit)
print('branch-B flags cleared from assembled sets:', _n)
"""
src = src.replace(anchor, patch).replace("__file__", repr(str(TMD / 'threshold_sweep_mg3m.py')))
head, tail = src.split("rows = []")
g = {'__name__': 'sweepA'}; exec(head, g)
exec("rows = []" + tail.replace("TM / 'threshold_sweep_mg3matched.csv'", repr(str(HERE / 'threshold_sweep_mg3matched_branchA.csv'))), g)
g = {'__name__': 'sweepA_leads'}; exec(head, g)   # fresh rng, as threshold_sweep_leads.py does
leads = (TMD / 'threshold_sweep_leads.py').read_text().split("rows = []\")[0])")[1]
exec(leads.replace("TM / 'threshold_sweep_leads.csv'", repr(str(HERE / 'threshold_sweep_leads_branchA.csv'))), g)
