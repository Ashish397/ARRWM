#!/usr/bin/env python3
"""Threshold sweep + per-baseline leads (rebuttal/analysis/turnmatch/threshold_sweep_mg3m.py, threshold_sweep_leads.py) with
(1) conjuration = branch A only (19 single-event branch-B flags cleared) and (2) the left-recalibrated Astra (x0.85) and
Matrix-Game 3.0 (0.040) L/FL/BL clips swapped in (rebuttal/analysis/turnmatch/build_left.py). Originals untouched. WorldCam (0.30) L/FL/BL also swapped in (this copy, 2026-12-09)."""
from pathlib import Path
TMD = Path.home() / 'ARRWM/rebuttal/analysis/turnmatch'; HERE = Path(__file__).resolve().parent
src = (TMD / 'threshold_sweep_mg3m.py').read_text().replace("__file__", repr(str(TMD / 'threshold_sweep_mg3m.py')))
left = (TMD / 'build_left.py').read_text()
frag = left[left.index("SC = {"):left.index("show = [")].replace("rows = []", "_lrows = []").replace("rows.append", "_lrows.append")
anchor = "for m in ['yume', 'abot', 'matrixgame']: SETS[m] = assemble(m, False)\n"
assert src.count(anchor) == 1
patch = anchor + """_r = pd.read_csv(H / 'grids/eval/out/popin_fleet_all/popin_fleet_all.csv'); _rb = _r[(_r.flag == 1) & (_r.branch == 'B')]
_B = set(zip(_rb.model, _rb.scene)); _n = 0
for _k, _o in SETS.items():
    _b = _k.split(' ')[0]; _hit = [(_b, s) in _B for s in _o.scene]
    if 'f_conj' in _o and any(_hit): _o.loc[_hit, 'f_conj'] = False; _n += sum(_hit)
print('branch-B flags cleared:', _n)
""" + frag + """for _m in ['astra', 'matrixgame3', 'worldcam']: SETS[f'{_m} (matched)'] = SETS[f'{_m} (matched, left re-cal)']
print('left re-cal sets swapped in')
"""
src = src.replace(anchor, patch)
key = "rows = []\nSTRICT"; assert src.count(key) == 1
head, tail = src.split(key)
g = {'__name__': 'sweepAL'}; exec(head, g)
exec(key + tail.replace("TM / 'threshold_sweep_mg3matched.csv'", repr(str(HERE / 'threshold_sweep_mg3matched_branchA_left_wc.csv'))), g)
leads = (TMD / 'threshold_sweep_leads.py').read_text().split('.split("rows = []")[0])')[1]
g = {'__name__': 'sweepAL_leads'}; exec(head, g)   # fresh rng, as threshold_sweep_leads.py does
exec(leads.replace("TM / 'threshold_sweep_leads.csv'", repr(str(HERE / 'threshold_sweep_leads_branchA_left_wc.csv'))), g)
