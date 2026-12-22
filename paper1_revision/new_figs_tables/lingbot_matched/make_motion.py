#!/usr/bin/env python3
"""motion.csv with LingBot v2's six turning commands replaced by the Dec-19 turn-matched clips (L 0.6, R 1.2 deg/frame),
g0..g7 from the matched clips' head-to-head readout (rebuttal/analysis/turnmatch/lingbot_dec19/score/shard_all/h2h.csv).
Contexts r11 and r21 dropped as in master.csv. Writes motion_lingbot_matched.csv here."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; NF = HERE.parent
LB = Path.home() / 'ARRWM/rebuttal/analysis/turnmatch/lingbot_dec19/score/shard_all/h2h.csv'
MO = pd.read_csv(NF / 'motion.csv'); h = pd.read_csv(LB)
h['scene'] = [f'r{w:02d}_{d}' for w, d in zip(h.window, h.dir)]; h = h[~h.scene.str[:3].isin(['r11', 'r21'])].drop_duplicates('scene')
G = [f'g{i}' for i in range(8)]
new = pd.DataFrame(dict(model='lingbot2', name='LingBot v2', scene=h.scene, dir=h.dir, matched=True)); new[G] = h[G].values
old = MO[MO.model == 'lingbot2']; keep = old[old.dir.isin(['F', 'B'])]
lb = pd.concat([keep, new], ignore_index=True); assert len(lb) == 240, len(lb)
M = pd.read_csv(HERE / 'master_lingbot_matched.csv'); m = M[M.model == 'lingbot2'].set_index('scene')
assert (abs(lb.set_index('scene').g0 - m.g0) < 1e-3).all() and (abs(lb.set_index('scene').g1 - m.g1) < 1e-3).all()
pd.concat([MO[MO.model != 'lingbot2'], lb], ignore_index=True).to_csv(HERE / 'motion_lingbot_matched.csv', index=False); print('ok', len(lb))
