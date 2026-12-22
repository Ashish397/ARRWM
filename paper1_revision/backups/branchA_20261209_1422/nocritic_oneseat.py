#!/usr/bin/env python3
"""No-Critic under the canonical one-seat rule (pca8 holds our family's seat, as in grids/eval/out/legit_v2_scored.csv):
relocation = nocritic_reloc_v2.csv reloc_fam (best ORB inliers vs 6 externals + real + pca8 < 50);
HF = median d_blur over {6 externals, ours_pca8} (fleet_hf.csv) minus No-Critic d_blur (nocritic_final_eval.csv) > 150;
style/geom from nocritic_legit.csv; conj from the branch-B rerun (nocritic_conj_rerun_branchB); control = per-axis PCA + ORB>600 (master.csv). 240 feature-valid rollouts.
First checks the HF recipe reproduces legit_v2_scored f_hf_v2 for every other ablation."""
from pathlib import Path
import numpy as np, pandas as pd
O = Path.home() / 'ARRWM/grids/eval/out'; HERE = Path(__file__).resolve().parent
EXT = ['astra', 'matrixgame', 'minwm', 'worldcam', 'worldplay', 'yume']
hf = pd.read_csv(O / 'fleet_hf.csv'); D = hf.pivot(index='scene', columns='model', values='d_blur')
med7 = D[EXT + ['ours_pca8']].median(axis=1)
L = pd.read_csv(O / 'legit_v2_scored.csv')
for m in ['ours_pca4', 'ours_pca2', 'ours_16node', 'ours_4node', 'ours_noatok', 'ours_noadaln']:
    x = L[L.model == m].merge(hf[hf.model == m][['scene', 'd_blur']], on='scene')
    rec = (x.scene.map(med7) - x.d_blur) > 150
    print(f'HF recipe check {m:13} agreement {(rec == x.f_hf_v2.astype(bool)).mean():.3f}')
nl = pd.read_csv(O / 'nocritic_legit.csv'); nl = nl[nl.feature_valid.astype(bool)]
rl = pd.read_csv(O / 'nocritic_reloc_v2.csv'); fe = pd.read_csv(O / 'nocritic_final_eval.csv')
x = nl.merge(rl[['scene', 'reloc_fam']], on='scene').merge(fe[['scene', 'd_blur']], on='scene')
M = pd.read_csv(HERE / 'master.csv'); c = M[M.model == 'ours_nocritic'][['scene', 'f_ctrl']]
x = x.merge(c, on='scene'); assert len(x) == 240
x['f_hf'] = (x.scene.map(med7) - x.d_blur) > 150; x['f_reloc'] = x.reloc_fam.astype(bool)
x['f_style'] = x.style_flag.astype(bool); x['f_geom'] = x.geom_flag.astype(bool); x['f_conj'] = x.conj_flag.astype(bool)
# Conjuration re-scored 2026-12-09 with the canonical detector configuration (branch B on, as for every other model;
# grids/eval/nocritic_conj_rerun.py --branch-b). Replaces conj_flag from nocritic_legit.csv (settings not recorded).
CJ = pd.read_csv(O / 'nocritic_conj_rerun_branchB/popin_fleet_all.csv'); CJ = CJ[CJ.model == 'nocritic'].set_index('scene').flag
x['f_conj'] = x.scene.map(CJ).astype(bool)
x['legit'] = ~(x.f_ctrl | x.f_style | x.f_geom | x.f_reloc | x.f_conj | x.f_hf)
r = {k: round(100 * x[k].mean(), 1) for k in ['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'f_ctrl', 'legit']}
print('No-Critic one-seat (pca8 seat):', r)
x[['scene', 'f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'f_ctrl', 'legit']].to_csv(HERE / 'nocritic_oneseat.csv', index=False)
