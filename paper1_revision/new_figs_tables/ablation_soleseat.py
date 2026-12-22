#!/usr/bin/env python3
"""Ablation flags under the sole-seat rule (user decision 2026-12-09): each variant of ours, No Critic included, is our
family's only reference seat when it is scored, so no variant receives same-family support.
Relocation and HF come from grids/eval/out/final_flags_v2.csv (build_final_flags.py): relocation = best ORB inliers vs
6 original externals + real < 50 (consensus_inl); HF: B_v2 = median d_blur over {6 original externals, itself} - d_blur > 150.
Control (per-axis sign + ORB>600), style, geometry and conjuration are unchanged (master.csv; nocritic_oneseat.csv).
All rates over the 240 feature-valid rollouts. For Default the result equals the canonical (pca8-seat) flags.
Writes ablation_soleseat.csv (per rollout) and prints the table."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
F = pd.read_csv(Path.home() / 'ARRWM/grids/eval/out/final_flags_v2.csv'); F = F[F.feature_valid == True]
M = pd.read_csv(HERE / 'master.csv'); NC = pd.read_csv(HERE / 'nocritic_oneseat.csv'); NC['model'] = 'ours_nocritic'
ABL = ['ours_pca8', 'ours_pca4', 'ours_pca2', 'ours_16node', 'ours_4node', 'ours_noatok', 'ours_noadaln', 'ours_nocritic']
out = []
for m in ABL:
    b = (NC if m == 'ours_nocritic' else M[M.model == m])[['model', 'scene', 'f_ctrl', 'f_style', 'f_geom', 'f_conj']]
    f = F[F.model == m][['scene', 'consensus_inl', 'B_v2', 'f_scene', 'f_hf']]
    x = b.merge(f, on='scene', validate='one_to_one'); assert len(x) == 240, (m, len(x))
    x['f_reloc'] = (x.consensus_inl < 50); x['f_hf_new'] = (x.B_v2 > 150)
    assert (x.f_reloc == (x.f_scene == 1)).all() and (x.f_hf_new == (x.f_hf == 1)).all()
    x = x.drop(columns=['f_scene', 'f_hf']).rename(columns={'f_hf_new': 'f_hf', 'B_v2': 'B'})
    for c in ['f_ctrl', 'f_style', 'f_geom', 'f_conj']: x[c] = x[c].astype(bool)
    x['legit'] = ~(x.f_ctrl | x.f_style | x.f_geom | x.f_reloc | x.f_conj | x.f_hf)
    out.append(x)
A = pd.concat(out, ignore_index=True); A.to_csv(HERE / 'ablation_soleseat.csv', index=False)
T = A.groupby('model', sort=False)[['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'f_ctrl', 'legit']].mean().mul(100).round(1)
print(T.to_string())
# Default must equal the canonical flags
d = A[A.model == 'ours_pca8'].set_index('scene'); c = M[M.model == 'ours_pca8'].set_index('scene')
assert (d.f_reloc == c.f_reloc.astype(bool)).all() and (d.f_hf == c.f_hf.astype(bool)).all() and (d.legit == c.legit.astype(bool)).all()
print('Default identical to canonical flags')
