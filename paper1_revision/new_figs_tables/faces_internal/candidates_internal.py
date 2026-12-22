"""Candidate replacement rows for the face rows of the two internal (ablation) validation figures:
geometry_validation_fleet_internal.png (rows r12_BL, r03_BL, r03_L) and scene_validation_fleet_internal.png
(rows r26_FL, r19_B, r04_B). Same pools and thresholds as the original scripts (grids/eval/geom_fleet_reels.py
mode int: flagged p_uncanny>0.6, clean <0.15; scene_fleet_reels.py mode int: relocated <50, in-scene >200), our
variants only, excluding wet-lens contexts r11/r21, contexts already shown, and contexts with people near the camera.
Fixed seed; candidates are checked by eye for faces before use."""
import sys, numpy as np, cv2
sys.path.insert(0, str(__import__('pathlib').Path.home() / 'ARRWM/paper1_revision/new_figs_tables/validation'))
from val_common import EV, geom_strip, scn
import pandas as pd
g = pd.read_csv(EV / 'results_external_vlm.csv'); s = pd.read_csv(EV / 'fleet_scene_consensus.csv')
ours = lambda x: x[x.model.str.startswith('ours_')]
SKIP = {'r11', 'r21', 'r12', 'r03', 'r26', 'r19', 'r04', 'r10', 'r15', 'r16', 'r22'}   # wet lens, face rows, rows kept
ok = lambda x: x[~x.scene.str[:3].isin(SKIP)]
g, s = ok(ours(g)), ok(ours(s))
rng = np.random.RandomState(0)
def one_per_ctx(x, n):
    x = x.sample(frac=1, random_state=rng); return x[~x.scene.str[:3].duplicated()].head(n)
sets = {'geom_flag': [geom_strip(r.scene, r.model, r.p_uncanny) for r in one_per_ctx(g[g.p_uncanny > 0.6], 6).itertuples()],
        'geom_clean': [geom_strip(r.scene, r.model, r.p_uncanny) for r in one_per_ctx(g[g.p_uncanny < 0.15], 6).itertuples()],
        'scene_reloc': [scn.strip(r.scene, r.model, r.consensus_inl, True) for r in one_per_ctx(s[s.consensus_inl < 50], 6).itertuples()],
        'scene_keep': [scn.strip(r.scene, r.model, r.consensus_inl, False) for r in one_per_ctx(s[s.consensus_inl > 200], 6).itertuples()]}
for k, v in sets.items():
    cv2.imwrite(str(__import__('pathlib').Path(__file__).resolve().parent / f'cand_{k}.png'), np.concatenate(v, 0)); print(k, len(v))
