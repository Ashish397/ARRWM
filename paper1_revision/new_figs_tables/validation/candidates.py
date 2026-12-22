"""Render candidate replacement rows (fixed seed) for visual checks (faces, clarity)."""
import numpy as np, cv2
from val_common import *
g, s, d, hi, lo = pools(); rng = np.random.RandomState(0)
shown = {('worldplay','r20_R'),('matrixgame','r10_L'),('yume','r00_B'),('yume','r27_BL'),('astra','r29_BL'),
         ('worldcam','r06_FL'),('worldcam','r24_BR'),('minwm','r30_BR'),('minwm','r08_F'),('worldcam','r27_F'),
         ('worldcam','r19_L'),('worldcam','r13_FL'),('minwm','r08_R'),('astra','r14_B')}
nos = lambda x: x[[(m, sc) not in shown for m, sc in zip(x.model, x.scene)]]
sets = {'geom_flag': [geom_strip(r.scene, r.model, r.p_uncanny) for r in nos(g[g.p_uncanny > 0.6]).sample(5, random_state=rng).itertuples()],
        'scene_reloc': [scn.strip(r.scene, r.model, r.consensus_inl, True) for r in nos(s[s.consensus_inl < 50]).sample(4, random_state=rng).itertuples()],
        'style_flag': [sty.strip(r.scene, r.model, r.dino_drift, True) for r in nos(d[d.dino_drift >= hi]).sample(4, random_state=rng).itertuples()],
        'style_clean': [sty.strip(r.scene, r.model, r.dino_drift, False) for r in nos(d[d.dino_drift <= lo]).sample(4, random_state=rng).itertuples()]}
for k, v in sets.items():
    cv2.imwrite(f'cand_{k}.png', np.concatenate(v, 0)); print(k, len(v), v[0].shape)
