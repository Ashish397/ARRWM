#!/usr/bin/env python3
"""Replace the WorldPlay example rows (WorldPlay is no longer a baseline) in the three external validation-example
figures. All other rows are kept pixel-for-pixel; replacements were sampled (seed 0, candidates.py) from the same
flag thresholds over the original external pool minus WorldPlay, excluding contexts r11/r21, and checked by eye for
faces. Rows are re-sorted by score as in the original scripts. Writes figs here."""
import numpy as np, cv2
from val_common import *
B = Path.home() / 'ARRWM/paper1_revision/backups/Figures_before_20261208/appendix_validation'
def rows(im, starts):
    starts = starts + [im.shape[0]]; return [im[a:b] for a, b in zip(starts[:-1], starts[1:])]
g, s, d, hi, lo = pools()
gv = lambda m, sc: float(g[(g.model == m) & (g.scene == sc)].p_uncanny.iloc[0])
sv = lambda m, sc: float(s[(s.model == m) & (s.scene == sc)].consensus_inl.iloc[0])
dv = lambda m, sc: float(d[(d.model == m) & (d.scene == sc)].dino_drift.iloc[0])
# geometry: original rows (score, keep?) ; worldplay rows 0 and 2 dropped
im = cv2.imread(str(B / 'geometry_validation_fleet_external.png')); R = rows(im, [0, 232, 456, 688, 912, 1136])
orig = [(1.00, None), (1.00, R[1]), (0.99, None), (0.00, R[3]), (0.00, R[4]), (0.00, R[5])]
new = [(gv('astra', 'r23_FL'), geom_strip('r23_FL', 'astra', gv('astra', 'r23_FL'))),
       (gv('worldcam', 'r08_L'), geom_strip('r08_L', 'worldcam', gv('worldcam', 'r08_L')))]
L = [r for r in orig if r[1] is not None] + new; L.sort(key=lambda r: -r[0])
cv2.imwrite('geometry_validation_fleet_external.png', np.concatenate([r[1] for r in L], 0))
# scene relocation: worldplay row 1 dropped; ascending inliers
im = cv2.imread(str(B / 'scene_validation_fleet_external.png')); R = rows(im, [0, 232, 464, 696, 928, 1160])
orig = [(13, R[0]), (17, R[2]), (313, R[3]), (612, R[4]), (789, R[5])]
new = [(sv('astra', 'r22_BR'), scn.strip('r22_BR', 'astra', sv('astra', 'r22_BR'), True))]
L = orig + new; L.sort(key=lambda r: r[0])
cv2.imwrite('scene_validation_fleet_external.png', np.concatenate([r[1] for r in L], 0))
# style: worldplay rows 1 (flagged) and 3 (clean) dropped; descending drift
im = cv2.imread(str(B / 'style_validation_fleet_external.png')); R = rows(im, [0, 232, 464, 696, 928, 1160])
orig = [(0.944, R[0]), (0.893, R[2]), (0.365, R[4]), (0.122, R[5])]
new = [(dv('matrixgame', 'r00_L'), sty.strip('r00_L', 'matrixgame', dv('matrixgame', 'r00_L'), True)),
       (dv('yume', 'r02_FL'), sty.strip('r02_FL', 'yume', dv('yume', 'r02_FL'), False))]
L = orig + new; L.sort(key=lambda r: -r[0])
cv2.imwrite('style_validation_fleet_external.png', np.concatenate([r[1] for r in L], 0))
print('wrote 3 figures')
