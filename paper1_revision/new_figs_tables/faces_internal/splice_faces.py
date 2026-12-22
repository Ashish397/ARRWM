"""Replace the rows with visible people in the two internal validation-example figures (face rule, CLAUDE.md).
Geometry (descending p_uncanny): drop r12_BL (4node), r03_BL (pca4), r03_L (noadaln); add r29_BL (4node) and
r24_B (4node) flagged, r09_F (noadaln) clean. Scene (ascending inliers): drop r26_FL (pca8), r19_B (pca4),
r04_B (noatok); add r08_R (4node) relocated, r18_F (noadaln) and r01_R (pca8) in-scene. Replacements come from
candidates_internal.py (seed 0, same pools and thresholds) and were checked by eye: no person in any frame.
Kept rows are copied pixel-for-pixel from the backup."""
import sys, numpy as np, cv2, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path.home() / 'ARRWM/paper1_revision/new_figs_tables/validation'))
from val_common import EV, geom_strip, scn
B = Path.home() / 'ARRWM/paper1_revision/backups/Figures_before_faces_20261210'
g = pd.read_csv(EV / 'results_external_vlm.csv'); s = pd.read_csv(EV / 'fleet_scene_consensus.csv')
gv = lambda m, sc: float(g[(g.model == m) & (g.scene == sc)].p_uncanny.iloc[0])
sv = lambda m, sc: float(s[(s.model == m) & (s.scene == sc)].consensus_inl.iloc[0])
rows = lambda im: [im[i * 220:(i + 1) * 220] for i in range(6)]
im = cv2.imread(str(B / 'geometry_validation_fleet_internal.png')); assert im.shape[0] == 1320; R = rows(im)
keep = [(0.82, R[2]), (0.00, R[4]), (0.00, R[5])]                      # r10_L, r15_B, r16_FR
new = [(gv(m, sc), geom_strip(sc, m, gv(m, sc))) for m, sc in [('ours_4node', 'r29_BL'), ('ours_4node', 'r24_B'), ('ours_noadaln', 'r09_F')]]
L = sorted(keep + new, key=lambda r: -r[0]); cv2.imwrite(str(Path(__file__).resolve().parent / 'geometry_validation_fleet_internal.png'), np.concatenate([r[1] for r in L], 0))
im = cv2.imread(str(B / 'scene_validation_fleet_internal.png')); assert im.shape[0] == 1320; R = rows(im)
keep = [(6, R[0]), (9, R[1]), (331, R[3])]                               # r21_F, r11_B, r22_BL
new = [(sv(m, sc), scn.strip(sc, m, sv(m, sc), sv(m, sc) < 50)) for m, sc in [('ours_4node', 'r08_R'), ('ours_noadaln', 'r18_F'), ('ours_pca8', 'r01_R')]]
L = sorted(keep + new, key=lambda r: r[0]); cv2.imwrite(str(Path(__file__).resolve().parent / 'scene_validation_fleet_internal.png'), np.concatenate([r[1] for r in L], 0))
print('wrote 2 figures', [r[0] for r in L])
