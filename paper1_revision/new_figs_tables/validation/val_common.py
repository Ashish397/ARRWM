"""Shared helpers for replacing the WorldPlay rows of the three external validation-example figures.
Rows are rendered with the original scripts' own strip() functions (grids/eval/{scene,style}_fleet_reels.py);
geometry uses the same layout with the label format of the submitted figure ('p_uncanny=.. -> FLAGGED (corruption)')."""
import sys, numpy as np, cv2, pandas as pd
from pathlib import Path
EV = Path.home() / 'ARRWM/grids/eval'; sys.path.insert(0, str(EV))
import fleet_common as fc, scene_fleet_reels as scn, style_fleet_reels as sty
PAPER = Path.home() / 'ARRWM/paper1_revision/ActionForcing/Figures/appendix_validation'
EXT = ['astra', 'matrixgame', 'minwm', 'worldcam', 'yume']           # original external pool minus WorldPlay
DROP = {'r11', 'r21'}                                                 # the two contexts dropped everywhere

def geom_strip(scene, model, p):
    s = sty.strip(scene, model, 0.0, p > 0.6)                         # same frames/layout as every reel
    band = np.full((30, s.shape[1], 3), 22, np.uint8)
    tag = 'FLAGGED (corruption)' if p > 0.6 else 'clean'
    cv2.putText(band, f"{model}_{scene}   p_uncanny={p:.2f}  ->  {tag}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (80, 80, 255) if p > 0.6 else (120, 255, 120), 1)
    s[:30] = band; return s

def pools():
    g = pd.read_csv(EV / 'results_external_vlm.csv')
    s = pd.read_csv(EV / 'fleet_scene_consensus.csv')
    d = pd.read_csv(EV / 'out/fleet_dino.csv'); de = d[~d.model.str.startswith('ours_')]
    hi_thr, lo_thr = de.dino_drift.quantile(0.85), de.dino_drift.quantile(0.30)   # thresholds as in the submitted figure (pool incl. WorldPlay)
    keep = lambda x: x[x.model.isin(EXT) & ~x.scene.str[:3].isin(DROP)]
    return keep(g), keep(s), keep(d), hi_thr, lo_thr
