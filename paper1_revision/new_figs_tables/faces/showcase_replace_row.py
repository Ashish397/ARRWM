#!/usr/bin/env python3
"""Face rule: replace row 2 (Default r04_B, a child's face is visible) of pca8_showcase_2.png with Default r17_B
(backward, legitimate, no people in any frame). Same layout: 8 tiles of 300x161 px from x=160, image rows y=200..360,
frames [11,12,28,44,60,74,90,106] (matched to the old row's tiles); header strip and label panel kept, with the scene
label redrawn. Writes figs/pca8_showcase_2.png."""
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2
from PIL import Image
HERE = Path(__file__).resolve().parent.parent
SRC = Path.home() / 'ARRWM/paper1_revision/backups/Figures_before_20261208/pca8_showcase_2.png'
im = np.asarray(Image.open(SRC).convert('RGB')).copy()
v = iio.imread(Path.home() / 'ARRWM/grids/eval/tiles_new/r17_B__pca8.mp4')
for k, f in enumerate([11, 12, 28, 44, 60, 74, 90, 106]):
    x0 = 160 + k * 300; w = min(300, im.shape[1] - x0)
    im[200:361, x0:x0 + w] = np.asarray(Image.fromarray(v[f]).resize((300, 161), Image.BILINEAR))[:, :w]
im[262:280, 0:160] = (35, 60, 35)
cv2.putText(im, 'r17_B', (8, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
Image.fromarray(im).save(HERE / 'figs/pca8_showcase_2.png'); print('wrote')
