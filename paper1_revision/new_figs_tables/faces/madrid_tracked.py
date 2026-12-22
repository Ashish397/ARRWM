#!/usr/bin/env python3
"""Face rule: replacement for Figures/madrid_18813_2p5s.png (the old 3.6-6.0 s window shows people's faces).
Same ride (FrodoBots-2K ride_18813, front camera, 1024x576 @ 20 fps), window 23.5-26.0 s (no people except a few
far pedestrians a few pixels tall). Five 0.5 s chunks; in each, a 10x10 CoTracker2 grid is seeded on the chunk's
first frame and tracked to its last frame; arrows show net grid-point displacement (pixels, unscaled) drawn on the
first frame. Layout copied from the original: 1024x576 panels, 24 px header with the chunk time, 6 px separators.
CPU only. Writes madrid_18813_2p5s.png here."""
import sys, numpy as np, cv2, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
T0, NCH, FPS, CH = 23.5, 5, 20, 10
cap = cv2.VideoCapture(str(HERE / 'raw_18813/ride18813.mp4')); frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
model = torch.hub.load(str(Path.home() / '.cache/torch/hub/facebookresearch_co-tracker_main'), 'cotracker2', source='local').eval()
panels = []
for k in range(NCH):
    a = int(round((T0 + 0.5 * k) * FPS)); clip = np.stack(frames[a:a + CH + 1])
    v = torch.from_numpy(clip).permute(0, 3, 1, 2)[None].float()
    with torch.no_grad():
        tr, vis = model(v, grid_size=10)
    p0, p1, ok = tr[0, 0].numpy(), tr[0, -1].numpy(), vis[0, -1].numpy() > 0.5
    img = clip[0].copy()
    for (x0, y0), (x1, y1), o in zip(p0, p1, ok):
        if o:
            cv2.arrowedLine(img, (int(x0), int(y0)), (int(x1), int(y1)), (90, 255, 90), 3, cv2.LINE_AA, tipLength=0.25)
            cv2.circle(img, (int(x0), int(y0)), 3, (240, 190, 40), -1, cv2.LINE_AA)   # start dot, as in the original
    head = np.full((24, img.shape[1], 3), 24, np.uint8)
    t = T0 + 0.5 * k
    cv2.putText(head, f'{t:.1f}-{t + 0.5:.1f}s', (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    panels.append(np.concatenate([head, img], 0))
    print(k, a, 'visible', int(ok.sum()), 'median |d|', float(np.median(np.linalg.norm(p1 - p0, axis=1))))
sep = np.full((600, 6, 3), 20, np.uint8)
out = np.concatenate(sum([[p, sep] for p in panels], [])[:-1], 1)
cv2.imwrite(str(HERE / 'madrid_18813_2p5s.png'), cv2.cvtColor(out, cv2.COLOR_RGB2BGR)); print(out.shape)
