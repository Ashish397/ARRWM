#!/usr/bin/env python3
"""Turn and forward/backward motion over time within each rollout (Farneback affine fit, flow_checker.measure method,
frame pairs 0.125 s apart), for the 235 rollouts of the human direction study. Per second of generated video:
turn toward the commanded side (= -shift * commanded turn sign) and forward/backward toward the commanded side
(= divergence * commanded throttle sign). Writes per_pair.csv and by_second.csv here."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd
H = Path.home() / 'ARRWM'; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(H / 'rebuttal/analysis/flow')); import flow_checker as fc
NEED = {'F': (1, 0), 'B': (-1, 0), 'L': (0, -1), 'R': (0, 1), 'FR': (1, 1), 'FL': (1, -1), 'BR': (-1, 1), 'BL': (-1, -1)}

def run(r):
    cv2.setNumThreads(1)
    frames, fps = fc.read_gray(r['path'], r['ctx']); stride = max(1, int(round(fc.PAIR_DT * fps))); dt = stride / fps
    out = []
    for i in range(0, len(frames) - stride, stride):
        fl = cv2.calcOpticalFlowFarneback(frames[i], frames[i + stride], None, 0.5, 4, 21, 3, 5, 1.1, 0)
        pu, pv, ir = fc.affine_fit(fl)
        out.append(dict(model=r['model'], scene=r['scene'], cmd=r['cmd'], t=(i + stride / 2) / fps,
                        yaw=float(-pu[0] / dt), div=float((pu[1] + pv[2]) / dt)))
    return out

if __name__ == '__main__':
    X = pd.read_csv(H / 'paper1_revision/human_direction/clip_index.csv')
    T = pd.read_csv(H / 'paper1_revision/human_direction/study/key/target_rollouts.csv')
    X = X.merge(T, on=['model', 'scene'])
    with ProcessPoolExecutor(16) as ex:
        P = pd.DataFrame([row for rows in ex.map(run, X.to_dict('records')) for row in rows])
    P['turn_need'] = P.cmd.map(lambda d: NEED[d][1]); P['thr_need'] = P.cmd.map(lambda d: NEED[d][0])
    P['turn_toward'] = P['yaw'] * P['turn_need']; P['thr_toward'] = P['div'] * P['thr_need']
    P['second'] = np.floor(P.t).astype(int) + 1
    P.to_csv(HERE / 'per_pair.csv', index=False)
    P['group'] = np.where(P.cmd.isin(['FL', 'FR', 'BL', 'BR']), 'diagonal', np.where(P.cmd.isin(['L', 'R']), 'pure turn', 'straight'))
    S = P[P.group != 'straight'].groupby(['model', 'group', 'cmd', 'second']).agg(
        turn_toward=('turn_toward', 'median'), thr_toward=('thr_toward', 'median')).round(3).reset_index()
    S.to_csv(HERE / 'by_second.csv', index=False)
    pd.set_option('display.width', 220)
    for m in ['ours_pca8', 'minwm', 'yume']:
        s = S[S.model == m]
        print(m, '| turn toward the commanded side, median per second (flow units)')
        print(s.pivot_table(index=['group', 'cmd'], columns='second', values='turn_toward').round(2).to_string()); print()
