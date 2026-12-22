#!/usr/bin/env python3
"""Write videos.csv (model,window,dir,path,ctx) for the panel-A rollouts present on Isambard.
Usage: make_list.py OUT.csv model1,model2,...   (ours_<variant>, minwm, ..., matrixgame3, lingbot)"""
import sys
from pathlib import Path

MINWM_SWAP = {'L': 'R', 'R': 'L', 'FL': 'FR', 'FR': 'FL', 'BL': 'BR', 'BR': 'BL'}
ROOT = Path('/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/inputs')
NEW = Path('/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal')
DIRS = ['F', 'FR', 'R', 'BR', 'B', 'BL', 'L', 'FL']
CTX = {'minwm': 13, 'worldcam': 65, 'astra': 4, 'matrixgame': 1, 'worldplay': 1, 'yume': 1,
       'matrixgame3': 1, 'lingbot1': 1, 'lingbot2': 1, 'abot': 1}


def path(model, w, d):
    if model.startswith('ours_'):
        v = model[5:]
        for sub in ('tiles_new', 'tiles'):  # same preference as flow_checker.video_path
            p = ROOT / 'ours' / sub / f'r{w:02d}_{d}__{v}.mp4'
            if p.exists():
                return p, 12
        return None, 12
    if model == 'matrixgame3':
        p = NEW / 'matrixgame3/out/A_matrixgame3' / f'matrixgame3_r{w:02d}_{d}.mp4'
    elif model == 'abot':
        p = NEW / 'abot/out/A_abot' / f'abot_r{w:02d}_{d}.mp4'
    elif model in ('lingbot1', 'lingbot2'):
        p = NEW / 'lingbot/out' / f'A_{model}' / f'{model}_r{w:02d}_{d}.mp4'
    else:
        # local minWM copies have lateral labels swapped vs the files the paper scored (coordinator, 2026-10-24):
        # file L holds the R rollout, FL<->FR, BL<->BR.  Map the true command to the file that holds it.
        fd = MINWM_SWAP.get(d, d) if model == 'minwm' else d
        p = ROOT / 'baselines' / f'A_{model}' / f'{model}_r{w:02d}_{fd}.mp4'
    return (p if p.exists() else None), CTX[model]


def main():
    out, models = sys.argv[1], sys.argv[2].split(',')
    n = miss = 0
    with open(out, 'w') as f:
        f.write('model,window,dir,path,ctx\n')
        # interleave models so every shard and every partial run covers all models evenly
        for w in range(32):
            for d in DIRS:
                for m in models:
                    p, c = path(m, w, d)
                    if p is None:
                        miss += 1
                        continue
                    f.write(f'{m},{w},{d},{p},{c}\n')
                    n += 1
    print(f'{n} videos, {miss} missing')


if __name__ == '__main__':
    main()
