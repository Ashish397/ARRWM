#!/usr/bin/env python3
"""Build the human direction study (design: reviews/icml_v22_20261209/human_study_design.md, fixed 2026-12-09).

Writes study/site/clips/<id>.mp4 (served, random ids) and study/key/ (never served):
  items.csv     every rollout window: id, model, scene, cmd, window k, frames, shared-subset flag
  anchors.csv   real-footage check windows (30) and practice windows (10) with the agreed true signs
Sample: Default (ours_pca8) and No Critic all 240; Yume-1.5 and minWM the same 20 of the 30 contexts
(numpy default_rng(0)), 160 each. Shared subset: 200 rollouts stratified by model and command (rng 1).
Windows: last 16 generated frames of each third of the N generated frames (k = 1, 2, 3).
Clips: generated frames only, centre-cropped to 26:15 and scaled to 832x480, 16 fps, H.264, no audio.
Real-footage windows: 1.0 s starting at chunk k (0.6 s grid) of the App. B clips shared by all three labellers,
lying wholly inside chunks k, k+1 on which all three agree on the sign of throttle and turn (labellers_abc.py
loading); resampled to 16 fps. Those clips passed the YuNet face screen when they were cut (prepare_clips.py)."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; H = Path.home() / 'ARRWM'; HL = H / 'rebuttal/human_labels'
ST = HERE / 'study'; CL = ST / 'site/clips'; KEY = ST / 'key'
W, HGT, AR = 832, 480, 26 / 15
NEED = {'F': (1, 0), 'B': (-1, 0), 'L': (0, -1), 'R': (0, 1), 'FR': (1, 1), 'FL': (1, -1), 'BR': (-1, 1), 'BL': (-1, -1)}

def windows(n):
    return [(round(k * n / 3) - 16, round(k * n / 3) - 1) for k in (1, 2, 3)]

def vf(w, h, extra=''):
    if w / h > AR: crop = f'crop={int(round(h * AR / 2) * 2)}:{h}'
    else: crop = f'crop={w}:{int(round(w / AR / 2) * 2)}'
    return f'{extra}{crop},scale={W}:{HGT}:flags=area,setsar=1,format=yuv420p'

def probe(p):
    o = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height',
                        '-of', 'csv=p=0', str(p)], capture_output=True, text=True).stdout.strip().split(',')
    return int(o[0]), int(o[1])

def cut_frames(src, a, b, out):   # frames a..b inclusive of the source, played at 16 fps
    w, h = probe(src)
    f = vf(w, h, f"select='between(n\\,{a}\\,{b})',setpts=N/16/TB,")
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(src), '-vf', f, '-r', '16', '-frames:v', '16', '-an',
                    '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-movflags', '+faststart', str(out)], check=True)

def cut_time(src, t0, out):       # 1.0 s from t0, resampled to 16 fps
    w, h = probe(src)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t0:.3f}', '-i', str(src), '-t', '1.0',
                    '-vf', vf(w, h, 'fps=16,'), '-frames:v', '16', '-an', '-c:v', 'libx264', '-crf', '18',
                    '-preset', 'medium', '-movflags', '+faststart', str(out)], check=True)

def rollout_items():
    X = pd.read_csv(HERE / 'clip_index.csv'); X['ctx_w'] = X.scene.str[1:3].astype(int)
    ctxs = sorted(X.ctx_w.unique()); assert len(ctxs) == 30
    base20 = sorted(np.random.default_rng(0).choice(ctxs, 20, replace=False).tolist())
    X = X[X.model.isin(['ours_pca8', 'ours_nocritic']) | X.ctx_w.isin(base20)].copy()
    assert X.groupby('model').size().to_dict() == {'minwm': 160, 'ours_nocritic': 240, 'ours_pca8': 240, 'yume': 160}
    # shared subset: 200 rollouts stratified by model and command, proportional (60/60/40/40 -> per command 7-8 / 5)
    rng = np.random.default_rng(1); shared = set()
    quota = {'ours_pca8': 60, 'ours_nocritic': 60, 'yume': 40, 'minwm': 40}
    for m, q in quota.items():
        per = np.full(8, q // 8); per[rng.permutation(8)[:q % 8]] += 1
        for d, n in zip(NEED, per):
            s = X[(X.model == m) & (X.cmd == d)].scene.values
            shared |= {(m, x) for x in rng.choice(s, n, replace=False)}
    assert len(shared) == 200
    rows = []
    for r in X.itertuples():
        for k, (a, b) in enumerate(windows(r.n_gen), 1):
            rows.append(dict(model=r.model, scene=r.scene, cmd=r.cmd, k=k, f0=a, f1=b, src=r.path, ctx=r.ctx,
                             shared=(r.model, r.scene) in shared))
    I = pd.DataFrame(rows)
    ids = np.random.default_rng(2).permutation(len(I)) + 1
    I.insert(0, 'id', [f'v{i:04d}' for i in ids])
    return I.sort_values('id').reset_index(drop=True), base20

def real_items():
    import os
    cwd = os.getcwd(); os.chdir(HL); sys.path.insert(0, str(HL))
    src = open(HL / 'labellers_abc.py').read().split('def kappa')[0]
    g_ = {'__file__': str(HL / 'labellers_abc.py'), '__name__': 'labload'}; exec(src, g_); os.chdir(cwd)
    L, shared = g_['L'], g_['shared']
    D = pd.concat([L['A'], L['B'], L['C']]); D = D[D['clip'].isin(shared)].copy()
    D['st'] = np.sign(D.throttle); D['sy'] = np.sign(D.yaw)          # labels: yaw + = left
    g = D.groupby(['clip', 'j']).agg(n=('who', 'nunique'), stn=('st', 'nunique'), syn=('sy', 'nunique'),
                                    st=('st', 'first'), sy=('sy', 'first')).reset_index()
    g['agree'] = (g.n == 3) & (g.stn == 1) & (g.syn == 1)
    cand = []
    for c, x in g.groupby('clip'):
        x = x.set_index('j'); last = -99
        for k in sorted(x.index):
            if k - last >= 2 and all(j in x.index and x.loc[j, 'agree'] for j in (k, k + 1)) \
                    and (x.loc[k, 'st'], x.loc[k, 'sy']) == (x.loc[k + 1, 'st'], x.loc[k + 1, 'sy']):
                cand.append(dict(clip=c, k=int(k), thr=int(x.loc[k, 'st']), turn=int(-x.loc[k, 'sy'])))  # turn + = right
                last = k
    C = pd.DataFrame(cand); C['cls'] = list(zip(C.thr, C.turn))
    # 30 check windows + 10 practice windows; every agreed backward / turning window is used
    # (throttle, turn): (check, practice). Agreed non-overlapping windows available: F 223, still 35, B 7, BL 2,
    # BR 0, R 4, FR 5, L 2, FL 10
    plan = {(1, 0): (9, 1), (0, 0): (4, 1), (-1, 0): (4, 2), (-1, -1): (1, 1),
            (0, 1): (3, 1), (1, 1): (3, 2), (0, -1): (1, 1), (1, -1): (5, 1)}
    rng = np.random.default_rng(3); rows = []
    for cls, (na, npr) in plan.items():
        pool = C[C.cls == cls]; assert len(pool) >= na + npr, (cls, len(pool))
        pick = pool.iloc[rng.permutation(len(pool))[:na + npr]]
        for i, r in enumerate(pick.itertuples()):
            rows.append(dict(kind='anchor' if i < na else 'practice', clip=r.clip, t0=round(0.6 * r.k, 3),
                             thr=r.thr, turn=r.turn))
    A = pd.DataFrame(rows)
    assert (A.kind == 'anchor').sum() == 30 and (A.kind == 'practice').sum() == 10
    A = A.sample(frac=1, random_state=4).reset_index(drop=True)
    A.insert(0, 'id', [f'a{i:02d}' if k == 'anchor' else f'p{i:02d}' for i, k in enumerate(A.kind, 1)])
    return A

def main():
    CL.mkdir(parents=True, exist_ok=True); KEY.mkdir(parents=True, exist_ok=True)
    I, base20 = rollout_items(); A = real_items()
    I.to_csv(KEY / 'items.csv', index=False); A.to_csv(KEY / 'anchors.csv', index=False)
    (KEY / 'baseline_contexts.txt').write_text(' '.join(map(str, base20)) + '\n')
    print(I.groupby('model').agg(rollouts=('scene', 'nunique'), windows=('id', 'size'), shared_windows=('shared', 'sum')))
    print(A.groupby(['kind', 'thr', 'turn']).size())
    jobs = [(cut_frames, (Path(r.src), r.ctx + r.f0, r.ctx + r.f1, CL / f'{r.id}.mp4')) for r in I.itertuples()]
    jobs += [(cut_time, (HL / 'clips' / f'{r.clip}.mp4', r.t0, CL / f'{r.id}.mp4')) for r in A.itertuples()]
    jobs = [j for j in jobs if not j[1][-1].exists()]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: j[0](*j[1]), jobs))
    bad = [p for p in CL.glob('*.mp4') if int(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v',
           '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(p)], capture_output=True, text=True).stdout.strip() or 0) != 16]
    print(f'{len(list(CL.glob("*.mp4")))} clips, {len(bad)} without exactly 16 frames', bad[:5])

if __name__ == '__main__':
    main()
