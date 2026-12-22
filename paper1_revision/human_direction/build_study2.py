#!/usr/bin/env python3
"""Real-footage turn visibility, round 2 of the human study (same interface, protocol and check clips as study/).

Question (reviewer C, v29/v30): do people mark gentle turns during travel in REAL footage about as rarely as they mark
Default's diagonal turns? Same session, same people, blind and interleaved:
  real_fwd_gentle   real 1-s windows, forward travel (PCA throttle > 0.1), PCA turn 0.30-0.52   (Default's diagonal
                    readout medians are 0.310-0.523); 120 windows, 60 left / 60 right
  real_fwd_sharp    forward travel, PCA turn >= 0.65; 40 windows (20/20)            control: big turns are seen
  real_fwd_straight forward travel, PCA turn < 0.08; 40 windows                     control: false turn marks
  real_spot_gentle  |throttle| <= 0.1, turn 0.30-0.52; all 11                       control: on-the-spot gentle turns
  real_back_gentle  backward travel, turn 0.30-0.52; all 3 (backward turning is that rare)
  default_diag      every primary window of Default's 36 diagonal rollouts in the study sample (108), re-shown
Each window is shown to two different people (two items with separate random ids; the server's rule that one person
never gets two windows of one rollout makes the two labellers different). Real windows: 1.0 s from chunk k (0.6-s grid)
of the 62 App. B clips (face-screened when cut), both chunks k and k+1 in the category with the same turn sign,
non-overlapping within a clip and away from the check/practice windows. Real readouts: clip_vs_command_chunks_62.csv.
Check and practice clips: the study's own 30 + 10 (key/anchors.csv), copied unchanged.
Writes study2/{serve.py, site/index.html, site/clips/*.mp4, key/items.csv, key/anchors.csv, key/windows.csv}."""
import shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; H = Path.home() / 'ARRWM'; HL = H / 'rebuttal/human_labels'
S1 = HERE / 'study'; S2 = HERE / 'study2'; CL = S2 / 'site/clips'; KEY = S2 / 'key'
sys.path.insert(0, str(HERE)); from build_study import cut_time   # same crop, scale and 16-fps resampling

def real_windows():
    c = pd.read_csv(H / 'rebuttal/analysis/flow/clip_vs_command_chunks_62.csv')
    A = pd.read_csv(S1 / 'key/anchors.csv'); used = {(r.clip, int(round(r.t0 / 0.6))) for r in A.itertuples()}
    TH = 0.1
    def kind(f, y):
        ay = abs(y)
        if f > TH and 0.30 <= ay <= 0.52: return 'real_fwd_gentle'
        if f < -TH and 0.30 <= ay <= 0.52: return 'real_back_gentle'
        if f > TH and ay >= 0.65: return 'real_fwd_sharp'
        if abs(f) <= TH and 0.30 <= ay <= 0.52: return 'real_spot_gentle'
        if f > TH and ay < 0.08: return 'real_fwd_straight'
        return None
    c['kind'] = [kind(f, y) for f, y in zip(c.pca_fwd, c.pca_yaw)]
    rows = []
    for clip, x in c.sort_values('j').groupby('clip'):
        x = x.set_index('j'); last = -99
        for k in x.index:
            if k + 1 not in x.index or k - last < 2: continue
            a, b = x.loc[k], x.loc[k + 1]
            if a['kind'] and a['kind'] == b['kind'] and np.sign(a.pca_yaw) == np.sign(b.pca_yaw) \
                    and not any((clip, kk) in used for kk in (k - 1, k, k + 1)):
                rows.append(dict(kind=a['kind'], clip=clip, k=int(k), t0=round(0.6 * k, 3),
                                 pca_fwd=round((a.pca_fwd + b.pca_fwd) / 2, 4), pca_turn=round((a.pca_yaw + b.pca_yaw) / 2, 4)))
                last = k
    R = pd.DataFrame(rows); rng = np.random.default_rng(11); out = []
    for kd, n_side in [('real_fwd_gentle', 60), ('real_fwd_sharp', 20)]:
        for side in (1, -1):
            p = R[(R.kind == kd) & (np.sign(R.pca_turn) == side)]; out.append(p.iloc[rng.permutation(len(p))[:n_side]])
    p = R[R.kind == 'real_fwd_straight']; out.append(p.iloc[rng.permutation(len(p))[:40]])
    out += [R[R.kind == 'real_spot_gentle'], R[R.kind == 'real_back_gentle']]
    R = pd.concat(out).reset_index(drop=True)
    R['scene'] = [f'{r.clip}_k{r.k:03d}' for r in R.itertuples()]; R['src'] = [str(HL / 'clips' / f'{c}.mp4') for c in R['clip']]
    return R

def default_windows():
    I = pd.read_csv(S1 / 'key/items.csv'); T = pd.read_csv(S1 / 'key/target_rollouts.csv')
    I = I.merge(T, on=['model', 'scene']); I = I[(I.model == 'ours_pca8') & (I.cmd.str.len() == 2)]
    import json
    face = {json.loads(l)['id'] for l in open(S1 / 'labels/answers.jsonl') if json.loads(l).get('q1') == 'face'}
    I = I[~I.id.isin(face)]
    return pd.DataFrame(dict(kind='default_diag', scene=[f'{s}_w{k}' for s, k in zip(I.scene, I.k)], cmd=I.cmd.values,
                             src=[str(S1 / 'site/clips' / f'{i}.mp4') for i in I.id], study1_id=I.id.values))

def main():
    if S2.exists(): sys.exit(f'{S2} exists; build into a fresh folder')
    CL.mkdir(parents=True); KEY.mkdir(parents=True)
    W = pd.concat([real_windows(), default_windows()], ignore_index=True)
    rng = np.random.default_rng(12); ids = [f'x{i:04d}' for i in rng.permutation(2 * len(W)) + 1]
    items = []
    for n, r in enumerate(W.itertuples()):
        for k in (1, 2):
            items.append(dict(id=ids[2 * n + k - 1], model=r.kind, scene=r.scene, cmd=getattr(r, 'cmd', '') if isinstance(getattr(r, 'cmd', ''), str) else '',
                              k=k, f0='', f1='', src=r.src, ctx='', shared=False))
    I = pd.DataFrame(items); I.to_csv(KEY / 'items.csv', index=False); W.to_csv(KEY / 'windows.csv', index=False)
    shutil.copy(S1 / 'key/anchors.csv', KEY / 'anchors.csv')
    shutil.copy(S1 / 'serve.py', S2 / 'serve.py'); shutil.copy(S1 / 'site/index.html', S2 / 'site/index.html')
    for a in pd.read_csv(KEY / 'anchors.csv').id: shutil.copy(S1 / 'site/clips' / f'{a}.mp4', CL / f'{a}.mp4')
    first = {}
    for r in I.itertuples():                                   # default windows: copy; real windows: cut once, copy
        first.setdefault(r.scene, []).append(r)
    jobs = []
    for scene, rs in first.items():
        w = W[W.scene == scene].iloc[0]
        jobs.append((w, [CL / f'{r.id}.mp4' for r in rs]))
    def run(job):
        w, outs = job
        if w['kind'] == 'default_diag': shutil.copy(w['src'], outs[0])
        else: cut_time(Path(w['src']), float(w['t0']), outs[0])
        for o in outs[1:]: shutil.copy(outs[0], o)
    with ThreadPoolExecutor(8) as ex: list(ex.map(run, jobs))
    print(W.groupby('kind').size().to_string()); print(len(I), 'items,', len(list(CL.glob('*.mp4'))), 'clips')
    bad = [p.name for p in CL.glob('*.mp4') if int(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v',
           '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(p)], capture_output=True, text=True).stdout.strip() or 0) != 16]
    print(len(bad), 'clips without exactly 16 frames', bad[:5])

if __name__ == '__main__':
    main()
