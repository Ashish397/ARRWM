#!/usr/bin/env python3
"""../branchA/sweep_branchA_left_wc.py (threshold sweep + per-baseline leads, the version behind the paper's threshold-sensitivity
paragraph) with LingBot v2's six turning commands replaced by the Dec-19 turn-matched clips (L 0.6, R 1.2 deg/frame), raw scores
from rebuttal/analysis/turnmatch/lingbot_dec19/score/shard_all. Contexts r11, r21 dropped. Outputs here; originals untouched."""
from pathlib import Path
import glob
HERE = Path(__file__).resolve().parent; BA = HERE.parent / 'branchA'
src = (BA / 'sweep_branchA_left_wc.py').read_text()
anchor = "print('left re-cal sets swapped in')\n"
assert src.count(anchor) == 1
lb = anchor + r'''
_S = Path.home() / 'ARRWM/rebuttal/analysis/turnmatch/lingbot_dec19/score/shard_all'
_cat = lambda p: pd.concat([pd.read_csv(f) for f in glob.glob(str(_S / p)) if Path(f).stat().st_size > 0], ignore_index=True)
_c = _cat('cpu_chunk_*.csv').drop_duplicates('scene'); _sty = _cat('style.csv').drop_duplicates('scene'); _v = _cat('vlm.csv').drop_duplicates('scene')
_p = _cat('popin/popin_fleet_all.csv').drop_duplicates('scene'); _p.loc[_p.branch == 'B', 'flag'] = 0
_h = _cat('h2h.csv'); _h['scene'] = [f'r{w:02d}_{d}' for w, d in zip(_h.window, _h.dir)]; _h = _h.drop_duplicates('scene')
_x = _c[['scene', 'static_inl', 'c_any', 'c_onerep', 'd_blur']].merge(_sty[['scene', 'dino_drift']], on='scene').merge(_v[['scene', 'p_uncanny']], on='scene')
_x = _x.merge(_p[['scene', 'flag']], on='scene').merge(_h[['scene', 'g0', 'g1']], on='scene'); _x = _x[~_x.scene.str[:3].isin(['r11', 'r21'])]
_new = pd.DataFrame(dict(model='lingbot2', scene=_x.scene.values, sty=_x.dino_drift.values, p_uncanny=_x.p_uncanny.values,
                         consensus_inl=_x.c_any.values, cons_new=_x.c_onerep.values, f_conj=(_x.flag > 0).values, static=(_x.static_inl > 600).values,
                         static_inl=_x.static_inl.values, d_blur=_x.d_blur.values, g0=_x.g0.values, g1=_x.g1.values, dir=_x.scene.str.split('_').str[1].values))
_o = SETS['lingbot2']; _o = _o[_o.dir.isin(['F', 'B'])]
SETS['lingbot2'] = pd.concat([_o, _new], ignore_index=True); assert len(SETS['lingbot2']) == 240
print('LingBot v2 turn-matched clips swapped in:', len(_new))
'''
src = src.replace(anchor, lb).replace("repr(str(HERE / 'threshold_sweep_mg3matched_branchA_left_wc.csv'))", "repr(str(OUTD / 'threshold_sweep_lingbot_matched.csv'))") \
         .replace("repr(str(HERE / 'threshold_sweep_leads_branchA_left_wc.csv'))", "repr(str(OUTD / 'threshold_sweep_leads_lingbot_matched.csv'))")
src = src.replace("TMD = Path.home()", "OUTD = Path(%r)\nTMD = Path.home()" % str(HERE), 1)
exec(compile(src, str(BA / 'sweep_branchA_left_wc.py'), 'exec'), {'__name__': 'sweepLB', '__file__': str(BA / 'sweep_branchA_left_wc.py')})
