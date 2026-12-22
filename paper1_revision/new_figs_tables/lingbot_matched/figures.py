# LingBot v2 turn-matched copy (Dec-20) of ../figures.py
#!/usr/bin/env python3
"""Redraws the cross-model figures with the rebuttal baseline set and protocol, using the submitted drawing code:
wedges = code_release/figures/wedge_plots.py draw(), failure grids = grids/eval/failure_grid.py render().
Inputs: master.csv, motion.csv (this folder). Outputs into figs/."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
HERE = Path(__file__).resolve().parent; OUT = HERE / 'figs'; OUT.mkdir(exist_ok=True)
M = pd.read_csv(HERE / 'master_lingbot_matched.csv')
NC = pd.read_csv(HERE.parent / 'nocritic_oneseat.csv'); NC['model'] = 'ours_nocritic'
M = pd.concat([M[M.model != 'ours_nocritic'], NC.merge(M[M.model == 'ours_nocritic'][['scene']], on='scene')], ignore_index=True); MO = pd.read_csv(HERE / 'motion_lingbot_matched.csv')
# ablations: sole-seat relocation and HF (ablation_soleseat.py); Default and externals keep the canonical flags
AS = pd.read_csv(HERE.parent / 'ablation_soleseat.csv').set_index(['model', 'scene'])
k = M.set_index(['model', 'scene']).index; ab = M.model.str.startswith('ours_') & (M.model != 'ours_pca8')
for c in ['f_reloc', 'f_hf', 'legit']:
    M.loc[ab, c] = AS.reindex(k[ab.values])[c].astype(int).values
EXT = ['ours_pca8', 'minwm', 'matrixgame3', 'yume', 'worldcam', 'lingbot2', 'astra', 'abot', 'matrixgame']  # headline order
ABL = ['ours_pca8', 'ours_pca4', 'ours_pca2', 'ours_16node', 'ours_4node', 'ours_noatok', 'ours_noadaln', 'ours_nocritic']
DISP = {'ours_pca8': 'Ours (Default)', 'ours_pca4': 'pca4', 'ours_pca2': 'pca2', 'ours_16node': 'Batch64', 'ours_4node': 'Batch16',
        'ours_noatok': 'No Act Tok', 'ours_noadaln': 'No AdaLN', 'ours_nocritic': 'No Critic', 'minwm': 'minWM', 'matrixgame3': 'Matrix-Game 3.0†',
        'yume': 'Yume-1.5', 'worldcam': 'WorldCam†', 'lingbot2': 'LingBot v2†', 'astra': 'Astra†',
        'abot': 'ABot-World-0', 'matrixgame': 'Matrix-Game 2.0'}

# ---------------- wedges (wedge_plots.py draw, per-panel rims) ----------------
ANG = {"F": 90, "FR": 45, "R": 0, "BR": -45, "B": -90, "BL": -135, "L": 180, "FL": 135}
def wedges(met, models, fname, ncol):
    n = len(models); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.9 * nrow), subplot_kw={"projection": "polar"})
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]: ax.set_visible(False)
    med = MO.groupby(["model", "dir"])[met].median()
    for ax, m in zip(axes, models):
        sub = MO[MO.model == m]; allv = np.abs(sub[met].dropna().values)
        vmax = float(np.percentile(allv, 95)) if len(allv) else 1.0
        for d in ANG:
            th = np.radians(ANG[d]); vs = sub[sub["dir"] == d][met].dropna().values
            for v in vs:
                ax.bar(th, min(abs(v) / vmax, 1.0), width=np.radians(36), bottom=0, color="#2166ac" if v >= 0 else "#b2182b",
                       alpha=0.05, linewidth=0, zorder=3)
            mv = med.get((m, d), np.nan)
            if np.isfinite(mv):
                ax.bar(th, min(abs(mv) / vmax, 1.0), width=np.radians(36), bottom=0, fill=False,
                       edgecolor="#1a355e" if mv >= 0 else "#7a1024", linewidth=1.4, zorder=4)
            if len(vs) >= 4:
                span = np.radians(np.linspace(ANG[d] - 14, ANG[d] + 14, 24))
                for q in (np.percentile(vs, 25), np.percentile(vs, 75)):
                    ax.plot(span, [min(abs(q) / vmax, 1.0)] * len(span), ls="--", lw=0.9,
                            color="#1a355e" if q >= 0 else "#7a1024", zorder=5, solid_capstyle="butt")
            ax.text(th, 1.30, d, ha="center", va="center", fontsize=9)
        rings = [0.25, 0.5, 0.75, 1.0]
        ax.set_ylim(0, 1.0); ax.set_xticks([]); ax.set_yticks(rings)
        ax.set_yticklabels([f"{r * vmax:.2g}" for r in rings], fontsize=6, color="#444"); ax.set_rlabel_position(112.5)
        ax.grid(axis="y", alpha=0.5, lw=0.6, color="#999", zorder=1)
        ax.set_title(f"{DISP[m]}  (rim {vmax:.2g})", fontsize=12, pad=46)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=200); plt.close(fig); print('wrote', fname)

for met in ['g0', 'g1', 'g6']:
    wedges(met, EXT, f'wedge_all_{met}.png', ncol=3)

# ---------------- failure grids (failure_grid.py render) ----------------
AX = [('f_ctrl', 'Control', '#111111'), ('f_geom', 'Geometry', '#d1495b'), ('f_reloc', 'Relocation', '#1f77b4'),
      ('f_hf', 'HF', '#ff8c1a'), ('f_style', 'Style', '#7b3fa0'), ('f_conj', 'Conjuration', '#2a9d3f')]
PASS = '#f2f2f2'; LABEL_FS = 22; W, Hh = 4, 60
scenes = sorted(M.scene.unique()); assert len(scenes) == W * Hh; pos = {s: i for i, s in enumerate(scenes)}
def render(models, stem, figw):
    fig, axes = plt.subplots(1, len(models), figsize=(figw, 10.5))
    for ax, mod in zip(axes, models):
        sub = M[M.model == mod]; img = np.zeros((Hh, W, 3)); img[:] = matplotlib.colors.to_rgb(PASS); nfail = 0
        for _, r in sub.iterrows():
            y, x = divmod(pos[r.scene], W)
            for c, _l, hexc in AX:
                if bool(r[c]):
                    img[y, x] = matplotlib.colors.to_rgb(hexc); nfail += 1; break
        assert len(sub) - nfail == int(sub.legit.astype(bool).sum())
        ax.imshow(img, interpolation='nearest', aspect='equal'); ax.set_xticks([]); ax.set_yticks([])
        ax.annotate(f"{DISP[mod]} – {len(sub) - nfail}/{len(sub)}", xy=(0, 0.5), xycoords='axes fraction', xytext=(-20, 0),
                    textcoords='offset points', rotation=90, ha='center', va='center', fontsize=LABEL_FS)
        for sp in ax.spines.values(): sp.set_linewidth(0.4); sp.set_color('#888')
    h = [Patch(facecolor=PASS, edgecolor='#999', label='passes all')] + [Patch(facecolor=c, label=l) for _, l, c in AX]
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=18, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               columnspacing=1.6, handletextpad=0.6)
    fig.subplots_adjust(top=0.985, bottom=0.10, left=0.06, right=0.995, wspace=0.95)
    fig.savefig(OUT / f'{stem}.png', dpi=200, bbox_inches='tight'); plt.close(fig); print('wrote', stem)
render(EXT, 'failure_grid_external', 12.6)
render(ABL, 'failure_grid_ablations', 11.5)
