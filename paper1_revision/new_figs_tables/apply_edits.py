#!/usr/bin/env python3
"""Applies the protocol/baseline corrections to ActionForcing.tex (main-text tables, text, captions, uncertainty section).
Every old string must occur exactly once. Table values are generated from master.csv / noop.csv in this folder."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; TEX = Path.home() / 'ARRWM/paper1_revision/ActionForcing/ActionForcing.tex'
t = TEX.read_text(); M = pd.read_csv(HERE / 'master.csv'); N = pd.read_csv(HERE / 'noop.csv').set_index('model')
DIRS = [('F', r'$\uparrow$'), ('B', r'$\downarrow$'), ('L', r'$\leftarrow$'), ('R', r'$\rightarrow$'),
        ('FL', r'$\nwarrow$'), ('FR', r'$\nearrow$'), ('BL', r'$\swarrow$'), ('BR', r'$\searrow$')]
EXT = [('ours_pca8', 'Default'), ('minwm', 'minWM'), ('matrixgame3', 'Matrix-Game 3.0$^\\dagger$'), ('yume', 'Yume-1.5'),
       ('worldcam', 'WorldCam$^\\dagger$'), ('lingbot2', 'LingBot v2'), ('astra', 'Astra$^\\dagger$'), ('abot', 'ABot-World-0'),
       ('matrixgame', 'Matrix-Game 2.0')]
ABL = [('ours_pca8', 'Default'), ('ours_pca4', 'pca4'), ('ours_pca2', 'pca2'), ('ours_16node', 'Batch64'), ('ours_4node', 'Batch16'),
       ('ours_noatok', 'No Act Tok'), ('ours_noadaln', 'No AdaLN'), ('ours_nocritic', 'No Critic')]
f1 = lambda x: f'{x:.1f}'
def ctrl_table(models):
    head = 'Command       & ' + ' & '.join(f'\\rotatebox{{90}}{{{n}}}' for _, n in models) + r' \\'
    rows = []
    for d, sym in DIRS:
        rows.append(f'{sym:13} & ' + ' & '.join(str(round(100 * M[(M.model == k) & (M.dir == d)].f_ctrl.mean())) for k, _ in models) + r' \\')
    allr = 'All           & ' + ' & '.join(f1(100 * M[M.model == k].f_ctrl.mean()) for k, _ in models) + r' \\'
    return '\n'.join([f'\\begin{{tabular}}{{@{{}}l*{{{len(models)}}}{{r}}@{{}}}}', r'\toprule', head, r'\midrule'] + rows +
                     [r'\midrule', allr, r'\bottomrule', r'\end{tabular}}'])
def qual_rows(models):
    out = []
    for k, n in models:
        f = M[M.model == k]
        cells = []
        for c in ['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'f_ctrl', 'legit']:
            s = f[c]; cells.append('--' if s.isna().all() else f1(100 * s.astype(float).mean()))
        out.append(f'{n} & ' + ' & '.join(cells) + r' \\')
    return '\n'.join(out)
def sub(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:80]); t = t.replace(old, new)

# ---- control test definition
sub("as near-static when more than $600$ verified correspondences remain\nbetween its first generated frame and its six-second frame.",
    "as near-static when more than $600$ verified correspondences remain\nbetween its first generated frame and its six-second frame. "
    "A rollout passes control when every commanded axis moves with the\ncommanded sign (throttle, yaw, or both for a diagonal command) and it is\n"
    "not near-static. We report all directional results over $240$ rollouts\nper model, excluding two wet-lens contexts on which the quality tests\n"
    "cannot run (Appendix~\\ref{app:quality_population}).")
# ---- control text
sub(r"Table~\ref{tab:control_external} shows that backward control is the main failure mode for WorldCam, Astra and Yume, which fail $93\%$, $87\%$ and $40\%$ of backward commands respectively. In contrast, minWM struggles across all directions, with $84/87$ control failures caused by near-stasis.",
    r"Table~\ref{tab:control_external} shows where each model's control fails. WorldCam and Astra often fail to reverse. Yume, ABot-World-0 and Matrix-Game~2.0 reverse under the pure backward command but drop the reversal under one or both backward diagonals. minWM fails across all directions, almost always by remaining near-static. Matrix-Game~3.0 fails mainly on pure turns and LingBot~v2 on pure right turns, which they render as near-static.")
sub("""Table~\\ref{tab:control_ablation} meanwhile shows that removing AdaLN or
critic supervision raises overall control failure from $3\\%$ to $58\\%$
and $88\\%$, respectively, demonstrating that both are critical for
reliable action following. The remaining ablations retain low overall
failure ($4$--$8\\%$), but reduced PCA supervision, smaller batches and
removal of action tokens weaken reversal: backward failure reaches
$27$--$37\\%$, versus $7\\%$ for \\texttt{Default} and $10\\%$ for
\\texttt{Batch64}.""",
"""Table~\\ref{tab:control_ablation} meanwhile shows that removing AdaLN or
critic supervision raises overall control failure from $1.2\\%$ to $50.8\\%$
and $85.8\\%$, respectively, demonstrating that both are critical for
reliable action following. The remaining ablations retain low overall
failure ($1.2$--$7.5\\%$), but reduced PCA supervision (\\texttt{pca2}), a
smaller batch (\\texttt{Batch16}) and removal of action tokens weaken
reversal: they fail $20$--$30\\%$ of pure backward commands, versus $0\\%$
for \\texttt{Default} and \\texttt{Batch64}.""")
# ---- control tables
i = t.index(r'\begin{tabular}{@{}l*{7}{r}@{}}'); j = t.index(r'\end{tabular}}', i) + len(r'\end{tabular}}')
assert 'WorldPlay' in t[i:j]; t = t[:i] + ctrl_table(EXT) + t[j:]
sub("    Control failure by command (\\%) for our flagship and the external baselines; lower is better.",
    "    Control failure by command (\\%) for our flagship and the external baselines; lower is better. Each command has $30$ rollouts; All covers $240$. A rollout fails when a commanded axis moves with the wrong sign or the rollout is near-static. $^\\dagger$Turning scaled to match ours; other baselines use release settings.")
i = t.index(r'\begin{tabular}{@{}l*{8}{r}@{}}', t.index(r'\label{tab:control_external}'))
j = t.index(r'\end{tabular}}', i) + len(r'\end{tabular}}'); assert 'No Critic' in t[i:j]; t = t[:i] + ctrl_table(ABL) + t[j:]
# ---- quality text
sub("""Table~\\ref{tab:quality_all} shows distinct failure profiles. Yume preserves
style and geometry but frequently relocates, while minWM is visually stable
but often freezes or conjures objects. Our \\texttt{Default} model records $3\\%$ style shift, $17\\%$
geometric corruption, $20\\%$ relocation, $1\\%$ conjuration, and $16\\%$ high-frequency degradation. Reducing critic supervision to \\texttt{pca4}/\\texttt{pca2}
raises geometric corruption from $17\\%$ to $38\\%$/$40\\%$, while
removing action tokens increases HF degradation from $16\\%$ to
$29\\%$. Smaller batches also lose detail: HF degradation is $44\\%$
for \\texttt{Batch16} versus $14\\%$ for \\texttt{Batch64}. Compared with \\texttt{Default}, \\texttt{Batch64} reduces relocation
($20\\%$ to $17\\%$) and HF degradation ($16\\%$ to $14\\%$),
but increases geometric corruption ($17\\%$ to $26\\%$).
Conversely, \\texttt{No AdaLN}/\\texttt{No Critic} reduce geometric
corruption to $11\\%$/$2\\%$, and \\texttt{No Critic} lowers relocation
to $5\\%$, but these gains in individual quality metrics accompany
poor action following (Table~\\ref{tab:quality_ablation_main}).""",
"""Table~\\ref{tab:quality_all} shows distinct failure profiles. Yume preserves
style and geometry but frequently relocates; minWM is visually stable
but often freezes or conjures objects; ABot-World-0 and Matrix-Game~2.0
frequently shift style, corrupt geometry and relocate; and LingBot~v2
relocates and loses high-frequency detail. Our \\texttt{Default} model's
most common failures are geometric corruption, relocation and HF
degradation. Among the ablations (Table~\\ref{tab:quality_ablation_main}),
reducing critic supervision to \\texttt{pca4}/\\texttt{pca2} more than
doubles geometric corruption, removing action tokens more than doubles
HF degradation, and \\texttt{Batch16} loses far more detail than
\\texttt{Batch64}. \\texttt{Batch64} matches \\texttt{Default}'s legitimacy,
with less relocation but more geometric corruption. \\texttt{No AdaLN} and
\\texttt{No Critic} show less geometric corruption than \\texttt{Default},
but these gains accompany poor action following.""")
# ---- whole-table replacements
def table_env(label):
    k = t.index(f'\\label{{{label}}}'); i = t.rfind('\\begin{table}[t]', 0, k); j = t.index('\\end{table}', k) + len('\\end{table}')
    return i, j
def put(label, body):
    global t
    i, j = table_env(label); t = t[:i] + body + t[j:]
QH = "\\begin{table}[t]\n\\centering\n{\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrrr}\n\\toprule\nModel & Style & Geom. & Reloc. & Conj. & HF & Ctrl. & Legit. \\\\\n\\midrule\n"
QE = "\n\\bottomrule\n\\end{tabular}\n}\n"
nc = sub  # keep linter quiet
assert 'WorldPlay      & 16' in t[slice(*table_env('tab:quality_all'))]
put('tab:quality_all', QH + qual_rows(EXT) + QE + "\\caption{\n    Failure rates (\\%) for the five quality tests and for control, and legitimacy (\\%, passing control and all five tests), over $240$ rollouts per model; lower is better except for legitimacy. Relocation and HF use one reference seat per model family. $^\\dagger$Turning scaled to match ours.\n}\n\\label{tab:quality_all}\n\\end{table}")
assert 'No Critic & 0 & 2 & 5' in t[slice(*table_env('tab:quality_ablation_main'))]
put('tab:quality_ablation_main', QH + qual_rows(ABL) + QE + "\\caption{\n    Failure rates (\\%) and legitimacy (\\%) for the ablations, with the same definitions as Table~\\ref{tab:quality_all}. Each variant replaces Default as the sole family representative when scored. No Critic was scored only against the reference set of the submitted version, so its one-seat relocation, HF and legitimacy are not available (--).\n}\n\\label{tab:quality_ablation_main}\n\\label{tab:quality_ablation}\n\\end{table}")
# ---- stationary (no-op) external table
NK = {'ours_pca8': 'pca8', 'minwm': 'minwm', 'matrixgame3': 'matrixgame3', 'yume': 'yume', 'worldcam': 'worldcam',
      'lingbot2': 'lingbot2', 'astra': 'astra', 'abot': 'abot', 'matrixgame': 'matrixgame'}
cols = [(NK[k], n.replace('$^\\dagger$', '')) for k, n in EXT] + [('real', 'REAL')]
assert 'WorldPlay' in t[slice(*table_env('tab:stationary_external'))]
put('tab:stationary_external', "\\begin{table}[t]\n\n\\centering\n{\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
    f"\\begin{{tabular}}{{@{{}}l*{{{len(cols)}}}{{r}}@{{}}}}\n\\toprule\n                & "
    + ' & '.join(f'\\rotatebox{{90}}{{{n}}}' for _, n in cols) + " \\\\\n\\midrule\nNo-op fail (\\%) & "
    + ' & '.join(str(round(N.loc[k, 'noop_fail'])) for k, _ in cols) + " \\\\\n\\bottomrule\n\\end{tabular}}\n\\caption{\n"
    "    No-op control failure (\\%) over $32$ contexts, using the $0.1$ action-magnitude threshold defined in the text. No-op rollouts use each model's release settings. REAL reports false positives from noisy action labelling on real no-op continuations, not a lower bound on model failure rates.\n}\n\\label{tab:stationary_external}\n\n\\end{table}")
# ---- combined metrics text
sub("""minWM preserves visual quality comparatively well, but frequent
control failures (black) and conjuration (green) limit its usefulness
as a controllable world model. Geometric corruption (red) dominates the
displayed failures of Matrix-Game and WorldCam, while relocation (blue)
dominates Yume; Astra combines geometry and control failures. Default
and minWM pass all criteria at similar rates (57.1\\% and 56.7\\%), with
Default's remaining failures led by HF degradation (orange).""",
"""minWM preserves visual quality comparatively well, but frequent
control failures (black) and conjuration (green) limit its usefulness
as a controllable world model, and Matrix-Game~3.0 fails mainly on
control. Geometric corruption (red) and relocation (blue) dominate the
failures of Matrix-Game~2.0, ABot-World-0 and LingBot~v2, relocation and
control dominate Yume, and Astra and WorldCam combine control and
geometry failures. Default and minWM pass all criteria at similar rates
(Table~\\ref{tab:quality_all}): the $0.4$-point difference is not
significant (context-bootstrap $95\\%$ CI $[-14.2, 15.0]$;
Appendix~\\ref{app:uncertainty}), nor is Default's $11.2$-point lead over
Matrix-Game~3.0 ($[-0.4, 23.3]$). Default is significantly ahead of the
other six baselines, by $24.6$--$55.0$ points. Its remaining failures are
spread across geometric corruption, relocation and HF degradation.""")
sub("""    Per-rollout failure profiles for (a) Default and external baselines and
    (b) our ablations. Neutral cells pass all criteria; coloTurs show the first
    failure in priority order: control $>$ geometry $>$ relocation $>$ HF $>$
    style $>$ conjuration. Headings report the number passing all criteria.""",
"""    Per-rollout failure profiles for (a) Default and external baselines and
    (b) our ablations, $240$ rollouts each. Neutral cells pass all criteria; colours show the first
    failure in priority order: control $>$ geometry $>$ relocation $>$ HF $>$
    style $>$ conjuration. Headings report the number passing all criteria.
    $^\\dagger$Turning scaled to match ours. No Critic is omitted from (b)
    because its relocation and HF tests were not run with one-seat references.""")
# ---- wedge captions
sub("""    use separate $95$th-percentile rims, so compare sign and shape rather than
    absolute radius.""",
"""    use separate $95$th-percentile rims, so compare sign and shape rather than
    absolute radius. $240$ rollouts per model; $^\\dagger$turning scaled to
    match ours.""")
sub("""        conventions follow the main-paper throttle figure. Every model recovers the
        expected steering sign, although response magnitude and variance differ.""",
"""        conventions follow the main-paper throttle figure. Every model's median
        steering has the expected sign, although response magnitude and variance
        differ; LingBot v2 barely turns under the pure right command.""")
# ---- uncertainty appendix
sub("""For the Default--minWM legitimacy comparison, we account for
shared source contexts by keeping all eight commands and cross-model
pairing together. We bootstrap the $30$ contexts with replacement
$20{,}000$ times and take the $2.5$th and $97.5$th percentiles of the
mean paired difference as a $95\\%$ confidence interval. A two-sided
paired $t$-test compares the models' per-context legitimacy rates.""",
"""For each Default--baseline legitimacy comparison, we account for
shared source contexts by keeping all eight commands and cross-model
pairing together. We bootstrap the $30$ contexts with replacement
$20{,}000$ times and take the $2.5$th and $97.5$th percentiles of the
mean paired difference as a $95\\%$ confidence interval.""")
sub("""Default achieves $55.0\\%$ legitimacy ($132/240$), versus
$44.2\\%$ for minWM ($106/240$). The observed difference is $10.8$
percentage points, with a context-bootstrap $95\\%$ interval of
$[-4.6,+26.2]$ points and paired-test $p=0.19$. We therefore report
an empirical benchmark advantage without claiming statistical
significance. Other model comparisons are descriptive unless
explicitly tested.""",
"""Default achieves $57.1\\%$ legitimacy ($137/240$), versus $56.7\\%$
for minWM ($136/240$): a difference of $0.4$ points with $95\\%$
interval $[-14.2, +15.0]$, so the two are on par. Default's lead over
turn-matched Matrix-Game~3.0 ($45.8\\%$) is $11.2$ points
$[-0.4, +23.3]$, also not significant. Default leads the remaining
baselines by $24.6$ (Yume-1.5, $[+15.0, +34.2]$), $25.8$ (WorldCam,
turn-matched, $[+15.0, +35.8]$), $35.0$ (LingBot~v2, $[+24.2, +45.8]$),
$42.5$ (Astra, turn-matched, $[+32.9, +51.7]$), $43.8$ (ABot-World-0,
$[+33.8, +53.8]$) and $55.0$ points (Matrix-Game~2.0, $[+44.6, +65.0]$).""")
TEX.write_text(t); print('applied')
