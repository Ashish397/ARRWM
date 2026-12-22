#!/usr/bin/env python3
"""Appendix corrections: WorldPlay removed, LingBot v2 / Matrix-Game 3.0 / ABot-World-0 added, turn matching described,
HF and no-op sections on the 240-rollout / one-seat protocol. Every old string must occur exactly once."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; TEX = Path.home() / 'ARRWM/paper1_revision/ActionForcing/ActionForcing.tex'
t = TEX.read_text()
def sub(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:90]); t = t.replace(old, new)
def put(label, body):
    global t
    k = t.index(f'\\label{{{label}}}'); i = max(t.rfind('\\begin{table}[t]', 0, k), t.rfind('\\begin{table*}[t]', 0, k))
    end = '\\end{table*}' if t[i:].startswith('\\begin{table*}') else '\\end{table}'
    j = t.index(end, k) + len(end); t = t[:i] + body + t[j:]

# ---------- resolutions
sub("""HY-World 1.5 WorldPlay & $832\\times480$ \\\\
Astra                  & $832\\times480$ \\\\
Matrix-Game 2.0        & $640\\times352$ \\\\
Yume-1.5               & $1280\\times704$ \\\\""",
"""Astra                  & $832\\times480$ \\\\
LingBot v2             & $832\\times464$ \\\\
Matrix-Game 2.0        & $640\\times352$ \\\\
Matrix-Game 3.0        & $1280\\times704$ \\\\
ABot-World-0           & $1280\\times704$ \\\\
Yume-1.5               & $1280\\times704$ \\\\""")

# ---------- control interfaces: WorldPlay out, turn matching + three new models in
sub("""\\paragraph{HY-World 1.5 WorldPlay}
WorldPlay is also driven using relative $\\mathrm{SE}(3)$ camera poses and uses
the released trajectory scale of $0.08$ translation and $3^\\circ$ yaw per
step. Its pose-string interface cannot express simultaneous translation and
yaw, so diagonal commands are supplied through the released JSON pose
interface. Backward and backward-diagonal commands use negative longitudinal
translation. The no-op command supplies an identity extrinsic for every frame through the
same JSON pose interface.

""", "")
sub("""\\paragraph{minWM}
minWM accepts""",
"""\\paragraph{Turn matching.}
Larger turns reveal more of the scene that the context never showed, and the
relocation and geometry tests fail far more often on them: above $90^\\circ$
of total turn, relocation fails for almost every model. At their release
settings several baselines turn several times further than our model over
six seconds. Where the interface exposes a continuous turn amount, we
therefore regenerate the six turning commands with a smaller yaw increment so
that turning is closer to ours (Table~\\ref{tab:turn_matching}); forward and
backward rollouts are unchanged. This applies to WorldCam, Astra and
Matrix-Game~3.0. minWM and LingBot~v2 already turn by a similar amount at
their release settings. Matrix-Game~2.0, ABot-World-0 (binary keys) and
Yume-1.5 (text) are reported at their release settings. The smaller
increments were calibrated on right-hand commands, and left-hand commands of
the regenerated models turn less ($4$--$18^\\circ$ against $23$--$58^\\circ$
for right-hand commands); this accounts for most of Matrix-Game~3.0's
left-turn control failures, which are near-static rollouts.

\\begin{table}[t]
\\centering
{
\\small
\\setlength{\\tabcolsep}{3pt}
\\begin{tabular}{lccc}
\\toprule
Model & Release yaw & Matched yaw & Median turn ($^\\circ$) \\\\
\\midrule
Ours (Default)   & -- & -- & $37$ \\\\
minWM            & $3^\\circ$/step & -- & $27$ \\\\
LingBot v2       & $0.75^\\circ$/frame & -- & $29$ \\\\
WorldCam         & $1.5^\\circ$/frame & $0.22^\\circ$/frame & $253\\rightarrow24$ \\\\
Astra            & released presets & presets $\\times0.53$ & $70\\rightarrow38$ \\\\
Matrix-Game 3.0  & mouse $0.1$ & mouse $0.03$ & $185\\rightarrow14$ \\\\
\\bottomrule
\\end{tabular}
}
\\caption{
    Turn matching. Median turn is the median absolute camera yaw over the
    six-second rollout, measured with Pi3X, over the turning commands
    (release $\\rightarrow$ matched). Forward and backward rollouts are not
    regenerated.
}
\\label{tab:turn_matching}
\\end{table}

\\paragraph{minWM}
minWM accepts""")
sub("""primitive. The no-op command holds the identity relative pose $\\mathbf{I}_{3\\times4}$ for""",
"""primitive. For turn matching, the turning commands are regenerated with the
released yaw presets scaled by $0.53$. The no-op command holds the identity relative pose $\\mathbf{I}_{3\\times4}$ for""")
sub("""then applied unchanged across every scene and direction. The no-op command sets $D=I$,""",
"""then applied unchanged across every scene and direction. For turn matching,
the turning commands are regenerated with a yaw of $\\pm0.22^\\circ$ per pixel
frame. The no-op command sets $D=I$,""")
sub("""Keyboard controls are binary, whereas mouse yaw has a continuous magnitude.
Backward input is supported by the released interface but is not exercised in
the model's released benchmark protocol.
""",
"""Keyboard controls are binary, whereas mouse yaw has a continuous magnitude.
Backward input is supported by the released interface but is not exercised in
the model's released benchmark protocol.

\\paragraph{Matrix-Game 3.0}
We use the released distilled 5B model (three sampling steps, no guidance)
through its interactive keyboard--mouse interface, with the same command
mapping as Matrix-Game~2.0 (Table~\\ref{tab:matrix_game_commands}) and mouse yaw
$\\pm0.1$, the only magnitude in the released code. For turn matching, the
turning commands are regenerated with mouse yaw $\\pm0.03$. The model requires
a text prompt; every command uses one fixed caption describing a first-person
view from a small delivery robot on a residential sidewalk, with no motion
words. The conditioning image is the first context frame, centre-cropped to
the model's aspect ratio as for Matrix-Game~2.0.

\\paragraph{LingBot v2}
We use the released 1.3B causal fast model, which is conditioned on per-frame
camera-to-world poses. The release includes no command-to-pose generator, so,
as for WorldCam, we construct one: $\\pm0.25$ units per frame along the camera
axis for forward and backward, $\\pm0.75^\\circ$ yaw per frame for turns, both
together for diagonals, and identity poses for the no-op. The translation step
matches the released example trajectories. Every command uses the caption
``\\emph{A first-person view of an outdoor environment.}''; with the
delivery-robot caption used for other baselines, LingBot~v2 rendered a robot
in third person inside the scene.

\\paragraph{ABot-World-0}
We use the released 5B causal student model with its streaming inference
pipeline (four denoising steps). It is controlled by binary keys: W and S for
forward and backward, and J and L for left and right yaw (A and D strafe and
are not used). Diagonal commands press both keys, the no-op presses none, and
the keys are held for the whole rollout. The prompt is the same
delivery-robot caption as for Matrix-Game~3.0.
""")
sub("""Neutralisation reduces camera drift substantially for Yume and Astra, leaves
minWM and WorldPlay essentially unchanged, and increases drift for WorldCam.""",
"""Neutralisation reduces camera drift substantially for Yume and Astra, leaves
minWM essentially unchanged, and increases drift for WorldCam. The captions
used for LingBot~v2, Matrix-Game~3.0 and ABot-World-0 contain no motion words,
so the same caption is used for directional and no-op rollouts.""")
sub("""Astra, backward--yaw combinations for Matrix-Game diagonals, an
eight-direction trajectory generator for WorldCam, and simultaneous
translation--yaw commands through WorldPlay's JSON interface. For the
stationary evaluation we further supply each model with a no-op command
through its native interface: identity pose sequences for the four
camera-conditioned models (minWM, WorldPlay, Astra, WorldCam), an all-zero
keyboard and mouse-control stream for Matrix-Game, and the composed
still-clause caption for Yume.""",
"""Astra, backward--yaw combinations for Matrix-Game diagonals, and
eight-direction trajectory generators for WorldCam and LingBot~v2. For the
stationary evaluation we further supply each model with a no-op command
through its native interface: identity pose sequences for the four
camera-conditioned models (minWM, Astra, WorldCam, LingBot~v2), all-zero
keyboard and mouse input for Matrix-Game~2.0 and~3.0, no pressed keys for
ABot-World-0, and the composed still-clause caption for Yume.""")

# ---------- conjuration frame indices
sub("""generated-frame indices are $9$ for ours, $4$ for Astra, $1$ for Matrix-Game,
$13$ for minWM, $65$ for WorldCam, and $1$ for WorldPlay and Yume as they are all designed to take different amounts of context.""",
"""generated-frame indices are $9$ for ours, $4$ for Astra, $13$ for minWM, $65$ for
WorldCam, and $1$ for Matrix-Game~2.0 and~3.0, LingBot~v2, ABot-World-0 and
Yume, as they are all designed to take different amounts of context.""")

# ---------- relocation reference
sub("""For each source scene, \\texttt{Reloc-Cal-v2} supplies a frozen reference comprising one representative per family: our flagship \\texttt{pca8}, the six external baselines, and the four real context references used by the released descriptor pack.""",
"""For each source scene, \\texttt{Reloc-Cal-v2} supplies a frozen reference comprising one representative per family: our flagship \\texttt{pca8}, the six external baselines of the original benchmark, and the four real context references used by the released descriptor pack. The reference was frozen before the newer baselines (LingBot~v2, Matrix-Game~3.0 and ABot-World-0) and the turn-matched rollouts were generated; these are scored against it but do not enter it, so no earlier score changes. One original baseline, HY-World~1.5 WorldPlay, remains in the frozen reference although it is no longer evaluated.""")

# ---------- HF section
sub("""16\\% of active rollouts exceed a \\emph{peer-relative} threshold, not""",
    """16\\% of rollouts exceed a \\emph{peer-relative} threshold, not""")
H = pd.read_csv(HERE / 'hf_table.csv').set_index('model')
AB = [('ours_pca8', 'Default'), ('ours_16node', 'Batch64'), ('ours_nocritic', 'No Critic'), ('ours_pca4', 'pca4'),
      ('ours_noatok', 'No Action Tokens'), ('ours_pca2', 'pca2'), ('ours_4node', 'Batch16'), ('ours_noadaln', 'No AdaLN')]
rows = '\n'.join(f"{n}\n  & ${H.loc[k,'median']:+.0f}$\n  & ${H.loc[k,'pct']:.1f}$\n  & ${int(H.loc[k,'n'])}/240$ \\\\" for k, n in AB)
put('tab:hf_losses', "% Review-only full-width table accommodates retained red values.\n\\begin{table*}[t]\n\\centering\n{\n\\small\n\\begin{tabular}{lrrr}\n\\toprule\n"
    "Variant & Median $\\mathcal B$ & $\\mathcal B>150$ (\\%) & $n/N$ \\\\\n\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n}\n\\caption{\n"
    "    High-frequency degradation under \\texttt{HF-Cal-v2}. $\\mathcal B$\n    measures sharpness loss relative to the same-scene median of the six\n"
    "    external baselines and Default, which holds our family's single reference\n    seat. Rates use all $240$ rollouts per model; $n/N$ counts rollouts with\n"
    "    $\\mathcal B>150$. This is a peer-relative exceedance rate, not absolute\n    degradation prevalence. No additional sharpness-quantile exclusion is applied.\n}\n\\label{tab:hf_losses}\n\\end{table*}")
t = t.replace("% Review-only full-width table accommodates retained red values.\n% Review-only full-width table accommodates retained red values.\n",
              "% Review-only full-width table accommodates retained red values.\n")
sub("""        $\\mathcal B$ under \\texttt{HF-Cal-v2} for the six external
        baselines, Default and Batch64, using their active evaluation
        populations ($1{,}809$ rollouts in total).""",
"""        $\\mathcal B$ under \\texttt{HF-Cal-v2} for the eight external
        baselines, Default and Batch64, over all $240$ rollouts per model
        ($2{,}400$ rollouts in total). $^\\dagger$Turning scaled to match ours.""")
sub("""and then evaluated on the active cross-model populations defined in""",
    """and then evaluated on all $240$ rollouts per model, as defined in""")

# ---------- no-op appendix
sub("""Matrix-Game's and WorldPlay's near-zero values therefore suggest suppressed
scene activity but are not an unconfounded measure of freezing.""",
"""The near-zero values of Matrix-Game~2.0 and~3.0, LingBot~v2 and
ABot-World-0 therefore suggest suppressed scene activity but are not an
unconfounded measure of freezing.""")
sub("""minWM                     & $3.0$          & $0.2$ \\\\
Matrix-Game               & $2.1$          & $0.0$ \\\\
WorldPlay                 & $2.3$          & $0.0$ \\\\
WorldCam                  & $6.3$          & $2.8$ \\\\
Astra                     & $19.8$         & $11.2$ \\\\
Yume                      & $45.9$         & $0.8$ \\\\""",
"""minWM                     & $3.0$          & $0.2$ \\\\
Matrix-Game 3.0           & $2.2$          & $0.0$ \\\\
Yume-1.5                  & $45.9$         & $0.8$ \\\\
WorldCam                  & $6.3$          & $2.8$ \\\\
LingBot v2                & $2.5$          & $0.0$ \\\\
Astra                     & $19.8$         & $11.2$ \\\\
ABot-World-0              & $3.4$          & $0.0$ \\\\
Matrix-Game 2.0           & $2.1$          & $0.0$ \\\\""")
sub("""    models and is partly confounded by native bitrate.
}
\\label{tab:anim}""",
"""    models and is partly confounded by native bitrate. Animation skips
    rollouts with fewer than $16$ fully visible tracks ($n=31$ for
    LingBot~v2 and Matrix-Game~3.0, $30$ for Yume, $25$ for Astra).
}
\\label{tab:anim}""")
sub("""minWM            & 0   & 0   & 6   & 31  & 9   \\\\
Matrix-Game      & 0   & 94  & 9   & 0   & 3   \\\\
WorldPlay        & 3   & 16  & 12  & 0   & 12  \\\\
WorldCam         & 3   & 19  & 16  & 0   & 38  \\\\
Astra            & 6   & 44  & 41  & 0   & 6   \\\\
Yume             & 0   & 6   & 25  & 0   & 16  \\\\""",
"""minWM            & 0   & 0   & 6   & 31  & 9   \\\\
Matrix-Game 3.0  & 3   & 3   & 3   & 0   & 0   \\\\
Yume-1.5         & 0   & 6   & 25  & 0   & 16  \\\\
WorldCam         & 3   & 19  & 16  & 0   & 38  \\\\
LingBot v2       & 3   & 6   & 3   & 0   & 38  \\\\
Astra            & 6   & 44  & 41  & 0   & 6   \\\\
ABot-World-0     & 0   & 9   & 9   & 0   & 31  \\\\
Matrix-Game 2.0  & 0   & 94  & 9   & 0   & 3   \\\\""")
sub("""Matrix-Game and Astra show geometric corruption in
$94\\%$ and $44\\%$ of stationary rollouts, respectively.""",
"""Matrix-Game~2.0 and Astra show geometric corruption in
$94\\%$ and $44\\%$ of stationary rollouts, respectively, while LingBot~v2,
WorldCam and ABot-World-0 lose high-frequency detail in $38\\%$, $38\\%$ and
$31\\%$.""")
TEX.write_text(t); print('applied')
