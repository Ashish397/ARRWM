#!/usr/bin/env python3
"""Round-1 edits from the ICML reviewer pass (method + evaluation reviewers). Editing only; no numbers invented."""
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read()
n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:80]); T = T.replace(old, new); n += 1

# --- abstract ---
R("""Despite sustained reverse motion making up
less than $1\\%$ of the footage (approximately $6\\%$ of optimiser samples
after oversampling), our model learns to reverse, scale its response with
command magnitude, and compose throttle with steering.""",
"""Despite only ${\\sim}55$ minutes of sustained reverse motion in a
$2{,}000$-hour corpus (approximately $6\\%$ of training samples after
oversampling), our model learns to reverse, increases its response with
command magnitude within the training support, and keeps the correct throttle
and steering signs under combined commands.""")
R("""Applied to held-out rover footage through each
baseline's released control interface, it reveals""", """Applied to held-out rover footage through each
baseline's native control interface, it reveals""")
R("""and is on par with the best
label-trained baseline when control and quality are assessed jointly.""",
"""and is on par with the best
label-trained baseline when control and quality are assessed jointly
($57.1\\%$ versus $56.7\\%$; the difference is not significant).""")

# --- introduction ---
R("these often prove to lack any meaningful grounding (cross context action identifiability)",
  "these may lack consistent grounding across contexts (cross-context action identifiability)")
R("with each quality instrument validated against human annotations.",
  "with each quality instrument checked against human annotations.")

# --- 3.1 ---
R("""approximately transfer to the velocity field (Appendix~\\ref{app:theory}). This
motivates the signed action coordinates recovered in Section~\\ref{sec:pca}. We
test these properties empirically in Section~\\ref{sec:controllability}.""",
"""approximately transfer to the velocity field (Appendix~\\ref{app:theory}). This
motivates the signed action coordinates recovered in Section~\\ref{sec:pca}. We
do not measure the velocity field directly; Section~\\ref{sec:controllability}
tests the behavioural consequences in the realised motion: correct sign under
pure and combined commands, and graded response within the training
support.""")
# --- 3.2 ---
R("""Let $\\bar m$ denote
the training-set mean of $m$ and $U=[u_1,\\ldots,u_d]$ the $d$ leading
principal directions""", """Let $\\bar m$ denote
the training-set mean of $m$ and $U=[u_1,\\ldots,u_d]$ the $d=8$ leading
principal directions""")
# --- 3.3 ---
R("""yields a one-step clean latent estimate $\\hat{x}_{\\mathrm{clean}}$, which the
teacher evaluates""", """yields a one-step clean latent estimate
$\\hat{x}_{\\mathrm{clean}}=x_t+(1-t)\\,v_\\theta(z_t,a)$, which the
teacher evaluates""")
R("""\\in\\mathbb{R}^{8},
\\label{eq:teacher_readout}""", """\\in\\mathbb{R}^{8}.
\\label{eq:teacher_readout}""")
R("""Input-shuffling experiments show that critic predictions depend predominantly
on the generated latent rather than the conditioning motion code
(Appendix~\\ref{app:implementation}).""",
"""Input-shuffling experiments show that critic predictions depend predominantly
on the generated latent rather than the conditioning motion code: for
throttle, the latent accounts for 91--96\\% of prediction variance and the
code for 2--6\\% (Appendix~\\ref{app:implementation}).""")
R("""Here, $D_{\\bar\\phi}$ denotes the critic with its parameters held fixed during
the generator update, and $y$ is the PCA code of the real training chunk from
which $a=y_{1:2}$ was obtained. The auxiliary component group receives a
relative loss weight of $0.33$:""",
"""Here, $D_{\\bar\\phi}$ denotes the critic with its parameters held fixed during
the generator update, and $y$ is the PCA code of the real training chunk from
which $a=y_{1:2}$ was obtained; the critic is therefore also conditioned on its
own regression target, which the shuffling test bounds as a minor input. $W_g$
applies weight $1$ to the first two components and a relative weight of $0.33$
to the auxiliary group, with a separate mean over each group:""")

# --- 4 setup ---
R("""sustained reverse windows (${\\sim}55$ minutes). We oversample these $6\\times$,
so that reverse windows account for approximately $5.9\\%$ of optimiser
samples; all variants use the same sampling procedure.""",
"""sustained reverse windows (${\\sim}55$ minutes). We oversample these $6\\times$
(six copies of each), so that they make up $3{,}792$ of the $63{,}792$
training windows ($5.9\\%$); all variants use the same sampling procedure.""")
R("""\\texttt{Batch64}). All other training settings follow \\texttt{Default} unless
specified in Appendix~\\ref{app:implementation}.""",
"""\\texttt{Batch64}; the learning rate is scaled with batch size,
Appendix~\\ref{app:compute}). All other training settings follow
\\texttt{Default} unless specified in Appendix~\\ref{app:implementation}. Each
variant is a single training run, so ablation differences carry no
training-variance estimate.""")
R("""settings. Because command units differ, we compare realised direction,""",
"""settings. The matched median turns are $24^\\circ$ (WorldCam), $38^\\circ$
(Astra) and $14^\\circ$ (Matrix-Game~3.0), against $37^\\circ$ for ours.
Because command units differ, we compare realised direction,""")

# --- 4.1 ---
R("""not near-static. We report all directional results over $240$ rollouts
per model,""", """not near-static. The test checks only the sign of each commanded
axis: it imposes no minimum magnitude beyond the near-stasis check and does
not constrain uncommanded axes. We report all directional results over $240$
rollouts per model,""")
R("""Because we also use CoTracker--PCA to derive our training labels, we
validate its direction estimates against independent measurements.""",
"""Because we also use CoTracker--PCA to derive our training labels, and the
critic distils this same readout, the generator is optimised towards the
control measurement itself. We therefore validate its direction estimates
against independent measurements.""")
R("""approximately $-0.7$. Its magnitude increases until a command
of approximately $-0.5$, before weakening beyond the observed
training support. As batch size or the number of critic-supervised PCA
dimensions is reduced, the reverse curves also bend back toward zero at
progressively larger negative command magnitudes.""",
"""approximately $-0.7$. Its magnitude increases until a command
of approximately $-0.5$, already beyond the approximate reverse
training support of $-0.3$, and weakens at larger magnitudes. All
variants weaken beyond this point, but by different amounts: at the
most negative command, Batch64 retains a realised throttle of about
$-0.2$ and Default about $-0.1$, whereas Batch16, pca4 and pca2
return to approximately zero.""")
R("""Matrix-Game~3.0 fails mainly on pure turns and LingBot~v2 on pure right turns, which they render as near-static.""",
"""Matrix-Game~3.0 fails mainly on pure turns and LingBot~v2 on pure right turns, which they render as near-static; for Matrix-Game~3.0's left turns this is largely a consequence of our turn matching, which was calibrated on right turns and yields left turns of only $4$--$18^\\circ$ (Appendix~\\ref{app:baseline_controls}).""")
R("""and $85.8\\%$, respectively, demonstrating that both are critical for
reliable action following.""", """and $85.8\\%$, respectively, indicating that both are critical for
reliable action following in our setup.""")
R("Control failure by command (\\%) for our flagship and the external baselines;",
  "Control failure by command (\\%) for Default and the external baselines;")
R("""Realised throttle $g_0$ under eight commands.""", """Realised throttle (first PCA coordinate, $g_0$) under eight commands.""")

# --- 4.2 ---
R("""frames as alternative views of the place. The reference contains one
representative per model family, with each ablation replacing Default when
scored.""", """frames as alternative views of the place. This frozen reference contains
the six baselines of our original benchmark and one representative of our
family (Default, or the ablation being scored); baselines added later are
scored against it but are not part of it (Appendix~\\ref{app:scene_relocation}).
Each instrument was chosen among candidates on the same annotations it is
reported on, so these agreements are in-sample; HF is the weakest
(AUC $0.68$).""")
R("""Batch64 is close to Default's legitimacy""", """All ablation differences are from single training runs.
Batch64 is close to Default's legitimacy""")
R("""over the $240$ directional rollouts per model; lower is better except for legitimacy. No-op is the stationary-command failure rate (\\%) over $32$ contexts (Section~\\ref{sec:stationarity}), with no-op rollouts at each model's release settings; it is not part of legitimacy. Relocation and HF use one reference seat per model family.""",
"""over the $240$ directional rollouts per model; lower is better except for legitimacy. Ctrl.\\ includes near-static rollouts. No-op is the stationary-command failure rate (\\%) over $32$ contexts (Section~\\ref{sec:stationarity}); it is not part of legitimacy. Relocation and HF use the frozen reference described in Section~\\ref{sec:quality}.""")

# --- 4.3 ---
R("""dynamics. We continue the same $32$ contexts under each model's no-op command
and flag rollouts""", """dynamics. We continue the same $32$ contexts under each model's no-op command
and flag rollouts""")
R("""geometric corruption can break correspondences without moving the viewpoint.
On real no-op continuations,""", """geometric corruption can break correspondences without moving the viewpoint.
Our models receive the calibrated null command $a_{\\mathrm{null}}$
(Eq.~\\ref{eq:null_action}); the baselines receive the zero or identity input
of their interfaces, with motion-referring words removed from the Yume and
Astra prompts (Appendix~\\ref{app:baseline_controls}). On real no-op continuations,""")
R("""Default and all
functional ablations have no flagged no-op rollouts, whereas removing AdaLN
raises failure to $78\\%$.""", """Default and every ablation
except No AdaLN ($78\\%$) and No Critic ($3\\%$) have no flagged no-op
rollouts; residual scene animation under the no-op is examined in
Appendix~\\ref{app:stationary_results}.""")

# --- 4.4 threshold ---
R("""of the five thresholds scaled individually by""", """of the five thresholds (style $0.72$, geometry $0.5$, relocation $50$
inliers, HF $150$, near-stasis $600$ inliers) scaled individually by""")
R("""The conjuration criterion is held fixed throughout.""",
  """The conjuration rule and the sign test are held fixed throughout, and no
correction is made for multiple comparisons.""")

# --- conclusion ---
R("""motion, and noise, yet solving this problem is essential for scaling world
models beyond costly instrumented datasets.""", """motion, and noise, yet solving this problem is important for scaling world
models beyond costly instrumented datasets.""")
R("""recovers a reversible, composable, and locally linear action space with which we learn reliable backward control and composable steering despite scarce backward footage. Crucially, this approach can exploit the scale and diversity of real-world
footage rather than restricting world-model training to simulated environments
or videos collected within games.""",
"""recovers signed, composable, low-dimensional action coordinates with which our model learns reliable backward control and composable steering despite scarce backward footage. Because it needs only video, this approach could exploit the scale and diversity of real-world
footage rather than restricting world-model training to simulated environments
or videos collected within games; we demonstrate it on $88$ hours of one rover dataset.""")

# --- appendix A (theory) ---
R("""    \\Delta v_\\theta(z_t,\\lambda a_1+\\gamma a_2)
    &\\approx
    \\lambda\\Delta v_\\theta(z_t,a_1)
    +
    \\gamma\\Delta v_\\theta(z_t,a_2),\\\\
    \\Delta v_\\theta(z_t,-a)
    &\\approx
    -\\Delta v_\\theta(z_t,a),\\\\
    v_\\theta(z_t,0)
    &\\approx
    v_\\theta(z_t).""",
"""    \\Delta v_\\theta(z_t,\\alpha a+\\beta a')
    &\\approx
    \\alpha\\Delta v_\\theta(z_t,a)
    +
    \\beta\\Delta v_\\theta(z_t,a'),\\\\
    \\Delta v_\\theta(z_t,-a)
    &\\approx
    -\\Delta v_\\theta(z_t,a).""")
R("""The
zero command provides the common reference from which every action-induced
change is measured.""", """The
no-op command provides the common reference from which every action-induced
change is measured, with $\\Delta v_\\theta(z_t,\\mathbf{0})=0$ by definition.
Because $\\|a_{\\mathrm{null}}\\|<0.025$, we write $G_\\theta(z_t)a$ rather than
$G_\\theta(z_t)(a-a_{\\mathrm{null}})$ and treat reversal about the numerical
origin. These relations concern the instantaneous velocity at a fixed $z_t$;
because $G_\\theta$ changes along the sampling trajectory, they need not hold
exactly for the integrated sample, which is what we evaluate.""")
R("""\\lambda a,\\qquad
a_1+a_2,\\qquad""", """\\alpha a,\\qquad
a+a',\\qquad""")
R("""assumption rather than a property guaranteed by PCA; we verify it through
the explained variance and coherent flow structure of the recovered
components.""", """assumption rather than a property guaranteed by PCA, and the principal
directions are orthogonal by construction whereas the columns of $J(c)$ need
not be. We therefore check it indirectly: through the explained variance and
coherent flow structure of the recovered components, and more directly
through their agreement with rover telemetry and human labels
(Figure~\\ref{fig:basis}c,d; Appendix~\\ref{app:readout_validation}).""")

# --- appendix E ---
R("""The target $y$ is the real training window's per-frame PCA projection,
scaled and tanh-squashed componentwise, then mean-pooled within the target
chunk.""", """The target $y$ is the real training window's chunk-level PCA projection
(Section~\\ref{sec:pca}), scaled and tanh-squashed componentwise and shared by
the chunk's three latent frames.""")
R("""Since Wan is a flow model, 20 diffusion steps suffice to generate with minimal loss in quality which subsequently increases""",
  """In our qualitative checks, 20 sampling steps generate with little visible loss in quality, which increases""")

# --- appendix: conjuration deployment stats (recomputed from current Tables 3-4 / final flags) ---
R("""Deployed over the full directional fleet, capped at six seconds of generation
per rollout, the instrument flags $2.1\\%$ of rollouts. The rate is highly
non-uniform: minWM is flagged in $19.9\\%$ of its rollouts, compared with
$0.84\\%$ across our seven variants and $0.23\\%$ across the other five external
baselines.""", """Deployed over the full directional fleet ($16$ models, $240$ rollouts
each), capped at six seconds of generation per rollout, the instrument flags
$1.6\\%$ of rollouts ($60/3{,}840$). The rate is highly non-uniform: minWM is
flagged in $16.2\\%$ of its rollouts ($39/240$), compared with $0.8\\%$
across our eight variants ($15/1{,}920$) and $0.4\\%$ across the other seven
external baselines ($6/1{,}680$).""")
R("""variants. Each translucent wedge represents one of $256$ rollouts;""", """variants. Each translucent wedge represents one of $240$ rollouts;""")

# --- appendix M ---
R("""We wish to highlight that we train on unsupervised video with a recovered affine action basis whereas minwm need well labelled data.""",
  """Default is trained on unlabelled video with a recovered action basis, whereas minWM is trained with action labels.""")
open(P, "w").write(T); print("applied", n)
