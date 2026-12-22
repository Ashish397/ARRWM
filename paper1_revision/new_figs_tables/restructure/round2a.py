#!/usr/bin/env python3
"""Round-2a: fixes for regressions found in the round-1 edits."""
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:90]); T = T.replace(old, new); n += 1
R("""training support of $-0.3$, and weakens at larger magnitudes. All
variants weaken beyond this point, but by different amounts: at the
most negative command, Batch64 retains a realised throttle of about
$-0.2$ and Default about $-0.1$, whereas Batch16, pca4 and pca2
return to approximately zero.""", """training support of $-0.3$, and weakens at larger magnitudes. Every
variant except No AdaLN reverses and then weakens beyond this point, by
different amounts: at the most negative command, Batch64 retains a realised
throttle of about $-0.2$ and Default about $-0.1$, whereas Batch16, pca4,
pca2 and No Act Tok return to approximately zero.""")
R("""which was calibrated on right turns and yields left turns of only $4$--$18^\\circ$ (Appendix~\\ref{app:baseline_controls}).""",
  """which was calibrated on right turns; across the turn-matched models, left turns reach only $4$--$18^\\circ$ (Appendix~\\ref{app:baseline_controls}).""")
R("""rollouts; residual scene animation under the no-op is examined in
Appendix~\\ref{app:stationary_results}. Together""", """rollouts. Together""")
R("""All ablation differences are from single training runs.
Batch64 is close""", """Batch64 is close""")
R("""the critic is therefore also conditioned on its
own regression target, which the shuffling test bounds as a minor input. $W_g$
applies weight $1$ to the first two components and a relative weight of $0.33$
to the auxiliary group, with a separate mean over each group:""",
"""the critic is therefore also conditioned on its
own regression target, although the shuffling test shows that this input has
little influence on its predictions. $W_g$ weights the squared errors of the
first two components by $1$ and those of the auxiliary group by $0.33$, with a
separate mean over each group:""")
R("""Table~\\ref{tab:control_ablation} gives control failure by command for the ablations in the
format of Table~\\ref{tab:control_external}; Figures~\\ref{fig:wedge_g0} and~\\ref{fig:wedge_g1}
show their realised-throttle and steering wedges.""", """Table~\\ref{tab:control_ablation} gives control failure by command for the ablations in the
format of Table~\\ref{tab:control_external}.""")
R("Panels and smoothing follow Fig.~\\ref{fig:following_dir}.", "Panels and smoothing follow Fig.~\\ref{fig:following_8pca}.")
R("""We therefore check it indirectly: through the explained variance and
coherent flow structure of the recovered components, and more directly
through their agreement""", """We therefore check it indirectly, through the explained variance and
coherent flow structure of the recovered components, and more directly,
through their agreement""")
R("""This frozen reference contains
the six baselines of our original benchmark and one representative""", """This frozen reference contains
six baselines from our original benchmark (the five original baselines
evaluated here and one earlier baseline that is no longer evaluated) and one
representative""")
R("bands show\n    $\\pm1$ SEM (Appendix", "bands show\n    $\\pm1$ standard error of the mean (Appendix")
R("""We write $g_k$ for the $(k{+}1)$th
coordinate, so the control input is $a=(g_0,g_1)$.""", """We write $g_k$ for the $(k{+}1)$th
squashed coordinate $a_{k+1}$, so the two-dimensional control input is
$a=(g_0,g_1)$.""")
R("""and five human-checked quality failures, including""", """and five quality failures, each checked against human annotations,
including""")
R("human-validated quality instruments", "human-checked quality instruments")
R("""Across 21 evaluation settings (the deployed thresholds, and each
of the five thresholds (style $0.72$, geometry $0.5$, relocation $50$
inliers, HF $150$, near-stasis $600$ inliers) scaled individually by $\\times0.75$,
$\\times0.875$, $\\times1.125$ and $\\times1.25$),""", """Across 21 evaluation settings (the deployed thresholds, plus each
of five thresholds scaled individually by $\\times0.75$, $\\times0.875$,
$\\times1.125$ and $\\times1.25$; deployed values: style $0.72$, geometry
$0.5$, relocation $50$ inliers, HF $150$, near-stasis $600$ inliers),""")
open(P, "w").write(T); print("applied", n)
