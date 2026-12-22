#!/usr/bin/env python3
"""Round-3: fixes from the regression check of round-2 edits."""
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
B = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.bib"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:90]); T = T.replace(old, new); n += 1
R(""" Because training data and
domains differ across models, these comparisons do not isolate the effect of
action supervision.""", "")
R("""Rates are over all $32$ no-op contexts, including the two wet-lens contexts
excluded from directional quality.""", """Rates are over all $32$ no-op contexts, including the two wet-lens contexts
excluded from directional quality; on these two, feature-based scores
(relocation, HF, Still) are unreliable (Appendix~\\ref{app:quality_population}).""")
R("""This frozen reference contains
six baselines from our original benchmark (the five original baselines
evaluated here and HY-World~1.5 WorldPlay, which is no longer evaluated) and one
representative of our
family (Default, or the ablation being scored); baselines added later are
scored against it but are not part of it (Appendix~\\ref{app:scene_relocation}).""",
"""This frozen reference contains six external models (minWM, WorldCam and
Astra at release settings, Matrix-Game~2.0, Yume-1.5, and HY-World~1.5
WorldPlay~\\cite{hyworldplay}, which we do not otherwise report) and one
representative of our family (Default, or the ablation being scored); the
later-added baselines are scored against it but are not part of it
(Appendix~\\ref{app:scene_relocation}).""")
R("""(AUC $0.68$): we deploy its family-balanced form even though variants scored
against sibling models agree better with the labels
(Appendix~\\ref{app:val_hf}), so that no model is scored relative to its own
siblings.""", """(AUC $0.68$): we deploy the form whose reference holds one representative per
model family, although some alternatives, including those scored against
other variants of the same model, agree better with the labels
(Appendix~\\ref{app:val_hf}); this ensures that no model is scored relative to
its own variants.""")
R("""which they render as near-static; for Matrix-Game~3.0's left turns this is largely a consequence of our turn matching, which was calibrated on right turns; across the turn-matched models, left turns reach only $4$--$18^\\circ$ (Appendix~\\ref{app:baseline_controls}).""",
  """which they render as near-static. For Matrix-Game~3.0's left turns this is largely a consequence of our turn matching, which was calibrated on right turns: the turn-matched models' left turns reach only $4$--$18^\\circ$ (Appendix~\\ref{app:baseline_controls}).""")
R("""We write $g_k$ for the $(k{+}1)$th
squashed coordinate $a_{k+1}$, so the two-dimensional control input is
$a=(g_0,g_1)$.""", """We write $g_k$ for the $(k{+}1)$th
squashed coordinate; the two-dimensional control input keeps only the first
two, $a=(g_0,g_1)$.""")
R("""Each command's wedge overlays its $30$ rollouts as translucent wedges, so opacity shows density; solid outlines medians, and dashed arcs""",
  """Each command's $30$ rollouts are drawn as overlaid translucent wedges, so opacity shows density; solid lines mark medians and dashed arcs mark""")
R("""Each command's wedge overlays its $30$ rollouts as translucent wedges;""", """Each command's $30$ rollouts are drawn as overlaid translucent wedges;""")
R("""Generation uses LoRA adapters over the frozen Wan2.1-T2V-1.3B backbone.""",
  """The generator is Wan2.1-T2V-1.3B, adapted with LoRA while the backbone stays frozen.""")
R("""high-dimensional and require a full motion field at inference time. We
compress tracked motion with PCA into a signed, low-dimensional action space
that supports direct commands, reversal, and composition. VPT~\\cite{vpt}
pseudo-labels unlabelled video with an inverse-dynamics model trained on a
small labelled set; we require no recorded actions at all.""",
"""high-dimensional and require a full motion field at inference time.
VPT~\\cite{vpt} pseudo-labels unlabelled video with an inverse-dynamics model
trained on a small labelled set. We require no recorded actions: we compress
tracked motion with PCA into a signed, low-dimensional action space that
supports direct commands, reversal, and composition.""")
R("""cases; this
reflects readout noise on real footage rather than a lower bound on model
failure.""", """cases; this
reflects readout noise and residual real motion rather than a lower bound on
model failure.""")
R("""and five quality failures, each checked against human annotations,
including \\textit{conjuring}
(creating objects out of thin air) and geometric corruption.""", """and five quality failures, including \\textit{conjuring} (creating objects
out of thin air) and geometric corruption, whose detectors are each checked
against human annotations.""")
R("""Every
variant except No AdaLN reverses and then weakens beyond this point, by""", """Every
variant except No AdaLN reverses and then weakens beyond a command of about
$-0.5$, by""")
R("Nevertheless, every functional variant recovers", "Nevertheless, every variant except No AdaLN recovers")
R("""On an earlier $13$-model fleet of $3{,}328$ rollouts, only $13$""", """On a $3{,}328$-rollout development fleet ($13$ models), only $13$ rollouts""")
open(P, "w").write(T)
bib = open(B).read(); o = "title={Video PreTraining ({VPT}):"; assert bib.count(o) == 1
open(B, "w").write(bib.replace(o, "title={Video {PreTraining} ({VPT}):")); print("applied", n)
