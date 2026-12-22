#!/usr/bin/env python3
"""Reframe to a feasibility claim (no action labels needed), trim to 8 ICML pages, state frame rates."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:90]); T = T.replace(old, new); n += 1

a0 = T.index("\\begin{abstract}"); a1 = T.index("\\end{abstract}")
T = T[:a0] + r"""\begin{abstract}
Can a controllable world model be trained from real-world video without any
action labels? Synchronised action annotations are scarce, and existing
approaches rely on instrumented platforms, manual annotation, game or
simulated data, or latent actions that lack grounding. We show that
unlabelled video suffices. Tracking pixel displacements across frames and
applying principal components analysis (PCA) recovers, without training, a
data-derived egomotion basis whose leading components act as signed,
scalable and composable throttle--yaw controls; only motion axes present in
the data can be recovered. An online latent critic distils a frozen
decoder--tracker--PCA teacher, grounding the motion the generator renders
without backpropagating through the decoder or tracker. Trained on rover
video with only ${\sim}55$ minutes of sustained reverse motion in a
$2{,}000$-hour corpus, our model learns to reverse, grades its response with
command magnitude within the training support, composes throttle with
steering, and holds still under a no-op command. Because action-forced
rollouts have no paired ground-truth continuation, we also introduce an
evaluation of \textit{controllability}, \textit{stationarity} and five
quality failures, including \textit{conjuring} (creating objects out of thin
air), with each detector checked against human annotations. Under this
evaluation, our label-free model reaches combined control and quality
comparable to public world models trained with action or camera-trajectory
labels.
""" + T[a1:]; n += 1

R("""We instantiate the method by adapting Wan2.1~\\citep{wan21} with LoRA~\\citep{lora2022} on a coherent $88$-hour subset composed of eleven cities from the larger $2{,}000$-hour FrodoBots video dataset. Despite finding only approximately $55$ minutes of sustained
reverse motion in the full corpus, the resulting model learns backward
control and combines it well with steering. Representative qualitative rollouts are provided in
Appendix~\\ref{app:ex}.""",
"""We instantiate the method by adapting Wan2.1~\\citep{wan21} with LoRA~\\citep{lora2022} on an $88$-hour subset of eleven cities from the $2{,}000$-hour FrodoBots dataset. Our aim is not to outperform world models trained with action labels, but to show that such labels are not necessary. From motion recovered in the pixels alone, the model learns backward control from only ${\\sim}55$ minutes of sustained reverse footage, composes it with steering, holds still under a no-op command, and reaches combined control and quality comparable to public world models trained with action or camera-trajectory labels. Representative rollouts are shown in Appendix~\\ref{app:ex}.""")
R("""principal components analysis (PCA), without recorded actions or a learned latent-action model.""",
  """principal components analysis (PCA), and show that it suffices to train a controllable world model, without recorded actions or a learned latent-action model.""")

# 4.4 framing + shorter threshold paragraph
R("""\\label{sec:combined}

Default and minWM pass all criteria""", """\\label{sec:combined}

The combined evaluation asks whether a model trained without action labels
reaches the control and quality of public world models trained with action
or camera-trajectory labels. Default and minWM pass all criteria""")
t0 = T.index("\\paragraph{Threshold sensitivity.}"); t1 = T.index("rollouts for models prone to stasis.", t0) + len("rollouts for models prone to stasis.")
T = T[:t0] + r"""\paragraph{Threshold sensitivity.}
Across 21 settings (the deployed thresholds, plus each of the four quality
thresholds and the near-stasis threshold scaled individually by
$\times0.75$, $\times0.875$, $\times1.125$ or $\times1.25$; conjuration rule
and sign test fixed), Default's legitimacy stays within 54--59\%. minWM's
stays within 54--59\% under the quality thresholds but ranges over 38--68\%
under the near-stasis threshold. Default remains significantly ahead of six
baselines in every setting, of Matrix-Game~3.0 in four, and of minWM in one
(near-stasis threshold reduced by 25\%; context bootstrap with 3{,}000
resamples per setting, no correction for multiple comparisons). The
conclusions are thus robust to the quality thresholds but sensitive to the
treatment of near-static rollouts for models prone to stasis.""" + T[t1:]; n += 1

# conclusion opening
c0 = T.index("Learning grounded actions from unlabelled video is challenging because observed")
c1 = T.index("human-checked quality instruments offer one way to evaluate them.", c0) + len("human-checked quality instruments offer one way to evaluate them.")
T = T[:c0] + r"""We asked whether a controllable world model can be trained from real-world
video without action labels. Tracking pixel displacements and taking their
principal components recovers signed, composable action coordinates with
which our model learns reliable backward control, composable steering and a
stable no-op despite scarce backward footage, reaching combined control and
quality comparable to public world models trained with action or
camera-trajectory labels. Because it needs only video, the approach could
draw on the scale and diversity of real-world footage rather than simulated
or game data; we demonstrate it on $88$ hours of one rover dataset. Because
action-forced rollouts have no paired reference continuation,
reference-based metrics are insufficient for evaluating world models; our
controllability tests and human-checked quality instruments offer one way to
evaluate them.""" + T[c1:]; n += 1

# response figure: keep throttle panel in the main text, move steering panel to the appendix
f0 = T.index("\\begin{figure}[t]\n\\centering\n\\begin{subfigure}[t]{\\columnwidth}\n    \\centering\n    \\includegraphics[\n        width=0.7\\linewidth\n    ]{Figures/response_complete.png}")
f1 = T.index("\\label{fig:response_flip}\n\\end{figure}", f0) + len("\\label{fig:response_flip}\n\\end{figure}")
T = T[:f0] + r"""\begin{figure}[t]
\centering
\includegraphics[width=0.85\columnwidth]{Figures/response_complete.png}
\caption{
    Settled forward and backward throttle response of the ablation variants:
    realised CoTracker--PCA throttle (squashed units) against the commanded
    throttle, after discarding the first two generated chunks; bands show
    $\pm1$ standard error of the mean. Most points use sign-flipped commands
    on held-out windows; positive throttle instead uses sampled forward
    commands on held-out no-op contexts. Dotted lines mark the approximate
    training support. Steering is shown in Appendix~\ref{app:response_details}.
}
\label{fig:response_flip}
\label{fig:response_forward}
\end{figure}""" + T[f1:]; n += 1
R("""\\label{app:response_details}
""", """\\label{app:response_details}

\\begin{figure}[t]
\\centering
\\includegraphics[width=0.85\\columnwidth]{Figures/response_complete_steer.png}
\\caption{Settled steering response of the ablation variants, measured as in
Figure~\\ref{fig:response_flip}.}
\\label{fig:response_steer}
\\end{figure}
""")
R("""Figure~\\ref{fig:response_flip} shows approximately linear steering,
while throttle exhibits a nonlinear response at larger command
magnitudes.""", """Steering responds approximately linearly
(Appendix Figure~\\ref{fig:response_steer}), whereas throttle responds
nonlinearly at larger command magnitudes (Figure~\\ref{fig:response_flip}).""")

# frame rates (user: motion tracked on original 20 FPS video; generation at 16 FPS)
R("""beyond the approximate reverse training support of $-0.3$. Every model is rolled out over""",
  """beyond the approximate reverse training support of $-0.3$. Our model
generates video at $16$ FPS, so each generated $12$-frame chunk spans
$0.75$\\,s and six seconds is eight chunks. Every model is rolled out over""")
R("""corresponding to $12$ RGB frames or $0.75$\\,s at $16$\\,fps. It then generates
eight autoregressive chunks, corresponding to $96$ RGB frames or $6.0$\\,s.
The complete context-plus-generation clip therefore contains $108$ RGB frames
and spans $6.75$\\,s.""", """corresponding to $12$ RGB frames ($0.6$\\,s of the original $20$ FPS video). It
then generates eight autoregressive chunks at the $16$ FPS output rate,
corresponding to $96$ RGB frames or $6.0$\\,s. The complete
context-plus-generation clip therefore contains $108$ RGB frames and spans
$6.75$\\,s at $16$ FPS.""")
R("""Representative continuations seeded with approximately $0.5$ seconds of real""",
  """Representative continuations seeded with $12$ frames ($0.6$\\,s) of real""")
R("""to generate 7 chunks (or roughly 6 seconds) of content autoregressively, which at 16 FPS""",
  """to generate 8 chunks (96 frames, 6.0 seconds at 16 FPS) autoregressively, which at 16 FPS""")
open(P, "w").write(T); print("applied", n)
