#!/usr/bin/env python3
"""Reframe (user-approved GPT notes): problem = no actions available; representation is both command interface and
measurement; critic turns it into supervision; evaluation = targeted diagnostics; no linearity claim in main text;
legitimacy -> joint pass rate. Keeps the user's wording wherever it fits."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def pat(s): return re.compile(r"\s+".join(re.escape(w) for w in s.split()))
def R(old, new, count=1):
    global T, n
    p = pat(old); c = len(p.findall(T)); assert c == count, (c, old[:80]); T = p.sub(lambda m: new, T); n += 1
def put(a, b, new):
    global T, n
    m = pat(a).search(T); assert m, a[:60]; mb = pat(b).search(T, m.start()); assert mb, b[:60]
    T = T[:m.start()] + new + T[mb.end():]; n += 1

# ---------------- abstract
put("Video is abundant, but the synchronised action annotations",
    "unlabelled real-world video can be used to train world models.",
r"""Video is abundant, but the synchronised action annotations needed to train
controllable world models remain elusive. We consider training a world model
with planar egomotion control when only video is available: no recorded
actions, telemetry, camera calibration or camera trajectories are used. We
turn ordinary unlabelled video into action-supervised training data by
recovering (without training) a data-derived egomotion basis. We track pixel
displacements across frames and exploit the recurring coherent structure
induced by egomotion: principal components analysis (PCA) of these
displacements gives signed, scalable throttle--yaw coordinates that serve both
as control inputs and as measurable motion targets, although the method can
recover only motion axes represented in the data. An online latent critic
distils a frozen decoder--tracker--PCA teacher, supervising the motion the
generator actually renders without backpropagating through the decoder or
tracker; under a fixed training budget, removing it lowers directional control
from $98.8\%$ to $14.2\%$ of rollouts. Despite sustained reverse motion
accounting for less than $1\%$ of the original footage (approximately $6\%$
of training samples after oversampling), our model learns to reverse, scales
its response with command magnitude within the training support, and
combines throttle with steering. Human annotations, rover telemetry, optical
flow and camera pose independently support the recovered coordinates. Because
action-forced rollouts have no paired ground-truth continuation, we evaluate
them with targeted control and quality diagnostics, including
\textit{conjuring} (creating objects out of thin air). Applied to eight
released world models on held-out rover footage, these show that several fail
to realise backward motion or move under no-op commands, whereas our model
reliably reverses and remains stationary when commanded, whilst retaining
competitive generation quality. Ultimately, our results show that unlabelled
real-world video can be used to train world models.""")

# ---------------- introduction
R("""While some \\citep{genie, gamengen2024, olafworld, adaworld} use latent action models to bridge the gap, but these""",
  """Some \\citep{genie, gamengen2024, olafworld, adaworld} use latent action models to bridge the gap, but these""")
put("We train directly on this difficult regime. FrodoBots",
    "recover control inputs from the motion rendered in the pixels.",
r"""We consider training a world model with planar egomotion control when only
video is available: no recorded actions, telemetry, camera calibration or
camera trajectories are used in training. We train directly on this difficult
regime. FrodoBots video~\citep{frodobots} contains low-speed rover journeys
through real cities, with pedestrians, uneven ground, occlusion, weather, lens
contamination, and unstructured interactions. Although FrodoBots also provides
recorded commands and telemetry, we deliberately exclude them from training
and use them only to validate the recovered motion representation. We
therefore treat the videos as unlabelled and recover control inputs from the
motion rendered in the pixels.""")
R("""A further advantage of recovering actions directly from video
is that we can measure the actions realised by the world model
itself.""", """The central advantage of recovering actions directly from video
is that the same representation also measures the actions realised by the
world model itself.""")
R("""motion, allowing us to supervise the generator in the same
action space in which it is conditioned.""", """motion, allowing us to supervise the generator in the same
action space in which it is conditioned. Under a fixed training budget, this
critic raises directional control from $14.2\\%$ to $98.8\\%$ of rollouts.""")
put("\\item We recover an interpretable, signed, and composable egomotion action",
    "each checked against human annotations.",
r"""\item We recover an interpretable, signed egomotion representation directly
from unlabelled real-world video using point tracking and principal
components analysis (PCA), without recorded actions or a learned latent-action
model. The same coordinates serve as the control interface and as a
measurement of the motion a generator renders.

\item We introduce an online latent egomotion critic that turns this
measurable representation into differentiable supervision of generated
motion, without backpropagating through the video decoder or tracker.

\item To evaluate action-forced rollouts, which have no paired reference
continuation, we introduce targeted diagnostics of controllability,
stationarity, and five quality failures (style shift, geometric corruption,
scene relocation, conjuration, and high-frequency degradation), each checked
against human annotations. These complement, rather than replace,
conventional video metrics.""")

# ---------------- related work
R("""labels~\\citep{genie,lapo,lapa,adaworld,olafworld}, which requires training a separate action model and grounding its codes.""",
  """labels~\\citep{genie,lapo,lapa,adaworld,olafworld}, which requires training a separate action model and grounding its codes. Our objective is not an unrestricted latent representation of transitions, but an explicit egomotion interface that can both condition generation and measure realised motion.""")
put("In contrast, we recover signed, continuous,",
    "We do not claim that one action source gives better control than another.",
r"""Rather than reconstructing a full camera trajectory, we recover only the
dominant motion coordinates the control interface needs, with the same
image-space readout on training videos and generated continuations, and
without camera calibration, depth estimation or metric trajectory
reconstruction. Pose estimation also breaks on some videos where tracking
does not (Pi3X returns no valid pose for $129$ of the $1{,}920$ baseline
rollouts we score, Appendix~\ref{app:readout_validation}), whereas tracked
motion yields an action for every window.""")

# ---------------- method 3.1: hypothesis to appendix
put("The action representation provides an inductive bias for scaling, composition",
    "graded response within the training support.",
r"""The signed action coordinates provide an inductive bias for continuous
command scaling, reversal and simultaneous control of several motion axes
(Appendix~\ref{app:theory}). We do not assume that the generator's response
is linear in these coordinates; Section~\ref{sec:controllability} measures
how far these properties are realised: correct sign under pure and combined
commands, and graded response within the training support.""")
R("""action-to-warp mapping. Instead, Eq.~\\ref{eq:implicit_control_affine} hypothesises that, at a fixed
$z_t$, the action-induced change in the velocity field is locally
control-affine, with""", r"""action-to-warp mapping. Instead, we isolate the action-induced change at a
common latent state relative to the semantic no-op command $\mathbf{0}$,
\begin{equation}
\Delta v_\theta(z_t,a)=v_\theta(z_t,a)-v_\theta(z_t,\mathbf{0}),
\label{eq:action_flow_difference}
\end{equation}
and hypothesise that, at a fixed $z_t$, it is locally control-affine,
\begin{equation}
\Delta v_\theta(z_t,a)=G_\theta(z_t)a+\epsilon_\theta(z_t,a),
\label{eq:implicit_control_affine}
\end{equation}
with""")

# ---------------- critic
R("""The code $y$ is an input to the critic, not its output: input-shuffling
experiments show that critic predictions depend predominantly on the
generated latent rather than on $y$:""", """The code $y$ describes the intended motion, whereas the critic's target
$y^{\\mathrm{teach}}$ describes the motion actually rendered; the two need not
agree. Input-shuffling experiments confirm that critic predictions depend
predominantly on the generated latent rather than on $y$:""")
R("""Camera pose would make a poor teacher: it must be estimated on every training sample, breaks on some videos (Section~\\ref{sec:related}), recovers translation only up to scale, and lies outside the command space.""",
  """The teacher reads the same coordinates from generated video as from training video, so no camera-pose teacher is needed; pose would have to be estimated on every training sample, breaks on some videos (Section~\\ref{sec:related}), and recovers translation only up to scale.""")

# ---------------- 4.1 two kinds of evaluation
R("""We score all models with the same frozen CoTracker--PCA readout""",
  """We separate cross-model directional control, which asks whether requested
directions are realised by models whose command units differ, from
within-model response analysis, which asks how realised motion varies with
command magnitude. We score all models with the same frozen CoTracker--PCA readout""")

# ---------------- 4.2 motivation + joint pass rate
R("""Action-forced rollouts lack paired ground-truth continuations. We therefore
evaluate five complementary quality instruments,""", """Counterfactual action-forced rollouts have no paired ground-truth
continuations, so full-reference fidelity metrics cannot say whether a
particular continuation is correct, and distributional metrics such as FVD
assess aggregate realism without testing whether individual rollouts realise
the requested motion. We instead use five targeted diagnostic instruments,""")
R("""We call a rollout
\\emph{legitimate} when it passes the control criterion and all five quality
tests.""", """We report the \\emph{joint pass rate}: the share of rollouts that pass the
control criterion and all five quality tests. These instruments characterise
specific failures and are not a comprehensive measure of video quality.""")
R("""of the full legitimacy criterion.""", """of the joint pass criterion.""")
R("""reducing critic supervision to pca4/pca2 more than
doubles geometric corruption,""", """reducing critic supervision to pca4/pca2 shows more than
twice the geometric corruption,""")
for a, b in [("Default's legitimacy", "Default's joint pass rate"), ("and legitimacy (\\%, passing", "and joint pass rate (\\%, passing"),
             ("Failure rates (\\%) and legitimacy (\\%)", "Failure rates (\\%) and joint pass rate (\\%)"),
             ("All control, quality and legitimacy rates", "All control, quality and joint pass rates"),
             ("Legitimacy is", "The joint pass rate is"), ("Default--baseline legitimacy comparison", "Default--baseline joint-pass comparison"),
             ("$57.1\\%$ legitimacy", "a $57.1\\%$ joint pass rate"), ("legitimacy stays within", "joint pass rate stays within"),
             ("& Legit. &", "& Joint &")]:
    c = T.count(a); T = T.replace(a, b); n += 1; print(c, a)
left = [m.start() for m in re.finditer(r"[Ll]egitima(cy|te\b)", T)]
print("legitimacy/legitimate left at:", [T.count("\n", 0, i) + 1 for i in left])

# ---------------- conclusion
R("""Action forcing evaluation also shows that reference-based evaluation is
insufficient for world models; our controllability and quality tests offer
one way to evaluate them.""", """Because action-forced rollouts have no paired reference, our control and
quality diagnostics complement conventional video metrics rather than replace
them.""")
R("""As a final takeaway, we wish to highlight that world model training no longer
needs to be bounded by the quality of associated action labels.""",
  """As a final takeaway, we wish to highlight that controllable world models can
be trained from video without recorded action labels.""")
open(P, "w").write(T); print("applied", n)
