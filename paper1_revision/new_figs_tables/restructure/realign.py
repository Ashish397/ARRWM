#!/usr/bin/env python3
"""Realign abstract/intro/related work/conclusion to the user's original framing and voice
(backups/ActionForcing.tex.before_restructure_apply_20261209_0306), keeping current numbers and
no-superiority rules. Alternative action sources described as costly/long, not as bad."""
import re
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    pat = re.compile(r"\s+".join(re.escape(w) for w in old.split()))
    c = len(pat.findall(T)); assert c == count, (c, old[:90]); T = pat.sub(lambda m: new, T); n += 1
def span(a, b):
    pa = re.compile(r"\s+".join(re.escape(w) for w in a.split())); m = pa.search(T); assert m, a[:60]
    pb = re.compile(r"\s+".join(re.escape(w) for w in b.split())); mb = pb.search(T, m.start()); assert mb, b[:60]
    return m.start(), mb.end()
def put(a, b, new):
    global T, n
    i, j = span(a, b); T = T[:i] + new + T[j:]; n += 1

# ---- abstract: the user's original, numbers/claims kept current
put("Can a controllable world model be trained from real-world video without any",
    "fall within their range.", r"""We are living through a golden age of video: cameras are ubiquitous,
storage is inexpensive, and vast amounts of footage are recorded every day.
Yet the synchronised action annotations needed to train controllable world
models remain elusive. Existing approaches make use of instrumented
platforms with calibrated sensors, costly manual annotation, or separately
trained latent-action models. We instead turn ordinary unlabelled video into
action-supervised training data by recovering (without training) a
data-derived egomotion basis. We track pixel displacements across frames and
exploit the recurring coherent structure induced by egomotion to obtain
grounded control signals directly. A method as simple as principal components
analysis (PCA) performs this: the leading components provide signed,
scalable, and composable throttle--yaw controls, although the method can
recover only motion axes represented in the data. To prevent a high-capacity
video DiT from exploiting pixel-level supervision, an online latent critic
distils a frozen decoder--tracker--PCA teacher without backpropagating
through the decoder or tracker. Finally, we critique the use of video
generation metrics to evaluate world models and introduce an alternative
evaluation that requires no paired ground-truth continuation. We measure
\textit{controllability}, \textit{stationarity}, \textit{conjuring} (creating
objects out of thin air), \textit{geometric integrity} and other quality
failures that conventional video metrics miss. Despite sustained reverse
motion accounting for less than $1\%$ of the original footage (approximately
$6\%$ of training samples after oversampling), our model learns to reverse,
scales its response with command magnitude within the training support, and
composes throttle with steering. Cross-model action forcing on held-out rover
footage, using the baselines' released control interfaces, reveals that
several evaluated systems fail to realise backward motion or move under no-op
commands. Our model reliably reverses and remains stationary when commanded,
whilst retaining compositional control and competitive generation quality.
Ultimately, our results show that unlabelled real-world video can be used to
train world models, removing the shackles of action labels from world-model
research and training.""")

# ---- introduction
R("""use latent action models to bridge the gap, these may lack consistent grounding across contexts (cross-context action identifiability).""",
  """use latent action models to bridge the gap, but these require training and grounding a separate action model.""")
put("Our approach rests on one idea: the same egomotion produces the same broad",
    "motion field is needed at inference time.", r"""Our approach rests on one primary idea: pixel movements within
a frame follow the same broad patterns for the same egomotion
directions. When principal components of these pixel vectors
are taken over a large corpus, dominant egomotion patterns
emerge clearly. We use this as an action space, as it is
scalable, sign-reversible, and composable across
multiple directions. We use the coordinates of the two highest-variance
components as the egomotion input and thus avoid
conditioning on dense flow or raw tracks
directly~\citep{flovd,motionprompting,onlyflow}. This means we
do not need to construct a full target motion field at
inference time.""")
put("Recovering actions from video also lets us measure the actions the world",
    "action space in which it is conditioned.", r"""A further advantage of recovering actions directly from video
is that we can measure the actions realised by the world model
itself. Recorded commands describe intended motion but cannot
tell us whether the generator actually follows them. We exploit
this property by training an online critic to estimate realised
motion, allowing us to supervise the generator in the same
action space in which it is conditioned.""")
put("Our aim is not to outperform world models trained with action labels",
    "Representative rollouts are shown in Appendix~\\ref{app:ex}.",
    r"""Despite finding only approximately $55$ minutes of sustained reverse motion in the full corpus, the resulting model learns backward control, combines it well with steering, and holds still under a no-op command. Representative rollouts are shown in Appendix~\ref{app:ex}.""")
R("""principal components analysis (PCA), and show that it suffices to train a controllable world model without recorded actions.""",
  """principal components analysis (PCA), without recorded actions or a learned latent-action model.""")
put("We argue that standard reference-based video metrics are ill-suited to",
    "with each quality instrument checked against human annotations.",
    r"""We show that standard video evaluation metrics are inadequate for
world models, where action-forced rollouts have no paired reference to judge against. We introduce an example of an action-forcing evaluation without paired ground-truth continuations that measures controllability, stationarity, and five quality failures (style shift, geometric corruption, scene relocation, conjuration, and high-frequency degradation), each checked against human annotations.""")

# ---- related work: describe alternatives by cost, not as bad
R("""We evaluate alongside minWM, WorldCam, Astra,""", """We compare against minWM, WorldCam, Astra,""")
R("""labels~\\citep{genie,lapo,lapa,adaworld}, but their codes can be opaque and inconsistent across contexts~\\citep{olafworld}.""",
  """labels~\\citep{genie,lapo,lapa,adaworld,olafworld}, which requires training a separate action model and grounding its codes.""")
R("""Our actions come directly from tracked motion at negligible cost, whereas pose-derived actions require per-video camera estimation, which fails on some dynamic or low-texture footage (as Pi3X does on some rollouts here), and latent-action models require training a separate model.""",
  """Our actions come directly from tracked motion at little cost, whereas pose-derived actions require per-video camera, depth or calibration estimation, and latent-action models require training a separate model.""")

# ---- conclusion: the user's original voice
put("We asked whether a controllable world model can be trained from real-world",
    "controllability tests and human-checked quality instruments offer one way to evaluate them.",
    r"""Learning grounded actions from unlabelled video is challenging because observed
motion entangles camera egomotion with scene geometry, independent object
motion, and noise, yet solving this problem is essential for scaling world
models beyond costly instrumented datasets. We show that using a simple pixel
tracker to derive pixel vector fields and finding their principal components
recovers a reversible, composable, and scalable action space with which we
learn reliable backward control, composable steering and a stable no-op
despite scarce backward footage. Crucially, this approach can exploit the
scale and diversity of real-world footage rather than restricting world-model
training to simulated environments or videos collected within games; we
demonstrate it on $88$ hours of one rover dataset.""")
R("""($1.1$ FPS at $48$ sampling steps on one GH200; Appendix~\\ref{app:implementation}).""",
  """($1.1$ FPS at $48$ sampling steps on one GH200; Appendix~\\ref{app:implementation}).

Action forcing evaluation also shows that conventional reference-based quality
evaluation is insufficient for world models. Our controllability tests and
human-checked quality instruments offer one way in which world-model
evaluation can be done.

As a final takeaway, we wish to highlight that world model training no longer
needs to be bounded by the quality of associated action labels.""")
open(P, "w").write(T); print("applied", n)
