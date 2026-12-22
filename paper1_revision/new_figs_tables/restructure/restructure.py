#!/usr/bin/env python3
"""ICML restructure of ActionForcing.tex (2026-12-09). Writes the result in place; backup made beforehand."""
import re, sys
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read()

def idx(s, start=0):
    i = T.find(s, start); assert i >= 0, ("missing", s[:60]); assert T.find(s, i + 1) < 0 or start, ("not unique", s[:60]); return i
def block(a, b, incl_b=True):
    """text from marker a up to (and incl.) marker b"""
    i = idx(a); j = T.find(b, i); assert j >= 0, ("missing end", b[:60]); j = j + len(b) if incl_b else j
    return T[i:j]
def replace(old, new):
    global T
    assert T.count(old) == 1, ("count", T.count(old), old[:70]); T = T.replace(old, new)

# ---------- capture blocks that move ----------
fig_tracked = block("\\begin{figure*}[t]\n\\centering\n\\includegraphics[width=\\textwidth]\n{Figures/taipei_17683_2p5s.png}", "\\end{figure*}")
fig_following = block("\\begin{figure}[t]\n\\centering\n\\includegraphics[\nwidth=0.8\\columnwidth\n]{Figures/following_8node8pca_by_REALdir_select.png}", "\\end{figure}")
gt_para = block("\\paragraph{GT continuation can masquerade as control.}", "Appendix~\\ref{app:extended_control}.")
fig_nocritic = block("\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{Figures/wedge_throttle_ablation.png}", "\\end{figure}")
tab_ctrl_abl = block("\\begin{table}[t]\n\n\\centering\n{\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}l*{8}{r}@{}}\n\\toprule\nCommand", "\\end{table}")
fig_grid = block("\\begin{figure}[t]\n\n\\centering\n\n\\begin{subfigure}{\\columnwidth}\n\\centering\n\\includegraphics[width=0.8\\columnwidth]{Figures/failure_grid_external.png}", "\\end{figure}")
grid_desc = block("Figures~\\ref{fig:failure_grid_external}\nand~\\ref{fig:failure_grid_ablations} reveal distinct failure profiles.", "geometry failures.")
hyp_para = block("These failure profiles also motivate our use of real-world\nvideo.", "than resolving them.")
theory_affine = block("The action representation determines the geometry that the conditional model\nis asked to learn.", "must then be inferred separately.")
theory_scene = block("The visual realization of a command nevertheless remains scene dependent.", "approximation concerns only how the low-dimensional\ncommand selects and combines these scene-dependent responses.")
theory_eq5 = block("When $\\epsilon_\\theta$ is small over the operational action range, the model", "their geometry to the flow.")
theory_eq7 = block("Let $\\xi_{s,n}\\in\\mathbb{R}^2$ denote the unobserved planar egomotion of", "be globally linear.")
theory_recur = block("Rover egomotion produces coherent global motion patterns that recur", "scene-specific residual motion.")
theory_eq8 = block("Let $\\bar m=\\mathbb{E}[m]$ denote the training-set mean. We compute", "components.")
eq3 = block("\\begin{equation}\n\\Delta v_\\theta(z_t,a)\n=\nv_\\theta(z_t,a)", "\\end{equation}")
eq4 = block("\\begin{equation}\n\\Delta v_\\theta(z_t,a)\n=\nG_\\theta(z_t)a", "\\end{equation}")
eq6 = block("\\begin{equation}\nm =\n\\begin{bmatrix}", "\\end{equation}")
eq9 = block("\\begin{equation}\np = U^\\top(m-\\bar m).", "\\end{equation}")
eq10_on = block("The PCA origin represents the mean tracked-motion field $\\bar m$,", "semantic no-egomotion command.")
eq11 = block("\\begin{equation}\ny^{\\mathrm{teach}}", "\\end{equation}")
eq12 = block("\\begin{equation}\n\\hat y_\\phi", "\\end{equation}")
eq13 = block("\\begin{equation}\n\\mathcal{L}_{\\mathrm{crit}}", "\\end{equation}")
wc_sent = block("Here $c = 1/16$ and $W_c=", "without expanding the two-dimensional control interface.")
eq14 = block("\\begin{equation}\n\\mathcal{L}_{\\mathrm{act}}", "\\end{equation}")
eq15 = block("\\begin{equation}\n\\mathcal{L}_{\\mathrm{gen}}", "\\end{equation}")
cross_para = block("For cross-model evaluation, we use $32$ low-egomotion contexts from held-out", "separately from the directional fleet.")
ctrl_first = block("We evaluate all models using the same frozen CoTracker--PCA\nreadout", "of this limitation.")
resp_para = block("\\paragraph{Response follows the data support.}", "despite its extreme scarcity.")
fig_resp = block("\\begin{figure}[t]\n\\centering\n\\begin{subfigure}[t]{\\columnwidth}", "\\end{figure}")
bwd_para = block("\\paragraph{Backward composition distinguishes the models.}", "control test in 95.6\\% (86/90).")
fig_wedge = block("\\begin{figure}[t]\n\\centering\n\\includegraphics[\nwidth=\\columnwidth\n]{Figures/wedge_all_g0.png}", "\\end{figure}")
fail_para = block("\\paragraph{Control failure by command.}", "for \\texttt{Default} and \\texttt{Batch64}.")
tab_ctrl_ext = block("\\begin{table}[t]\n\n\\centering\n{\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}l*{9}{r}@{}}", "\\end{table}")
tab_instr = block("\\begin{table*}[t]\n\\centering\n\\small\n\\begin{tabularx}", "\\end{table*}")
comb_agree = block("Combining the five quality instruments, the presence of", "of the full legitimacy criterion.")
prof_para = block("Table~\\ref{tab:quality_all} shows distinct failure profiles.", "but these gains accompany poor action following.")
tab_qall = block("\\begin{table}[t]\n\\centering\n{\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrrr}\n\\toprule\nModel & Style & Geom. & Reloc. & Conj. & HF & Ctrl. & Legit. \\\\\n\\midrule\nDefault & 2.5 & 15.8 & 20.0 & 1.2 & 16.2 & 1.2 & 57.1 \\\\\nminWM", "\\end{table}")
tab_qabl = block("% Review-only full-width table accommodates retained red values.\n\\begin{table}[t]", "\\end{table}")
legit_para = block("Default and minWM pass all criteria at similar rates\n(Table~\\ref{tab:quality_all})", "relocation and HF degradation.")
thresh_para = block("\\paragraph{Threshold sensitivity.}", "rollouts for models prone to stasis.")
limits_para = block("Our method is both strengthened and limited by its core data dependency:", "We do not separately ablate reverse-motion oversampling.")
for name in ["fig_tracked","fig_following","gt_para","fig_nocritic","tab_ctrl_abl","fig_grid","grid_desc","hyp_para","tab_qall","tab_qabl"]:
    print(f"{name}: {len(globals()[name])} chars")

# ---------- no-op columns (values copied from tab:stationary_external / tab:stationary_ablation) ----------
NOOP_EXT = {"Default":"0","minWM":"3","Matrix-Game 3.0$^\\dagger$":"0","Yume-1.5":"44","WorldCam$^\\dagger$":"22",
            "LingBot v2":"3","Astra$^\\dagger$":"75","ABot-World-0":"0","Matrix-Game 2.0":"0"}
NOOP_ABL = {"Default":"0","pca4":"0","pca2":"0","Batch64":"0","Batch16":"0","No Act Tok":"0","No AdaLN":"78","No Critic":"3"}
stat_ext = block("No-op fail (\\%) & 0 & 3 & 0 & 44 & 22 & 3 & 75 & 0 & 0 & 6", "\\\\")
stat_abl = block("No-op fail (\\%) & 0 & 0 & 0 & 0 & 0 & 0 & 78 & 3", "\\\\")
assert [x.strip() for x in stat_ext.split("&")[1:10]] == ["0","3","0","44","22","3","75","0","0"]
def add_noop(tab, m):
    out=[]
    for ln in tab.split("\n"):
        key = ln.split(" & ")[0].strip()
        if ln.startswith("Model & Style"): ln = ln.replace("Legit. \\\\", "Legit. & No-op \\\\")
        elif key in m and ln.rstrip().endswith("\\\\"): ln = ln.rstrip()[:-2].rstrip() + f" & {m.pop(key)} \\\\"
        out.append(ln)
    assert not m, m
    return "\n".join(out).replace("\\begin{tabular}{lrrrrrrr}", "\\begin{tabular}{lrrrrrrr@{\\hspace{6pt}}r}")
new_qall = add_noop(tab_qall, dict(NOOP_EXT))
new_qall = new_qall.replace("""Failure rates (\\%) for the five quality tests and for control, and legitimacy (\\%, passing control and all five tests), over $240$ rollouts per model; lower is better except for legitimacy. Relocation and HF use one reference seat per model family. $^\\dagger$Turning scaled to match ours.""",
"""Failure rates (\\%) for the five quality tests and for control, and legitimacy (\\%, passing control and all five tests), over the $240$ directional rollouts per model; lower is better except for legitimacy. No-op is the stationary-command failure rate (\\%) over $32$ contexts (Section~\\ref{sec:stationarity}), with no-op rollouts at each model's release settings; it is not part of legitimacy. Relocation and HF use one reference seat per model family. $^\\dagger$Turning scaled to match ours.""")
assert "No-op is the stationary" in new_qall
new_qabl = add_noop(tab_qabl, dict(NOOP_ABL)).replace("% Review-only full-width table accommodates retained red values.\n", "")
new_qabl = new_qabl.replace("Each variant replaces Default as the sole family representative when scored.",
  "Each variant replaces Default as the sole family representative when scored. Directional columns cover $240$ rollouts and No-op $32$ contexts.")
assert "No-op $32$" in new_qabl

# ---------- abstract ----------
replace(block("\\begin{abstract}\n", "\\end{abstract}"), r"""\begin{abstract}
Video is abundant, but the synchronised action annotations needed to train
controllable world models (WMs) are scarce. Existing approaches rely on
instrumented platforms, costly manual annotation, or latent-action models
that lack grounding. We instead turn unlabelled video into action-supervised
training data by recovering a data-derived egomotion basis without training:
we track pixel displacements across frames and apply principal components
analysis (PCA), whose leading components provide signed, scalable and
composable throttle--yaw controls, although only motion axes represented in
the data can be recovered. To ground realised motion without backpropagating
through the decoder or tracker, an online latent critic distils a frozen
decoder--tracker--PCA teacher. Despite sustained reverse motion making up
less than $1\%$ of the footage (approximately $6\%$ of optimiser samples
after oversampling), our model learns to reverse, scale its response with
command magnitude, and compose throttle with steering. Because
action-forced rollouts have no paired ground-truth continuation, we also
introduce an evaluation of \textit{controllability}, \textit{plausibility},
\textit{conjuring} (creating objects out of thin air) and
\textit{geometric integrity}. Applied to held-out rover footage through each
baseline's released control interface, it reveals that several systems fail
to realise backward motion or move under no-op commands. Our model reverses
reliably and remains stationary when commanded, and is on par with the best
label-trained baseline when control and quality are assessed jointly.
\end{abstract}""")

# ---------- introduction ----------
replace("synthesised worlds that can only try to mimic the complexity and stochasticity of the real world, but do not quite capture the complexity of the real world.",
        "synthetic environments that do not fully capture the complexity and stochasticity of the real world.")
replace("Tellingly, even high performing systems retreat from messy data when they can: ~\\citet{relic}", "Tellingly, even high-performing systems retreat from messy data when they can: \\citet{relic}")
replace("Recorded commands unreliably lag the observed motion by 0.4--1.0\\,s and\ndrops out", "Recorded commands lag the observed motion by a variable 0.4--1.0\\,s and\ndrop out")
replace("We use the weights of the two highest\nvariance components", "We use the coordinates of the two highest-variance\ncomponents")
replace("""\\item We show that standard video evaluation metrics are inadequate for
world models, where action forced rollouts have no paired reference to judge against. We introduce an example of an action-forcing evaluation without paired ground-truth continuations that measures controllability, geometric integrity, and plausibility.""",
"""\\item We argue that standard reference-based video metrics are ill-suited to
world models, whose action-forced rollouts have no paired reference continuation, and introduce an action-forcing evaluation without paired ground-truth continuations that measures controllability, stationarity, geometric integrity, and plausibility, with each quality instrument validated against human annotations.""")

# ---------- Section 3 ----------
sec31 = r"""\section{Method}
\subsection{Action-Conditioned Flow Matching}
\label{sec:planar}

We use conditional flow matching with the linear path
$x_t=(1-t)x_0+t x_1$ between noise $x_0\sim\mathcal{N}(0,I)$ and a clean latent
video chunk $x_1$. The model regresses the path velocity:
\begin{equation}
\mathcal{L}_{\mathrm{flow}}
=
\mathbb{E}\!\left[
\left\|v_\theta(x_t,t,c)-(x_1-x_0)\right\|_2^2
\right].
\end{equation}
A pretrained video DiT defines this context-conditioned velocity field, whose
integration produces a plausible continuation of the preceding frames $c$.
Writing $z_t=(x_t,t,c)$ for the current latent state, flow time, and context,
we redirect the flow with a low-dimensional egomotion action $a$:
\begin{equation}
d x_t = v_\theta(z_t,a)\,dt.
\label{eq:action_conditioned_ode}
\end{equation}
The context primarily determines the scene contents, while the action directs
scene motion and therefore also what must be generated. We therefore condition
the velocity network itself rather than transforming the completed sample. We
inject the action coordinates through both adaptive layer normalisation
(AdaLN) and action tokens.

The action representation provides an inductive bias for scaling, composition
and reversal. We isolate the action-induced change at a common latent state
relative to the semantic no-op command $\mathbf{0}$ (Section~\ref{sec:pca}):
""" + eq3 + r"""
Although visual responses depend on scene geometry, we hypothesise that the
action-induced change is locally control-affine:
""" + eq4 + r"""
where $G_\theta$ is an implicit state-, time-, and scene-dependent action
operator and $\epsilon_\theta$ captures departures from this approximation.
When $\epsilon_\theta$ is small, command scaling, composition and sign reversal
approximately transfer to the velocity field (Appendix~\ref{app:theory}). This
motivates the signed action coordinates recovered in Section~\ref{sec:pca}. We
test these properties empirically in Section~\ref{sec:controllability}.

"""
replace(block("\\section{Method}\n", "\\subsection{Data Derived Action Space}", incl_b=False), sec31)

sec32 = r"""\subsection{Data-Derived Action Space}
\label{sec:pca}

We recover such coordinates directly from unlabelled video motion, leaving the
scene-dependent visual realisation of each command to the model. We run a
pretrained point tracker~\cite{cotracker} on a fixed $10\times10$ grid of
starting pixels indexed by $j=1,\dots,100$. For every 12-frame chunk (0.6\,s
at 20 FPS), represented by 3 latent frames, the tracker follows each grid
point and returns its mean per-frame displacement $\delta_j=(\Delta x,\Delta y)$
over the 11 frame-to-frame transitions:
""" + eq6.replace("\\delta_1^\\top", "\\delta_1^\\top") + r"""
The chunk is long enough for coherent displacement to exceed tracker noise,
but short enough that one approximately constant egomotion describes it and
successive commands can be composed autoregressively (examples in
Appendix~\ref{app:pca_components}).

Egomotion produces coherent global displacement patterns that recur across
scenes, whereas independent object motion and tracker errors are more
scene-specific. We therefore expect dominant egomotion directions to
concentrate in the leading principal components when camera motion dominates
the tracked-motion variance (Appendix~\ref{app:theory}). Let $\bar m$ denote
the training-set mean of $m$ and $U=[u_1,\ldots,u_d]$ the $d$ leading
principal directions of the centred vectors $m-\bar m$. We project each
tracked-motion vector into this basis:
""" + eq9 + r"""
The resulting scores are scaled and passed through a
$\tanh$ function, $a_k = \tanh(p_k/s_k)$, to obtain
bounded action coordinates. The scaling constants for
the eight retained components are
$s=(93.7,57.7,22.5,21.2,18.1,14.5,12.6,10.8)$, in pixels per frame at
$832\times480$. This preserves the centred, signed ordering of each PCA
direction while reducing the influence of extreme motions: the action space
is locally linear near its centre and smoothly saturates toward its
boundaries.

""" + eq10_on + r"""

On FrodoBots, the first component captures forward--backward motion and
explains 58.2\% of tracked-motion variance, while the second captures yaw and
explains 20.2\% (Figure~\ref{fig:basis}a,b). The components are selected
solely by their explained variance, and we retain the signs returned by the
PCA implementation without adjustment; their interpretation as throttle and
yaw follows from the spatial structure of the recovered displacement fields.
Against rover telemetry across 1,258 rides, median wheel speed and gyro yaw
rate increase monotonically with PCA throttle and yaw, respectively
(Figure~\ref{fig:basis}c,d; Appendix~\ref{app:readout_validation}).

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{Figures/basis_telemetry.png}
\caption{
Recovered action axes. (a,b) Displacement fields of the two leading PCA
components on the $10\times10$ tracking grid, with their explained variance.
(c,d) Median rover wheel speed and gyro yaw rate per PCA action bin across
1,258 rides; shaded bands are interquartile ranges, and the dotted line marks
the uncorrected gyro reading at standstill ($+2.7^\circ$/s). All eight
components are shown in Appendix~\ref{app:pca_components}.
}
\label{fig:basis}
\end{figure}

"""
replace(block("\\subsection{Data Derived Action Space}", "\\subsection{Latent Egomotion Critic without Decoder Gradients}", incl_b=False), sec32)

sec33 = r"""\subsection{Latent Egomotion Critic}
\label{sec:critic}

Flow matching alone does not ensure that generated video realises the
requested motion, so we supervise rendered egomotion with an online critic;
Section~\ref{sec:controllability} shows that removing the critic severely
impairs command following. Let $y\in\mathbb{R}^{8}$ denote the retained PCA
motion code and $a=y_{1:2}\in\mathbb{R}^{2}$ its throttle and yaw components.
Only $a$ is supplied to the DiT; the critic receives $y$ and predicts all
eight components to provide richer training supervision.

To avoid backpropagating through the decoder and tracker, we use them as a
frozen visual teacher. At each training step, the current velocity prediction
yields a one-step clean latent estimate $\hat{x}_{\mathrm{clean}}$, which the
teacher evaluates without completing the generation trajectory. Let
$\mathcal{T}_8$ denote the frozen readout of Section~\ref{sec:pca}: latent
decoding, point tracking, displacement assembly, PCA projection, scaling, and
squashing. The motion rendered by the current sample is
""" + eq11.replace("\\label{eq:teacher_readout}\n\\end{equation}", "\\label{eq:teacher_readout}\n\\end{equation}") + r"""
Here, $\mathrm{sg}(\cdot)$ denotes stop-gradient.

A lightweight critic $D_\phi$ (a 3D CNN with four 512-channel residual blocks
and 59.3M trainable parameters) learns to predict the same motion code
directly from the generated latent. It also receives the sampled flow timestep
$\tau$, because the statistics of $\hat{x}_{\mathrm{clean}}$ vary with
diffusion time:
""" + eq12 + "\nIt is trained online on the current generator's samples with\n" + eq13 + "\n" + wc_sent + r"""
Input-shuffling experiments show that critic predictions depend predominantly
on the generated latent rather than the conditioning motion code
(Appendix~\ref{app:implementation}).

The generator is supervised through the critic:
""" + eq14 + r"""
Here, $D_{\bar\phi}$ denotes the critic with its parameters held fixed during
the generator update, and $y$ is the PCA code of the real training chunk from
which $a=y_{1:2}$ was obtained. The auxiliary component group receives a
relative loss weight of $0.33$: the first two dimensions enforce the requested
throttle and yaw, while the remaining six are lower-weight targets for
secondary camera and scene motion. The complete generator objective is
""" + eq15.replace("\\label{eq:generator_objective}", "\\label{eq:generator_objective}") + r"""
with $\lambda_{\mathrm{act}}=0.3$ for all variants except No Critic, for which
it is zero. Teacher and critic are used only during training and add no
inference-time cost. We train with teacher-forced chunks and generate
autoregressively, allowing actions to change between chunks
(Appendix~\ref{app:implementation}).

"""
replace(block("\\subsection{Latent Egomotion Critic without Decoder Gradients}", "\\section{Evaluation}", incl_b=False), sec33)

# ---------- Section 4 ----------
sec4 = r"""\section{Experiments}
\label{sec:eval}

\paragraph{Setup.}
We train on ${\sim}88$ hours of FrodoBots video comprising $2{,}577$ rides and
${\sim}64$K windows across eleven cities. Genuine reverse motion is
exceptionally rare: the full ${\sim}2{,}000$-hour corpus contains only $632$
sustained reverse windows (${\sim}55$ minutes). We oversample these $6\times$,
so that reverse windows account for approximately $5.9\%$ of optimiser
samples; all variants use the same sampling procedure. We train every variant
for $5{,}000$ optimiser steps. Global batch sizes of $16$, $32$, and $64$
correspond to approximately $1.25$, $2.5$, and $5$ dataset-equivalent epochs.
\texttt{Default} uses a global batch size of $32$ and eight critic-supervised
PCA components; only the leading two are exposed as throttle and yaw controls.

""" + cross_para + r"""

\paragraph{Comparisons.}
We compare against action-conditioned world models with public checkpoints
and control interfaces: minWM~\cite{minwm}, WorldCam~\cite{worldcam},
Astra~\cite{astra}, Matrix-Game 2.0~\cite{matrixgame2}, Matrix-Game
3.0~\cite{matrixgame3}, LingBot v2~\cite{lingbotv2},
ABot-World-0~\cite{abotworld}, and Yume-1.5~\cite{yume}. Five share our 1.3B
Wan2.1 backbone and three use Wan2.2-5B. Their training data and target
domains differ (e.g.\ the public Matrix-Game~3.0 checkpoint targets
first-person Unreal Engine scenes), so the comparison evaluates
controllability and quality under a shared protocol rather than isolating the
effect of action supervision. Each compass command is translated into the
model's released pose, keyboard--mouse, or text interface and held constant.
Where the interface allows it (WorldCam, Astra and Matrix-Game 3.0), we scale
turning to match our model, because larger turns generate more unseen view
and cause most quality failures; the other baselines run at their release
settings. Because command units differ, we compare realised direction,
forward--backward asymmetry, and composition rather than absolute control
gain (Appendix~\ref{app:evaluation_protocol}).

\paragraph{Ablations.}
We ablate the two conditioning pathways (\texttt{No AdaLN},
\texttt{No Act Tok}), critic supervision (\texttt{No Critic}), its
dimensionality (\texttt{pca4}, \texttt{pca2}: four or two critic-supervised
components instead of eight), and global batch size (\texttt{Batch16},
\texttt{Batch64}). All other training settings follow \texttt{Default} unless
specified in Appendix~\ref{app:implementation}.

\subsection{Controllability}
\label{sec:controllability}

""" + ctrl_first.replace(
"""We additionally rescore all models
using Farneback optical flow and Pi3X camera pose.""",
"""We additionally rescore all models
using Farneback optical flow and Pi3X camera pose. For Default, CoTracker--PCA,
Farneback flow and Pi3X pose yield directional pass rates of 98.8\\%, 98.3\\%
and 97.9\\%, respectively.""") + r"""

\paragraph{Observed versus counterfactual commands.}
On four fixed training rides, we compare observed-motion commands (GT; the PCA
actions recovered from the ride itself) with counterfactual commands that
reverse both action axes (FLIP). Agreement with GT can result from
continuation of context motion rather than genuine control. FLIP distinguishes
these behaviours, showing that steering emerges earlier than longitudinal
control. Full training dynamics are reported in
Appendix~\ref{app:extended_control_following}.

""" + resp_para.replace("Figure~\\ref{fig:response} shows", "Figure~\\ref{fig:response_flip} shows") + "\n\n" + fig_resp + "\n\n" + bwd_para + "\n\n" + fig_wedge + "\n\n" + fail_para.replace(
"Table~\\ref{tab:control_ablation} meanwhile shows that removing AdaLN or",
"Among the ablations (Appendix Table~\\ref{tab:control_ablation}), removing AdaLN or").replace(
"for \\texttt{Default} and \\texttt{Batch64}.",
"for \\texttt{Default} and \\texttt{Batch64}. Ablation wedges appear in\nAppendix~\\ref{app:settled_ablation_responses}.") + "\n\n" + tab_ctrl_ext + r"""

\subsection{Generation Quality}
\label{sec:quality}

Action-forced rollouts lack paired ground-truth continuations. We therefore
evaluate five complementary quality instruments, selected for their agreement
with human judgement (Table~\ref{tab:quality_instruments}): style shift,
geometric corruption, scene relocation, conjuration, and progressive
high-frequency (HF) degradation. Style and geometry are assessed against real
context frames, and conjuration from within-rollout object histories. HF and
relocation also use a frozen reference of rollouts from the same inputs: HF
normalises sharpness loss by the reference median to account for scene
difficulty, and relocation uses reference endpoints alongside real context
frames as alternative views of the place. The reference contains one
representative per model family, with each ablation replacing Default when
scored. Definitions and validation are given in
Appendices~\ref{app:quality_metrics} and~\ref{app:quality_validation}.

""" + tab_instr + "\n\n" + comb_agree + "\n\n" + prof_para + "\n\n" + new_qall + "\n\n" + new_qabl + r"""

Full degradation analyses are reported in Appendix~\ref{app:quality_results}.

\subsection{Stationarity}
\label{sec:stationarity}

A correct no-op should hold the viewpoint without freezing independent scene
dynamics. We continue the same $32$ contexts under each model's no-op command
and flag rollouts whose CoTracker--PCA action magnitude reaches $0.1$ in
squashed units. We use the motion readout rather than frame matching because
geometric corruption can break correspondences without moving the viewpoint.
On real no-op continuations, the same flag fires in $6\%$ of cases; this
reflects readout noise on real footage rather than a lower bound on model
failure.

Directional control does not automatically extend to stationarity (No-op
columns of Tables~\ref{tab:quality_all} and~\ref{tab:quality_ablation_main}).
Despite receiving stationary commands, Astra, Yume and WorldCam move in
$75\%$, $44\%$ and $22\%$ of rollouts, respectively. Default and all
functional ablations have no flagged no-op rollouts, whereas removing AdaLN
raises failure to $78\%$. Together with minWM's near-static failures under
motion commands, these results are consistent with the value of a grounded,
centred action space that represents both a calibrated no-op and composable
directional control within the training support. Stationary quality and
residual animation are evaluated in Appendix~\ref{app:stationary_results}.

\subsection{Combined Evaluation}
\label{sec:combined}

We call a rollout \emph{legitimate} when it passes the control criterion and
all five quality tests. """ + legit_para + r""" Per-rollout failure profiles
are shown in Appendix~\ref{app:failure_profiles}.

""" + thresh_para + "\n\n"
replace(block("\\section{Evaluation}\n", "\\section{Conclusion \\& Limitations}", incl_b=False), sec4)

# ---------- Conclusion ----------
concl = block("\\section{Conclusion \\& Limitations}", "\\section*{Acknowledgements}", incl_b=False)
new_concl = concl
new_concl = new_concl.replace("results in recovering a reversible, composable, and linear action space",
                              "recovers a reversible, composable, and locally linear action space")
new_concl = new_concl.replace("""or videos collected within games.
""", """or videos collected within games. Because action-forced rollouts have no
paired reference continuation, conventional reference-based quality metrics
are insufficient for evaluating world models; our controllability tests and
human-validated quality instruments offer one way to evaluate them.
""")
new_concl = re.sub(r"\nAction forcing evaluation also shows that.*?evaluation can be done\.\n", "\n", new_concl, flags=re.S)
new_concl = re.sub(r"\nAs a final takeaway, we wish to highlight.*?action labels\.\n", "\n", new_concl, flags=re.S)
assert limits_para in new_concl and "final takeaway" not in new_concl and "Action forcing evaluation also" not in new_concl
new_concl = re.sub(r"\n{3,}", "\n\n", new_concl)
replace(concl, new_concl)

# ---------- appendix: theory (first appendix section) ----------
theory = r"""\section{Theoretical Motivation for the Action Representation}
\label{app:theory}

\paragraph{Centred affine action coordinates.}
""" + theory_affine.replace("We use this structure as an inductive bias. A generic", "We use this structure as an inductive bias (Section~\\ref{sec:planar}). A generic") + r"""

\paragraph{Scene-dependent realisation.}
""" + theory_scene.replace(
"""Instead, we hypothesize that, at a fixed $z_t$, the
action-induced change in the velocity field is locally control-affine:""",
"""Instead, Eq.~\\ref{eq:implicit_control_affine} hypothesises that, at a fixed
$z_t$, the action-induced change in the velocity field is locally
control-affine,""") + "\n\n" + theory_eq5.replace("constructs the centred action coordinates, while our response,", "constructs the centred action coordinates, while the response,") + r"""

\paragraph{Tracked motion and principal components.}
""" + theory_eq7 + "\n\n" + theory_recur + "\n\n" + theory_eq8 + "\n\n"
replace("\\appendix\n\n\\newpage\n\n\\section{Validation of the Motion Readout}", "\\appendix\n\n\\newpage\n\n" + theory + "\\section{Validation of the Motion Readout}")

# ---------- appendix: tracked-motion examples ----------
fig_tracked2 = fig_tracked.replace("successive $0.5$\\,s chunks", "successive $0.6$\\,s chunks")
assert "$0.6$" in fig_tracked2
replace("""    camera and scene dynamics and are used only for critic supervision.
}
\\label{fig:pca_act}
\\end{figure*}
""", """    camera and scene dynamics and are used only for critic supervision.
}
\\label{fig:pca_act}
\\end{figure*}

Figure~\\ref{fig:tracked_motion_examples} shows tracked displacement fields on
two real sequences: coherent egomotion patterns persist despite independent
motion and occlusion, which is the structure the basis captures.

""" + fig_tracked2 + "\n")

# ---------- appendix: GT/FLIP figure + paragraph ----------
gt2 = gt_para.replace("\\paragraph{GT continuation can masquerade as control.}", "\\paragraph{GT continuation can masquerade as control.}").replace(
" Extended training curves, conditioning ablations, settled responses, and\nadditional cross-model analyses appear in\nAppendix~\\ref{app:extended_control}.", "")
assert "app:extended_control}" not in gt2
replace("\\subsection{Training-Time Command Following}\n\\label{app:extended_control_following}\n",
        "\\subsection{Training-Time Command Following}\n\\label{app:extended_control_following}\n\n" + gt2 + "\n\n" + fig_following + "\n")

# ---------- appendix: ablation control table + wedges ----------
replace("\\subsection{Settled Ablation Responses}\n\\label{app:settled_ablation_responses}\n",
        "\\subsection{Settled Ablation Responses}\n\\label{app:settled_ablation_responses}\n\n"
        "Table~\\ref{tab:control_ablation} gives control failure by command for the ablations, and\n"
        "Figure~\\ref{fig:no_critic_wedges} their realised-throttle wedges, in the format of\n"
        "Table~\\ref{tab:control_external} and Figure~\\ref{fig:wedge_all_g0}.\n\n"
        + tab_ctrl_abl + "\n\n" + fig_nocritic + "\n")

# ---------- appendix: failure profiles ----------
grid2 = fig_grid.replace("\\end{figure}", "\\label{fig:failure_grids}\n\\end{figure}")
replace("\\section{Full Stationary Evaluation}\n\\label{app:stationary_results}",
        "\\section{Per-Rollout Failure Profiles}\n\\label{app:failure_profiles}\n\n" + grid_desc + "\n\n"
        "\\paragraph{A hypothesis on training data.}\n" + hyp_para + "\n\n" + grid2 + "\n\n"
        "\\section{Full Stationary Evaluation}\n\\label{app:stationary_results}")

# ---------- delete originals of moved blocks from the main text (they were not carried into sec4/sec3) ----------
for b in [fig_tracked, fig_following, gt_para, fig_nocritic, tab_ctrl_abl, fig_grid, grid_desc, hyp_para]:
    pass  # these lived inside replaced spans; check they now occur only once (the appendix copy)
assert T.count("Figures/taipei_17683_2p5s.png") == 1 and T.count("following_8node8pca_by_REALdir_select.png") == 1
assert T.count("wedge_throttle_ablation.png") == 1 and T.count("failure_grid_external.png") == 1
assert T.count("label{tab:control_ablation}") == 1 and "tab:stationary_external" not in T and "tab:stationary_ablation" not in T
assert T.count("label{eq:motion_pca}") == 1 and T.count("label{eq:tracked_motion_model}") == 1 and T.count("label{eq:control_affine_predictions}") == 1
open(P, "w").write(T)
print("ok", len(T))
