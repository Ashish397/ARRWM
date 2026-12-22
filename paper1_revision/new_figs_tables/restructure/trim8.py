#!/usr/bin/env python3
"""Trim main text to 8 ICML pages without dropping results."""
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
T = open(P).read(); n = 0
def cut(a, b, new):
    global T, n
    i = T.index(a); assert T.count(a) == 1, a[:60]; j = T.index(b, i) + len(b); T = T[:i] + new + T[j:]; n += 1

cut("We evaluate all models using the same frozen CoTracker--PCA\nreadout", "of this limitation.", r"""We score all models with the same frozen CoTracker--PCA readout
(Section~\ref{sec:pca}), which measures the signed throttle and yaw of the
realised motion, and detect near-stasis with ORB feature matching and RANSAC
homography verification ($3000$ keypoints at $640\times352$, $5$-pixel
tolerance): a rollout is near-static when more than $600$ verified
correspondences link its first generated frame and its six-second frame. A
rollout passes control when every commanded axis moves with the commanded
sign (throttle, yaw, or both for a diagonal) and it is not near-static. The
test checks only signs: it imposes no minimum magnitude beyond the
near-stasis check and does not constrain uncommanded axes. We report all
directional results over $240$ rollouts per model, excluding two wet-lens
contexts on which the quality tests cannot run
(Appendix~\ref{app:quality_population}).

Because the training labels come from the same readout and the critic
distils it, the generator is optimised towards the control measurement
itself, so we validate it independently. On 56 one-minute rover clips, it
separates forward from backward motion (AUC $0.996$) and left from right
turns (AUC $0.980$) against blinded human annotations. Rescoring all models
with Farneback optical flow and Pi3X camera pose gives Default directional
pass rates of 98.8\%, 98.3\% and 97.9\% for CoTracker--PCA, Farneback and
Pi3X; differences between readouts favour different baselines, and pose
estimation fails on some generated rollouts. We interpret response
magnitudes as relative image-space motion. During sharp turns
($|\mathrm{yaw}|>0.7$, about 5\% of real turns) the readout can partly
confound rotation with forward translation
(Appendix~\ref{app:readout_validation}).""")

cut("Action-forced rollouts lack paired ground-truth continuations. We therefore\nevaluate five", "Appendices~\\ref{app:quality_metrics} and~\\ref{app:quality_validation}.", r"""Action-forced rollouts lack paired ground-truth continuations. We therefore
evaluate five complementary quality instruments, each checked against human
judgement (Table~\ref{tab:quality_instruments}): style shift, geometric
corruption, scene relocation, conjuration, and progressive high-frequency
(HF) degradation. Style and geometry are assessed against real context
frames and conjuration from within-rollout object histories. HF and
relocation also use a frozen reference of six external models' rollouts from
the same inputs plus one representative of our family (Default, or the
ablation being scored), so that no model is scored relative to its own
variants (Appendix~\ref{app:scene_relocation}). We call a rollout
\emph{legitimate} when it passes the control criterion and all five quality
tests. Each instrument was chosen among candidates on the same annotations
it is reported on, so these agreements are in-sample; HF is the weakest (AUC
$0.68$, Appendix~\ref{app:val_hf}).""")

cut("Our approach rests on one primary idea: pixel movements within", "inference time.", r"""Our approach rests on one idea: the same egomotion produces the same broad
pattern of pixel movement. Principal components of tracked pixel
displacements over a large corpus therefore expose the dominant egomotion
directions, which we use as a scalable, sign-reversible and composable
action space. Conditioning on two coordinates rather than on dense flow or
raw tracks~\citep{flovd,motionprompting,onlyflow} means no full target
motion field is needed at inference time.""")

cut("A further advantage of recovering actions directly from video", "action space in which it is conditioned.", r"""Recovering actions from video also lets us measure the actions the world
model itself realises, which recorded commands cannot. We train an online
critic to estimate realised motion and supervise the generator in the same
action space in which it is conditioned.""")

cut("This highlights a limitation of our data-derived", "despite its extreme scarcity.", r"""Response strength thus depends on the coverage of
the observed motion distribution, whereas the densely represented forward
branch shows no such contraction. Every variant except No AdaLN nevertheless
recovers the sign of backward motion.""")
open(P, "w").write(T); print("applied", n)
