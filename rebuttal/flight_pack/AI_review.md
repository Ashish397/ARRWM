# AI review (as pasted in the drafting session)

Great, can you give me a response for the ai reviewer please: 

<pasted_content id="2cd8">
Review:
Title: Action Forcing: Training World Models on Unsupervised Video by Recovering Underlying Egomotion Bases

Synopsis of the paper
The paper derives action supervision from unlabeled egocentric video by applying principal component analysis to tracked pixel displacements. The leading components condition a pretrained video diffusion transformer through signed throttle and yaw controls, while an online critic transfers pixel-space motion measurements into latent supervision. Counterfactual action forcing and reference-free probes evaluate control, stationarity, and visual failures on real rover footage.

Summary of Review
The distinctive contribution is the combination of a fixed track–PCA control space with latent critic supervision, addressing the scarcity of synchronized action labels. Counterfactual evaluation provides evidence that the model redirects inherited motion and supports reversal in the demonstrated rover setting. However, evaluation with the same motion instrument used for supervision does not establish scene-invariant physical egomotion, and the critic equations leave an unresolved action-label shortcut. The permissive control criterion, missing matched ablations, and lack of uncertainty estimates further limit attribution and interpretation of the reported gains.

Strengths

The signed continuous interface makes reversal and interpolation explicitly testable. Equations 9–10 define centered PCA coordinates, while Figure 3 measures responses across positive and negative command values; this provides more interpretable control geometry than an unconstrained discrete latent code.

Counterfactual commands distinguish active control from passive continuation. Figure 2 shows that recorded-command agreement can become high while sign-reversed agreement remains negative, demonstrating why ordinary continuation accuracy is insufficient evidence of controllability.

The evaluation separates control from qualitatively different generation failures. Tables 1–3 distinguish freezing, geometric corruption, relocation, conjuration, and high-frequency degradation, which matters because a model can follow a motion direction while producing an invalid rollout.

The deployment setting exercises the approach under substantial real-video nuisance variation. Section 4 uses held-out urban rover rides containing dynamic objects, occlusion, weather, and uneven motion, directly testing the premise that coherent egomotion can be recovered amid localized distractions.

Weaknesses

The evaluation does not independently establish scene-invariant, grounded egomotion. Equations 7–9 imply that a PCA score contains 
, but no result shows that this mapping is stable across depth and scene geometry; Section 4.1 then evaluates with the same CoTracker–PCA readout that supplies training labels. Thus, the results demonstrate compliance with a FrodoBots-derived image-motion instrument more directly than consistent physical throttle or yaw, requiring independent pose, odometry, or human validation.

The central latent-critic objective is internally ambiguous and may permit a label shortcut. Equation 12 trains 
 with action 
 as an input, whereas Equation 14 applies it without 
; if Equation 14 should include 
, the critic can directly recover its two principal targets because Section 3.4 defines 
, while omitting 
 queries a different signature from training. This ambiguity directly affects whether the critic supplies rendered-motion gradients.

The headline legitimacy metric cannot validate the claimed compositional control. Table 3 accepts any non-static response within 90 degrees of the command, so pure forward motion passes a forward-right request; accordingly, Matrix-Game records 0% control failure even though Section 4.1 and Figure 4 state that it loses or flips backward motion when steering is added. Diagonal success should require correct signs for both commanded components.

The novelty positioning omits a close published approach. LAOF also uses action-free visual motion as pseudo-supervision to learn action representations robust to distractors, but neither “LAOF” nor Bu appears in the target paper’s references, Related Work, or comparison tables (Bu et al., 2026). The paper’s specific distinction—global PCA coordinates as an explicit world-model control interface rather than optical-flow-constrained latent-action learning—therefore needs to be articulated.

The stated ablation set does not isolate the two central mechanisms. Section 4 lists batch size, critic dimensionality, and conditioning-pathway ablations, but not a same-backbone model trained with logged commands or without the critic, despite the Introduction claiming that logged labels destabilize training and Section 3.4 presenting the critic as necessary for action realization. The current comparisons therefore cannot attribute performance specifically to the recovered basis and critic.

The headline performance lacks uncertainty characterization and remains materially below perfect reliability. Table 3 reports 73% legitimacy, meaning 27% of six-second rollouts fail at least one criterion; its rounded margin over minWM is 14 points, but the 240 rollouts arise from only 30 retained contexts with eight correlated commands each. Without context-level intervals, repeated generations, or training-seed variation, the effective precision of this margin is unclear.

Suggestions for Improvement

Reorganize Section 3 around an end-to-end computation graph before introducing the control-affine hypothesis. The current order requires reconstructing how tracking, PCA encoding, action conditioning, teacher measurement, critic training, and generator gradients connect; a schematic would also distinguish latent quantities from decoded pixel-space quantities.

Analyze unsuccessful rollouts by command, context, and rollout time. Table 3 leaves 27% of the proposed model’s rollouts illegitimate, but the aggregate union does not reveal whether failures concentrate in reverse diagonals, particular scene geometries, or later autoregressive chunks.

Treat the support boundaries in Figure 3 as an actionable calibration signal. Relating command magnitude to training-density estimates could define a supported operating range or uncertainty indicator for anticipated saturation and reverse-response contraction.

Additional Details and Minor Issues

Table 3’s rounded values imply a 14-point gap between 73% and 59%, whereas Section 4.4 states 13 points.
Table 2 reports visual failures rather than camera drift or residual animation; Section 4.3 defers those measurements to Appendix I, so one headline value would make the stationarity claim self-contained.
Equation 5 uses 
 without defining whether this denotes the pretrained, unconditioned, or action-marginal field.
Section 3.3 does not formalize the scaling applied before tanh, making Equation 10 difficult to reconstruct.
Equations 13–15 define 
, 
, and 
 only qualitatively in the main text.
“GT” in Section 4 is ambiguous given the Introduction’s statement that recorded commands are unreliable.
References

Bu, X., Lyu, J., Sun, F., Yang, R., Ma, Z., & Li, W. (2026). LAOF: Robust latent action learning with optical flow constraints. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 27334–27344). (openaccess.thecvf.com)
</pasted_content id="2cd8">

