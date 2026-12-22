#!/usr/bin/env python3
"""Round-2b: edits from the fresh round-2 ICML reviewer."""
P = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.tex"
B = "/home/ashish/ARRWM/paper1_revision/ActionForcing/ActionForcing.bib"
T = open(P).read(); n = 0
def R(old, new, count=1):
    global T, n
    c = T.count(old); assert c == count, (c, old[:90]); T = T.replace(old, new); n += 1

# citations for backbone and tools (existing bib keys)
R("We use conditional flow matching with the linear path", "We use conditional flow matching~\\cite{flowmatching2023} with the linear path")
R("A pretrained video DiT defines this context-conditioned velocity field,", "A pretrained video DiT~\\cite{dit2023} defines this context-conditioned velocity field,")
R("We instantiate the method by adapting Wan2.1 on", "We instantiate the method by adapting Wan2.1~\\cite{wan21} with LoRA~\\cite{lora2022} on")
# related work positioning
R("""that supports direct commands, reversal, and composition.""", """that supports direct commands, reversal, and composition. VPT~\\cite{vpt}
pseudo-labels unlabelled video with an inverse-dynamics model trained on a
small labelled set; we require no recorded actions at all.""")
R("""point displacements, without explicitly estimating camera pose,
depth, or calibration.""", """point displacements, without explicitly estimating camera pose,
depth, or calibration. Low-dimensional optical-flow subspaces have long been
used to estimate egomotion~\\cite{roberts2009flow}; we use such a subspace as
the action space of a generator.""")
R("""through our critic.""", """through our critic. ControlNet++~\\cite{controlnetpp} similarly enforces
conditioning consistency by applying a frozen perception model to a one-step
clean estimate; our critic distils the perception pipeline into latent space,
so no decoder gradients are needed.""")
# critic naming
R("""Section~\\ref{sec:controllability} shows that removing the critic severely
impairs command following.""", """Section~\\ref{sec:controllability} shows that removing the critic-based action
loss severely impairs command following.""")
# setup: backward commands beyond support; LR scaling
R("""(six copies of each), so that they make up $3{,}792$ of the $63{,}792$
training windows ($5.9\\%$); all variants use the same sampling procedure.""",
"""(six copies of each), so that they make up $3{,}792$ of the $63{,}792$
training windows ($5.9\\%$); all variants use the same sampling procedure.
Generation uses LoRA adapters over the frozen Wan2.1-T2V-1.3B backbone.""")
R("""giving
$32\\times8=256$ directional rollouts per model.""", """giving
$32\\times8=256$ directional rollouts per model. Every command has norm
$0.5$, so the backward components ($-0.5$, or $-0.354$ on diagonals) lie
beyond the approximate reverse training support of $-0.3$.""")
R("the learning rate is scaled with batch size,", "the learning rate is square-root scaled with batch size,")
# 4.2 instrument selection wording
R("""We therefore
evaluate five complementary quality instruments, selected for their agreement
with human judgement (Table~\\ref{tab:quality_instruments}):""", """We therefore
evaluate five complementary quality instruments, each checked against human
judgement (Table~\\ref{tab:quality_instruments}):""")
R("""reported on, so these agreements are in-sample; HF is the weakest
(AUC $0.68$).""", """reported on, so these agreements are in-sample. HF is the weakest
(AUC $0.68$): we deploy its family-balanced form even though variants scored
against sibling models agree better with the labels
(Appendix~\\ref{app:val_hf}), so that no model is scored relative to its own
siblings.""")
R("""six baselines from our original benchmark (the five original baselines
evaluated here and one earlier baseline that is no longer evaluated)""", """six baselines from our original benchmark (the five original baselines
evaluated here and HY-World~1.5 WorldPlay, which is no longer evaluated)""")
R("""& DINOv2 cosine distance between the mean embedding of the first 16 context""",
  """& DINOv2 cosine distance between the mean embedding of the first (up to) 16 context""")
# 4.3
R("On real no-op continuations, the same flag fires", "On the real continuations of these $32$ contexts, the same flag fires")
R("""composable
directional control within the training support.""", """composable
directional control.""")
# 4.4 framing caveat
R("""Default is significantly ahead of the
other six baselines, by $24.6$--$55.0$ points.""", """Default is significantly ahead of the
other six baselines, by $24.6$--$55.0$ points. Because training data and
domains differ across models, these comparisons do not isolate the effect of
action supervision.""")
R("""30 contexts, 3{,}000 resamples per setting)""", """30 contexts, 3{,}000 resamples per setting to bound computation)""")
# appendix
R("tokens-only model renders every command as forward motion.", "tokens-only model renders almost every command as forward motion.")
R("""Each translucent wedge represents one of $240$ rollouts;""", """Each command's wedge overlays its $30$ rollouts as translucent wedges;""")
R("""Each wedge pools the $30$ rollouts of one command; opacity shows density,""",
  """Each command's wedge overlays its $30$ rollouts as translucent wedges, so opacity shows density;""")
R("""Only $13/3328$ fleet rollouts""", """On an earlier $13$-model fleet of $3{,}328$ rollouts, only $13$""")
R("""whereas minWM is trained with action labels.""", """whereas minWM is trained with action labels; because training data and domains also differ, this does not isolate the effect of action supervision.""")
R("""Still is the percentage of rollouts whose first generated frame and""", """Rates are over all $32$ no-op contexts, including the two wet-lens contexts
excluded from directional quality.
Still is the percentage of rollouts whose first generated frame and""")
open(P, "w").write(T)

bib = open(B).read()
old = """@article{goyal2018focal,
  title={Focal loss for dense object detection},
  author={Goyal, Priya},"""
assert bib.count(old) == 1
bib = bib.replace(old, """@article{goyal2018focal,
  title={Focal loss for dense object detection},
  author={Lin, Tsung-Yi and Goyal, Priya and Girshick, Ross and He, Kaiming and Doll{\\'a}r, Piotr},""")
bib += """
@inproceedings{vpt,
  title={Video PreTraining ({VPT}): Learning to Act by Watching Unlabeled Online Videos},
  author={Baker, Bowen and Akkaya, Ilge and Zhokhov, Peter and Huizinga, Joost and Tang, Jie and Ecoffet, Adrien and Houghton, Brandon and Sampedro, Raul and Clune, Jeff},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2022}
}

@inproceedings{controlnetpp,
  title={{ControlNet++}: Improving Conditional Controls with Efficient Consistency Feedback},
  author={Li, Ming and Yang, Taojiannan and Kuang, Huafeng and Wu, Jie and Wang, Zhaoning and Xiao, Xuefeng and Chen, Chen},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2024}
}

@inproceedings{roberts2009flow,
  title={Learning General Optical Flow Subspaces for Egomotion Estimation and Detection of Motion Anomalies},
  author={Roberts, Richard and Potthast, Christian and Dellaert, Frank},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2009}
}
"""
open(B, "w").write(bib)
print("applied", n)
