# Discriminator conditioning in adversarial distillation / post-training of video (and image) diffusion models, with a focus on causal AR video and I2V

Conventions. **VERIFIED** = I read it in the primary paper text (arXiv HTML/PDF) or official code during this session, and the location is given. **VERIFIED (prior notes)** = taken from the earlier notes in `~/ARRWM/research_notes/` ("GAN settings in diffusion distillation", "DINO discriminator training practice"). Those notes quote the primary source with its location; I did not re-read it this session. **UNVERIFIED** = from memory, a search snippet, or not found in the text. **[inference]** = my reading, not an author claim. D = discriminator, G = generator/student. "Real" = the positive class of D.

Venue status: DMD2 (NeurIPS 2024), ADD (ECCV 2024), LADD (SIGGRAPH Asia 2024), SF-V (NeurIPS 2024), MCM (NeurIPS 2024), GigaGAN (CVPR 2023), APT (ICML 2025), AAPT (NeurIPS 2025), Self Forcing (NeurIPS 2025) and POSE/V-PAE (AAAI 2026) are peer-reviewed, but these venues are UNVERIFIED (from memory, not checked this session). The search results did show an AAAI proceedings link for POSE/V-PAE ([ojs.aaai.org](https://ojs.aaai.org/index.php/AAAI/article/download/37318/41280)). The following are arXiv preprints to my knowledge: AAD-1 (2606.03972), One-Forcing (2605.23458), Radian (2609.40037), MagicDistillation (2503.13319), MobileI2V (2511.21475), Say-Dream-Act (2602.10717) and OSV (2409.11367; venue UNVERIFIED). DVD-GAN (1907.06571) is a 2019 arXiv paper; I include it as the clearest older precedent for a context-frame-conditioned video D.

---

## Q1. What is the D conditioned on in each work, and how does the condition enter?

### Takeaway
Most video distillation Ds see **text only**, entering through the diffusion backbone's own cross-attention, or **nothing at all**. Radian, OSV, MagicDistillation (as described), Say-Dream-Act and MobileI2V (as described) are unconditional. Explicit **conditioning-image** inputs to the D are rare:
- SF-V projects the first-frame condition, the noise level and the frame index into its heads.
- POSE/V-PAE concatenates image and text embeddings into its head's query.
- ADD (image domain) projects a DINOv2-L CLS embedding of the source image.

The closest analogue to our setup, AAPT, conditions D **implicitly**. D is a block-causal copy of the generator, so every per-frame logit attends to the real first frame and all earlier frames in the same sequence, plus the text and the per-frame interactive controls (pose / camera), which are "shifted to align with the frame inputs". DVD-GAN-FP (2019) is the clean precedent for context-frame conditioning: its temporal D sees [real conditioning frames ‖ generated or real continuation].

### Cited Findings

**AAPT / "Autoregressive Adversarial Post-Training for Real-Time Interactive Video Generation" (Lin et al. 2025; Seaweed-APT2). This is the closest analogue: causal AR, I2V, action/pose/camera-conditioned, GAN-only final stage.**
- VERIFIED, D = the generator architecture. Fig. 1 caption: "Discriminator (right) uses the same block causal architecture. Condition inputs are shifted to align with the frame inputs. Since it is initialized from the diffusion weights, we replace the noise channels with frame inputs following APT." Sec. 2.2: "we use the same causal generator architecture as our discriminator backbone, initialize it from the diffusion weights post-adaptation, and insert logit output projection layers." — [AAPT arXiv 2506.09350](https://arxiv.org/html/2506.09350)
- VERIFIED, conditions. App. B, Eq. 1: L_RpGAN(x0, ε) = f(D(G(ε, c), c) − D(x0, c)), where "c denotes the text condition and other interactive conditions." — [AAPT App. B](https://arxiv.org/html/2506.09350)
- VERIFIED, per-frame logits on a causal D. Sec. 2.2: "ours computes output logit for every frame instead of for the whole clip"; D "evaluates all the generated frames in a single forward pass in parallel." — [AAPT Sec. 2.2](https://arxiv.org/html/2506.09350)
- VERIFIED, first frame. Intro: "Our experiments focus on the image-to-video (I2V) generation scenario, where the first frame is provided by the user". Sec. 2.2: in adversarial training "the generator only uses the ground-truth first frame" and "recycles the actual generated results as input for the next autoregressive step." — [AAPT](https://arxiv.org/html/2506.09350)
- VERIFIED, noise level. "We replace the noise input to frames and randomly sample timestep" (Sec. 2.2). Timesteps are uniform on (0,1), and "We do not shift the timestep for the discriminator" (App. B). — [AAPT](https://arxiv.org/html/2506.09350)
- VERIFIED, interactive controls. Pose is given "as a per-frame condition to the model" (Sec. 2.3). Camera is given as Plücker embeddings, changed "so that each frame is only relative to the previous frame". The authors "drop samples whose camera embeddings have very large values", which were "detrimental to the stability of adversarial training" (App. G). — [AAPT](https://arxiv.org/html/2506.09350)
- UNVERIFIED / not stated: how the first frame enters D. [inference] It is frame 0 of D's input sequence, because D is the same block-causal net with frames replacing noise channels. Per-frame logit k therefore attends causally to frame 0…k, so D is conditioned on the context **implicitly through attention**, not by an explicit embedding.

**APT / "Diffusion Adversarial Post-Training for One-Step Video Generation" (Lin et al. 2025; Seaweed-APT). T2I/T2V only.**
- VERIFIED: the D backbone is initialised from the pre-trained diffusion DiT and all parameters are trained. Cross-attention-only blocks at layers 16, 26 and 36 each use "a single learnable token as the query". D gets the raw (un-noised) sample plus a timestep ensemble, D(x,c) = E_t D̂(x,t,c) (Sec. 3.3, Eq. 6). The text condition c enters through the backbone (Sec. 3.1, 3.3). — [APT arXiv 2501.08316](https://arxiv.org/html/2501.08316)
- VERIFIED: there is no image or first-frame conditioning, because APT does not do I2V; I2V appears only in related work (SF-V, OSV). — [APT](https://arxiv.org/html/2501.08316)

**Self Forcing GAN variant (Huang et al. 2025; official code guandeh17/Self-Forcing). A pure GAN that replaces DMD.**
- VERIFIED (code): D is the fake-score Wan2.1-T2V-1.3B with a classification branch. `adding_cls_branch` builds 3 register tokens and 3 `GanAttentionBlock`s (`utils/wan_wrapper.py` l.147-165). Registers cross-attend backbone tokens at blocks 13, 21 and 29 (`wan/modules/model.py` l.750). Text enters through the normal Wan cross-attention: `context = self.text_embedding(...)` and an optional CLIP image context `context_clip = self.img_emb(clip_fea)` concatenated (`model.py` ~l.700-708). The timestep enters through `e`, and optionally `concat_time_embeddings` feeds `10 * e` to the head (l.755-760). — [Self-Forcing wan_wrapper.py](https://github.com/guandeh17/Self-Forcing/blob/main/utils/wan_wrapper.py); [model.py](https://github.com/guandeh17/Self-Forcing/blob/main/wan/modules/model.py)
- VERIFIED (code): real and fake share the same prompt embeddings. `conditional_dict["prompt_embeds"] = torch.concatenate((prompt_embeds, prompt_embeds), dim=0)`, then one forward on `[noisy_fake; noisy_real]` at the same `critic_timestep` (`model/gan.py` l.144-165). — [Self-Forcing model/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/gan.py)
- VERIFIED (code), I2V path: `image_latent = clean_latent[:, 0:1, ]` is passed to the generator as `initial_latent=image_latent if self.config.i2v else None` (`trainer/gan.py` l.241-283). D gets no separate image input. [inference] It sees the first frame only as part of the clip it scores. — [Self-Forcing trainer/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/trainer/gan.py)

**DMD2 (Yin et al. 2024; tianweiy/DMD2). GAN head on the fake-score UNet.**
- VERIFIED (code): `compute_cls_logits(image, text_embedding, unet_added_conditions)` runs `self.fake_unet.forward(image, timesteps, text_embedding, added_cond_kwargs=..., classify_mode=True)`, keeps only the bottleneck (`rep = rep[-1]`), and applies a conv `cls_pred_branch` to one logit (`main/sd_guidance.py` l.145-164; head l.108-133). Text enters through the UNet's cross-attention, and SDXL micro-conditions through `added_cond_kwargs`. The input is clean (t = 0) unless `diffusion_gan`, in which case it is noised at a random t < `diffusion_gan_max_timestep` (l.147-153). — [DMD2 sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py)

**ADD (SDXL-Turbo) and LADD (SD3-Turbo), Sauer et al. Image domain.**
- VERIFIED (prior notes): ADD's frozen DINOv2 ViT-S feature network has trainable heads conditioned "via projection" on (a) a CLIP-ViT-g-14 text embedding and (b) "the CLS embedding of a DINOv2 ViT-L encoder" of the **source image x0** that the student was noised from. Quote: "For τ < 1000, the ADD-student receives some signal from the input image x0. Therefore … we can condition the discriminator on information from x0. This encourages the ADD-student to utilize the input effectively." (Sec. 3.2, Sec. 4). The StyleGAN-T projection head is `out = (out * cmap).sum(1) / sqrt(cmap_dim)` with cmap_dim = 64 (`networks/discriminator.py` l.79-102). — [ADD 2311.17042](https://arxiv.org/abs/2311.17042); [stylegan-t discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py)
- VERIFIED: LADD Sec. 3: "each discriminator is conditioned on the noise level and pooled CLIP embeddings". Heads read the frozen teacher's token sequences "after each attention block". The mechanism (projection, concatenation or adaptive norm) is not stated. For editing and inpainting the *generator* gets the input image by channel concatenation (Sec. 5.2). How the D is conditioned for those tasks is not described. — [LADD 2403.12015](https://arxiv.org/html/2403.12015)

**SF-V (Zhang et al. 2024, one-step SVD image-to-video). This is the only video work that explicitly projects the first frame into the D heads.**
- VERIFIED: the backbone is the frozen SVD UNet encoder, with "four spatial discriminator heads and four temporal discriminator heads" (Sec. 3.2). "The discriminator can be conditioned on additional information via projection … In our setting, we use the image condition c and σ′ as the projected condition 𝒞" (Sec. 3.3), where c is "the first frame of the video" (Sec. 3.1). "we embed the frame index as an additional projected condition" (Sec. 4.3). Real and generated samples are both diffused to σ′ before D (Sec. 3.2). — [SF-V 2406.04324](https://arxiv.org/html/2406.04324v2)

**POSE / V-PAE (Wan2.1-I2V-14B, one-step).**
- VERIFIED: a "self discriminator" whose backbone is the generator (EMA weights), with a "semantic discriminator head". "our discriminator heads integrate multi-modal information (e.g., video, image, and text)". The learnable query q "concatenates with the conditional image embeds" and text embeds, with "modality position indices", and "the multi-layer features from the self discriminator backbone … are cross-attended with the q", then an FFN produces a scalar logit (Sec. 3.3). The image encoder is not named. — [POSE 2508.21019v3](https://arxiv.org/html/2508.21019v3)

**AAD-1 (2026 preprint, one-step AR video, includes I2V).**
- VERIFIED: D_ψ(x̂_{1:T,τ}, τ, c) with text c and timestep τ ~ U[0,1000] (Eq. 8, Sec. 4). The D is trained "on full clips" using cross-attention heads at layers 19/29/39 and "a single group of learnable query tokens … to aggregate full video context" (Fig. 3). For I2V, "we encode the conditioning frame into the first KV cache position as a standalone chunk" (generator side). Whether D's clip includes the conditioning frame is not stated. — [AAD-1 2606.03972](https://arxiv.org/html/2606.03972)

**One-Forcing (2026 preprint, causal Wan2.1-1.3B one-step, T2V).**
- VERIFIED: the critic is D_φ(x_t, t, c). It reuses the fake-score transformer as a "noised-latent discriminator", and "Both are noised at critic timestep t" (Sec. 3.3). The mechanism for c is not stated. There is no I2V. Whether cached context frames are included is not stated. — [One-Forcing 2605.23458](https://arxiv.org/html/2605.23458v1)

**Radian (2026 preprint, causal Wan DMD + frozen DINOv2 D). Explicitly unconditional.**
- VERIFIED: "The discriminator is unconditional and must distinguish real and generated samples solely from visual evidence" (Sec. 3.3; repeated in A.6). "text conditioning remains enforced by the conditional generator and DMD objective" (Sec. 3.3). — [Radian 2609.40037v1](https://arxiv.org/html/2609.40037v1)

**OSV (SVD I2V).**
- VERIFIED: "we adopt the same structure as StyleGAN-T, utilizing DINOv2. We freeze the pretrained weight of DINOv2 and add trainable temporal discriminator heads and spatial discriminator heads" (Sec. 4). D is written D_ψ(sample) with no condition argument. The image condition c ("an image embedding") appears only on the teacher/ODE side (Eq. 8). — [OSV 2409.11367](https://arxiv.org/html/2409.11367)

**MCM (Motion Consistency Model, T2V).**
- VERIFIED: D is a frozen DINOv2 with features at layers 2/5/8/11 and lightweight patch-level heads (App. C.1). "we also incorporate CLIP embeddings for additional discriminator conditioning" from a CLIP-ViT-g-14 text encoder (App. C.1). Sec. 3.1 calls it a "pixel-space discriminator", which conflicts with App. C.1, and Eq. 4-5 show no text input. The adversarial loss applies "only to a set of sparsely sampled frames" (Sec. 3.1). — [MCM 2406.06890](https://arxiv.org/html/2406.06890)

**AnimateDiff-Lightning.**
- VERIFIED (prior notes): D is the AnimateDiff UNet encoder + mid-block, conditioned on x_t, t, the caption and a flow index; the whole D is trained (Sec. 3.3). — [ADL 2403.12706](https://arxiv.org/html/2403.12706)

**MagicDistillation (Magic141 portrait I2V on HunyuanVideo).**
- VERIFIED: D takes "the output from the final double block as the input" (Sec. 3.4). Eq. 4 has only G_ϕ(ϵ) and x^gt, with no stated text, reference-image or timestep conditioning. For I2V "we simplify the prompt by setting it to null" (Sec. 4). — [MagicDistillation 2503.13319](https://arxiv.org/html/2503.13319)

**Say, Dream, and Act (2026 preprint, robot-manipulation video world model, Cosmos-Predict2).**
- VERIFIED: D is initialised from the Cosmos-Predict2 DiT with "several lightweight 3D convolutional heads … pixel-wise score map", and the backbone is frozen (Sec. 3.1.2). Its inputs are only the noised latents x′, x̂′. The `cond` in Eq. 1 belongs to the generator. — [Say-Dream-Act 2602.10717](https://arxiv.org/html/2602.10717v1)

**MobileI2V (preprint).**
- VERIFIED: D reads frozen-teacher features of noised samples (Sec. 4.3). Conditioning is not stated. — [MobileI2V 2511.21475](https://arxiv.org/html/2511.21475)

**DVD-GAN-FP (Clark et al. 2019). Precedent for an explicit context-frame-conditioned video D.**
- VERIFIED (App. B.4, PDF text): "D_T operates on the concatenation of the conditioning frames and the output of G, meaning that it does not receive any extra information detailing that the first C frames are special. However to reduce wasted computation we do not sample the first C frames for D_S on real or generated data." G is conditioned by encoding each conditioning frame with a D_S-like ResNet and using the result as the ConvGRU initial state. — [DVD-GAN 1907.06571](https://arxiv.org/pdf/1907.06571)

**GigaGAN (text-to-image GAN, used here as the reference for mismatched negatives; see Q4).**
- VERIFIED: the text descriptor comes from "a pretrained text encoder, such as CLIP, followed by a few learnable attention layers". It modulates D features through a "4-layer 1×1 modulated convolution", with an unconditional 1×1 skip that cites the projection discriminator (Sec. 3.3). — [GigaGAN 2303.05511](https://arxiv.org/html/2303.05511v2)

**Works with no GAN (so no D conditioning to report).**
- CausVid has GAN "TODO" placeholders only. Self Forcing++, Rolling Forcing and LongLive have no GAN. VERIFIED (prior notes). — [prior notes; CausVid dmd.py](https://github.com/tianweiy/CausVid/blob/master/causvid/dmd.py)
- Matrix-Game 2.0: VERIFIED, no discriminator. Distillation is "student initialization and DMD-based Self-Forcing training" (Sec. 4.2). "The student generator takes corresponding actions as input". Whether the teacher or critic sees actions is not stated. — [Matrix-Game 2.0 2508.13009](https://arxiv.org/html/2508.13009)

### Inferences
- [inference] There are three conditioning styles: (i) **implicit through the backbone** (AAPT, APT, Self Forcing, DMD2, One-Forcing, AAD-1): the condition is attended to by the diffusion-backbone D exactly as in the generator, and for AAPT this includes the context frames in the causal sequence; (ii) **projection / query-concatenation into light heads** (ADD, SF-V, POSE, LADD, StyleGAN-T, GigaGAN modulation); (iii) **unconditional** (Radian, OSV, Say-Dream-Act; MagicDistillation as described). Our frozen-VGG per-frame head belongs to family (ii)/(iii). The documented ways to add a context image there are ADD's DINOv2-L CLS projection of the source image and SF-V's projected first-frame condition.
- [inference] AAPT is the one work where D is conditioned on **all previous frames plus per-frame actions**, because D is a causal copy of G fed frames in place of noise. Its stability tricks (dropping extreme camera values, detaching past-frame inputs) suggest that conditioning inputs with heavy tails hurt adversarial stability.

### Gaps
- AAPT does not say exactly how the first frame and the per-frame controls enter D beyond "shifted to align with the frame inputs". There is no public code (VERIFIED in prior notes: none found).
- LADD's conditioning mechanism and POSE's image encoder are not specified.
- I did not verify T2V-Turbo, AnimateLCM, Video-LCM, Magic 1-for-1 (the arXiv HTML 2502.07701 returned 404), MarDini, StreamDiT, Yan, Hunyuan-GameCraft, GameNGen, Oasis or Genie 3. UNVERIFIED: to my knowledge T2V-Turbo, AnimateLCM and Video-LCM use no GAN head, and Genie 3, Oasis and GameNGen document no adversarial distillation. These are UNVERIFIED from memory.

---

## Q2. Does conditioning D on the context / first frame measurably improve faithfulness to the condition compared with an unconditional or text-only D?

### Takeaway
There is **no clean video ablation** of "first-frame/context-conditioned D vs unconditional D" on a faithfulness metric. The evidence is indirect:
- **ADD (image):** image conditioning of D beats text-only and none (FID 21.1 vs 21.2, CLIP-score 0.316 vs 0.307/0.302; text+image best at 20.6 / 0.319), a small effect.
- **POSE (I2V):** a multimodal head (query concatenated with image + text embeds) beats a plain cross-attention head (VBench-I2V Semantic Alignment 94.97 vs 91.36). But the plain head's inputs are not described, so this is not a clean ablation.
- **SF-V:** first-frame-conditioned per-frame (spatial-only) heads cause **copying** of the condition (static output). Conditioning on the image plus per-frame discrimination therefore creates a shortcut that needs a temporal/video-level D to break.

### Cited Findings
- VERIFIED (prior notes), ADD Table 1b "Discriminator conditioning. Combining image and text conditioning is most effective." FID / CLIP-score: none 21.2 / 0.302; text 21.2 / 0.307; image 21.1 / 0.316; both 20.6 / 0.319. Text: "image conditioning outperforms text conditioning". This is a 4000-iteration ablation. — [ADD 2311.17042](https://arxiv.org/abs/2311.17042)
- VERIFIED, POSE Table 3 head ablation at 1-NFE (SA = "Semantic Alignment", TC = "Temporal Coherence", FQ = "Frame Quality", VBench-I2V dimensions; caption "CA†: Multi-modal Cross-Attention"): Conv 75.55 / 57.52 / 52.11 / Quality 63.29; CA 91.36 / 72.23 / 65.29 / 78.31; CA† 94.97 / 72.26 / 65.47 / 79.56. The paper does not explicitly say whether plain CA omits the image/text embeddings. — [POSE 2508.21019v3](https://arxiv.org/html/2508.21019v3)
- VERIFIED, POSE: the fix for I2V "conditional frame collapse" was a generator-side **conditional SDS** term, not D conditioning. L_G = L_UAE-G + λ L_C-SDS with λ = 10. Table 3 λ ablation (SA / TC / FQ / Quality): λ=0 80.36 / 61.15 / 55.41 / 67.33; 2.5 86.83 / 66.18 / 59.96 / 72.87; 10 94.97 / 72.26 / 65.47 / 79.56; 100 92.28 / 70.24 / 63.62 / 77.31. — [POSE](https://arxiv.org/html/2508.21019v3)
- VERIFIED, SF-V: only spatial heads "causes the generator to produce frames that are all identical to the image condition" (Sec. 3.3). Table 2 FVD: spatial+temporal 180.9, spatial only 514.7, temporal only 539.2. There is no ablation of the projected conditions (image, σ′, frame index). — [SF-V](https://arxiv.org/html/2406.04324v2)
- VERIFIED, AAD-1 Table 3 (I2V/AR, D causality × logit granularity). Causal + frame-wise: "frame-wise heads produce completely static videos (Dynamic Degree 1.08)". Causal + video-wise: dynamics 42.07, drift 7.10. Bidirectional + frame-wise: drift 4.38, dynamics 39.04. Bidirectional + video-wise: drift 4.02, dynamics 39.29. "the primary driver of performance is the backbone's causality" (Sec. 5.2). The frame-wise D "can be exploited by copying the previous frame, producing static video". — [AAD-1](https://arxiv.org/html/2606.03972)
- VERIFIED, OSV (unconditional D): Limitations: "the distilled model exhibits less motion and heavily relies on the input images". So an unconditional D did not prevent over-reliance on the conditioning image. — [OSV](https://arxiv.org/html/2409.11367)
- VERIFIED, Radian (unconditional D) reports better prompt alignment than baselines anyway: VideoAlign TA four-step 0.3805 vs 0.3683 (Self Forcing). It claims the unconditional adversarial term limits "long-horizon error accumulation", with no drift metric reported. Its VBench Semantic score is slightly below Self Forcing (0.8054 vs 0.8082, Table 1a). — [Radian](https://arxiv.org/html/2609.40037v1)
- VERIFIED, AAPT: the D sees the real first frame implicitly, and the only drift result concerns the *training mode*. Teacher-forced adversarial training "fail[s] to generate proper videos at inference time … The content starts to drift significantly only a few frames into the generation process" (Sec. 4). Student forcing is "critical in mitigating error accumulation". There is no ablation of D conditioning. — [AAPT](https://arxiv.org/html/2506.09350)
- VERIFIED, DVD-GAN-FP: a context-conditioned temporal D gives FVD better than SV2P/SAVP on Kinetics-600 frame prediction (Table 4), but there is no unconditional-D ablation. The authors note that frame-conditional prediction scored worse FVD than unconditional synthesis, because the model is "forced to continue frames taken from videos which are class outliers" (Sec. 4.2.1). — [DVD-GAN](https://arxiv.org/pdf/1907.06571)

### Inferences
- [inference] The one controlled D-conditioning ablation (ADD) shows that conditioning on an embedding of the *specific source image* is the most useful single condition, more useful than text. The effect is small on FID and larger on CLIP-score (alignment). By analogy, an embedding of our real context frame (or its scene) is the condition most likely to help faithfulness. The effect size in video is unmeasured.
- [inference] SF-V and AAD-1 together warn that a **per-frame D that can see the conditioning image** (explicitly as in SF-V, or via causal attention as in AAD-1's causal frame-wise D) can be fooled by copying the condition or the previous frame, giving static output. Our D is per-frame. Conditioning it on context images therefore risks rewarding "repeat the context frame" unless the real positives show the motion the actions imply, e.g. by also scoring frame differences or a temporal stack. This is not shown in any paper for pixel/VGG Ds.
- [inference] The unconditional-D works that report good alignment (Radian, OSV) rely on DMD or regression to carry the conditioning. That matches our observed problem: an unconditional per-frame GAN pulls each ride toward the dataset scene mix whenever its gradient is not dominated by the conditional DMD term.

### Gaps
- No paper reports a first-frame-faithfulness metric (e.g. DINO/CLIP similarity to the context, or I2V-Subject/Background) for conditioned vs unconditioned D in AR video.
- No paper conditions a D on scene/class labels in video distillation. Class-projection Ds exist (Miyato & Koyama 2018, cited by ADD/SF-V/GigaGAN), but I did not verify a video use.

---

## Q3. How are real samples paired: the true continuation of the same prompt / first frame / context, or any real video?

### Takeaway
Almost all works use **unpaired real data**. Real clips come from the dataset with their *own* captions or conditions, independent of the fake's prompt: DMD2, One-Forcing and Radian say this explicitly; APT, AAD-1 and POSE draw from p_data. Paired constructions are the exceptions:
- **Self Forcing's GAN code** uses the *teacher ODE output for the same prompt* as "real" when ODE pairs exist.
- **SF-V, ADD and MobileI2V** noise or corrupt a real sample and score against that same sample, so real and fake share the condition (real x0 vs G(noised x0)).
- **AAPT's** Eq. 1 uses the same c for both terms, and its G uses the ground-truth first frame, but long rollouts (up to 55 s) are scored against ordinary 5-10 s dataset clips, so the real **continuation** of a generated segment does not exist.
- **DVD-GAN-FP** is the one design where real = real conditioning frames + real continuation and fake = the same real conditioning frames + generated continuation.

### Cited Findings
- VERIFIED, DMD2 code: real and fake are scored with **different** text embeddings. `compute_guidance_clean_cls_loss(real_image, fake_image, real_text_embedding, fake_text_embedding, …)` is called with `real_text_embedding=real_train_dict['text_embedding']` and `fake_text_embedding=text_embedding` (`main/sd_guidance.py` l.369-391, l.415-421). Loss: `softplus(pred_realism_on_fake) + softplus(-pred_realism_on_real)`. — [DMD2 sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py)
- VERIFIED, Self Forcing code: `if "ode_latent" in batch: clean_latent = batch["ode_latent"][:, -1]`, else the VAE encodes `batch["frames"]` (`trainer/gan.py` l.243-249). `real_image_or_video = clean_latent.clone()` is scored with the *same* duplicated prompt embeddings as the fake (`model/gan.py` l.144-160). With ODE data, "real" is therefore the teacher's sample for the same prompt (paired condition, not the same sample). — [Self-Forcing trainer/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/trainer/gan.py); [model/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/gan.py)
- VERIFIED, One-Forcing: "Real samples x_real come from the dataset and fake samples x_θ come from the current one-step causal generator" (Sec. 3.3). Algorithm 1 samples the critic minibatch with its own prompt c_φ, separate from the generator prompt c_G. — [One-Forcing](https://arxiv.org/html/2605.23458v1)
- VERIFIED, Radian: "The real and generated videos are sampled independently, and the mapping only aligns their relative temporal positions" (Sec. 3.3). The adversarial stream uses "captions associated with real videos" (A.5). — [Radian](https://arxiv.org/html/2609.40037v1)
- VERIFIED, AAPT: "The discriminator is trained on generated segments and real videos from the dataset" (Sec. 2.2). "such long single-shot videos are rare … average shot duration is only 8 seconds". So G produces e.g. 60 s, broken "into short segments, e.g., 10 seconds, for discriminator evaluation", with "an overlapping 1-second duration … to encourage segment continuation" (Sec. 2.2). "the discriminator does not need explicit supervision for each input frame." Training videos are "still from 5s to 10s"; extension up to 55 s (App. B). For camera control, "we randomly sample new camera trajectories for the extended parts" (App. G), so no real continuation exists for those. — [AAPT](https://arxiv.org/html/2506.09350)
- VERIFIED, AAPT teacher-forcing mode: D "always uses the KV cache from the real videos to attend to the ground-truth past frames" (App. D). This is the one place AAPT's D is conditioned on *real* past context. It was paired with teacher-forced G and failed (drift). — [AAPT App. D](https://arxiv.org/html/2506.09350)
- VERIFIED, APT: the training data is "a paired latent sample" and text condition (Sec. 3.1), from the original diffusion model's dataset. No same-prompt pairing of real vs fake is described. — [APT](https://arxiv.org/html/2501.08316)
- VERIFIED, AAD-1 and POSE: real x ~ p_data (AAD-1 Eq. 8; POSE Eq. 3), not paired. POSE's data includes a "synthetic dataset … generated by Wan2.1-T2V-14B, where the captions are from OpenVID" plus Koala-36M and Intern4K (Sec. 4.1). — [AAD-1](https://arxiv.org/html/2606.03972); [POSE](https://arxiv.org/html/2508.21019v3)
- VERIFIED, SF-V: "The noisy data points are derived from a dataset of real latents x0 via a forward diffusion process". G's sample is built from the noised real latent with that video's first frame as condition (Sec. 3.1-3.2). [inference] Real and fake therefore share the first frame. The paper does not state this explicitly. — [SF-V](https://arxiv.org/html/2406.04324v2)
- VERIFIED, OSV: Stage 1 uses "real data as the true condition for the GANs"; Stage 2 uses "data generated by the teacher model serving as the true condition" (Sec. 1). — [OSV](https://arxiv.org/html/2409.11367)
- VERIFIED, LADD: real = teacher-generated synthetic images "at a constant CFG value", with prompts from SD3's training set, to ensure "high and relatively uniform image-text aligned data". "Training with synthetic data significantly outperforms training with real data" (Sec. 3, 4.2). — [LADD](https://arxiv.org/html/2403.12015)
- VERIFIED, MCM: "the discriminator's objective is to distinguish between the generated video frame and the images from the image dataset" (Sec. 3.1). These are unpaired frames from a separate image set (LAION-aes, anime, etc.) or WebVid frames. — [MCM](https://arxiv.org/html/2406.06890)
- VERIFIED, MobileI2V: "The predicted clean video x̂_0 from G_S and the ground-truth clean video x_0 are treated as adversarial pairs" (Sec. 4.3). These are paired by sample. — [MobileI2V](https://arxiv.org/html/2511.21475)
- VERIFIED, Say-Dream-Act: real = the clean latent x0, i.e. the training clip the student denoises. Whether it is the true continuation of the same episode is not stated (Sec. 3.1.2). — [Say-Dream-Act](https://arxiv.org/html/2602.10717v1)
- VERIFIED, DVD-GAN-FP: D_T sees [conditioning frames ‖ G output]. Real = real videos, which contain their own conditioning frames, so real and fake share the context only if the same context is used for both. The text says only "concatenation of the conditioning frames and the output of G" (App. B.4). — [DVD-GAN](https://arxiv.org/pdf/1907.06571)

### Inferences
- [inference] Our setting is unusual: every student rollout starts from real context with the window's real actions, so the **true future exists**. Two designs are possible. (a) **Paired-relativistic (DVD-GAN-FP / SF-V / MobileI2V style):** RpGAN pairs D(real future | ctx, a) with D(student future | same ctx, a). The RpGAN difference then cancels anything D attributes to the context or scene, leaving only "is this the right continuation". (b) **Unpaired + conditioned (ADD / DMD2 style):** each real clip is scored with its own context embedding. No surveyed video distillation paper uses (a) with a context-conditioned D. AAPT came closest (shared c, GT first frame) but abandoned real continuations for long segments.
- [inference] A paired real future is the only construction that directly penalises scene substitution. Under unpaired real data, a context-conditioned D must *learn* the context-consistency relation from real (context, future) pairs alone. An unconditional D cannot express it at all: it scores only the marginal scene mix, which is the pull we observe.
- [inference] Pairing has a known cost. A real future is one sample of a stochastic future, so a paired D may penalise plausible alternative futures, the same mode-averaging pressure as regression. With real actions given and short windows this may be minor for robot rides, but it is unmeasured.

### Gaps
- No surveyed work compares paired-real vs unpaired-real Ds in video. LADD's synthetic-vs-real comparison and Self Forcing's use of ODE pairs are the closest evidence.

---

## Q4. Are mismatched-condition negatives used?

### Takeaway
Mismatched-condition negatives (real sample + wrong condition labelled fake, the "matching-aware" D of Reed et al. 2016) appear in **text-to-image GANs (GigaGAN)** with a measurable alignment gain. In video adversarial post-training they were **tried and dropped by APT** ("minimal improvements"). I found no video distillation work that uses wrong-context or wrong-first-frame negatives.

### Cited Findings
- VERIFIED, GigaGAN Sec. 3.3 "Matching-aware loss": "we match x with a random, independently sampled condition ĉ, and present them as a fake pair". It is applied to real and generated images (Eq. 8). Table 1 (64 px, FID-10k / CLIP-score, cumulative): + Attention 23.87 / 0.235 → + Matching-aware D 27.29 / 0.250 → + Matching-aware G and D 21.66 / 0.254. Matching-aware D alone *raised* CLIP-score but *worsened* FID; applying it to G and D improved both. — [GigaGAN 2303.05511v2](https://arxiv.org/html/2303.05511v2)
- VERIFIED, APT App. J: they explored "providing the discriminator with unmatched conditional pairs to penalize misalignment", but "our early experiments showed minimal improvements". "incorporating CLIP loss … could negatively impact visual fidelity, leading to poorer details and artifacts". — [APT App. J](https://arxiv.org/html/2501.08316)
- UNVERIFIED (search snippet only): Dual-MTGAN (2021, I2V motion transfer, not distillation) has an image D that "learns to flag mismatches between the generated frames and the conditioning image". — [Dual-MTGAN 2102.13329](https://arxiv.org/pdf/2102.13329)
- I found no mismatched negatives in AAPT, Self Forcing, DMD2, ADD, LADD, SF-V, POSE, AAD-1, One-Forcing, Radian, OSV or MCM (VERIFIED absent in the passages read; not a full-text search for each).

### Inferences
- [inference] For our problem (rides drifting to other scenes), a mismatched-context negative D(real future of ride A | context of ride B) → fake is the most direct way to make a conditioned D enforce scene consistency. Without it, a conditioned D can learn to ignore the condition, since unconditional realism already separates most fakes. GigaGAN's result suggests it improves alignment but can cost fidelity unless balanced. APT's null result is for text alignment of a huge DiT D and may not transfer to a strong, cheap-to-check visual condition such as a context frame.
- [inference] Mismatched pairs must be hard enough to matter (rides from different scenes) but not trivially separable. If every mismatched pair differs grossly in scene, D learns a scene-classifier shortcut. That is roughly the behaviour wanted here, but it says nothing about within-scene faithfulness.

### Gaps
- No video or AR work quantifies mismatched-context negatives. No work reports a D that learned to ignore its condition (see Q5).

---

## Q5. Reported failure modes (D ignoring the condition, shortcuts, over-constraint, drift, collapse) and remedies

### Takeaway
The documented failure modes are **static/copy shortcuts** (SF-V spatial-only heads copy the image condition; AAD-1 causal frame-wise D gives Dynamic Degree 1.08; OSV/MCM static outputs), **drift under teacher forcing** (AAPT), **conditional-frame collapse** in I2V (POSE), and **instability from heavy-tailed condition inputs** (AAPT camera outliers). Remedies:
- temporal or video-level D heads (SF-V, AAD-1);
- a bidirectional D (AAD-1);
- student-forcing rollouts (AAPT);
- a conditional SDS anchor (POSE);
- dropping outlier conditions (AAPT);
- LoRA or limited training to avoid static collapse (OSV, AAD-1).

No paper explicitly reports "D ignores its condition".

### Cited Findings
- VERIFIED, SF-V: spatial-only heads → "frames that are all identical to the image condition" (Sec. 3.3); fix: add temporal heads (Table 2, FVD 514.7 → 180.9). D input noise matters. With small noise "the discriminator can quickly learn to distinguish real samples from fake ones"; with high noise, "small adversarial gradients … increased artifacts". FVD 3370.4 at (P_mean, P_std) = (−2, −1) vs 180.9 at (−1, −1) (Table 3). — [SF-V](https://arxiv.org/html/2406.04324v2)
- VERIFIED, AAD-1: a frame-wise causal D is exploited "by copying the previous frame, producing static video"; fix: a bidirectional, video-level D (drift 4.02 vs causal video-wise 7.10). DMD warm-up is limited to "100 steps" because "prolonged training empirically leads to motion collapse". Regularisation λ = 0 gives "rapid training collapse" and λ = 50 gives "grid-like artifacts", so λ = 20. Long-horizon drift remains a stated limitation. — [AAD-1](https://arxiv.org/html/2606.03972)
- VERIFIED, AAPT: teacher-forcing adversarial training drifts "only a few frames into the generation"; fix: student forcing (Sec. 4). "detaching the pass-frame input from the gradient graph improves stability" (App. B). "current segment-based discrimination cannot enforce long-range consistency", and once defects emerge they "can be kept in the scene for a long time" (Sec. 4, Limitations). Large camera-embedding values are "detrimental to the stability of adversarial training", so those samples are dropped (App. G). — [AAPT](https://arxiv.org/html/2506.09350)
- VERIFIED, POSE: "conditional frame collapse": "abrupt transitions between conditional and generated frames" plus "motion collapse" (Sec. 4.2). At λ = 0, "the conditional and generated frames suffer from severe collapse and discontinuities" (Sec. 4.4). Fix: C-SDS λ = 10 plus a multimodal (image + text) D head. A conv head "is unable to stabilize adversarial training" (Sec. 4.4). "The frozen backbone easily leads to significant asymmetry" → self-discriminator (Sec. 3.2). — [POSE](https://arxiv.org/html/2508.21019v3)
- VERIFIED, OSV: "full-parameter training tends to result in the generation of static images" → LoRA (Sec. 4). LGP "tends to predict multiple static images" (App. B.1). Limitation: "less motion and heavily relies on the input images". — [OSV](https://arxiv.org/html/2409.11367)
- VERIFIED, MCM: dense per-frame adversarial loss "can lead to degraded temporal smoothness" → sparse frame sampling. Generated-only trajectories "may sometimes lead to near all-black videos" (~5%) → mix real trajectories (λ_real = 0.5). The image-dataset D removes watermarks learned from video data. — [MCM](https://arxiv.org/html/2406.06890)
- VERIFIED, APT: "using t=0 for our discriminator leads to collapse" → timestep ensemble (Sec. 3.3). Without approximated R1 "training collapses rapidly" (Sec. 5.1). "the discriminator can always differentiate before convergence" (App. I). Structural degradation is attributed to an "under-capacitated" G (Sec. 5.4). — [APT](https://arxiv.org/html/2501.08316)
- VERIFIED, One-Forcing: ASD's discriminator logit gap "effectively collapses" (near zero). One-Forcing's fix is "grounding the critic in real data". A forward-KL anchor at λ = 1 "suppress[es] motion" (Dynamic Degree 1.30) (Sec. 4.5). — [One-Forcing](https://arxiv.org/html/2605.23458v1)
- VERIFIED, MagicDistillation: "vanilla DMD suffers from training collapse after approximately 300 iterations"; DMD2 showed "significant changes in the subject's facial features" (identity drift in portrait I2V). Fixes are on the DMD side (weak-to-strong matching α_weak = 0.25, ground-truth regulariser), not on the D. The regulariser "adversely affect[s] the dynamic degree". — [MagicDistillation](https://arxiv.org/html/2503.13319)
- VERIFIED, AAD-1 on mixing DMD and GAN: the authors split them into stages because "the DMD loss pulls the generator toward the teacher while the GAN loss pulls it toward real data, resulting in unstable training dynamics" (VERIFIED, prior notes). — [AAD-1](https://arxiv.org/abs/2606.03972)
- VERIFIED, GigaGAN: the matching-aware D alone worsened FID (23.87 → 27.29) while improving CLIP-score (Table 1). This is a fidelity cost of condition-enforcement in D. — [GigaGAN](https://arxiv.org/html/2303.05511v2)

### Inferences
- [inference] "Over-constraint" in the literature shows up as **loss of motion**: static output from per-frame Ds that can see the condition (SF-V, AAD-1), from regression anchors (MagicDistillation, One-Forcing fKL) and from full fine-tuning (OSV). A context-conditioned *per-frame* VGG D in our pipeline is structurally the SF-V spatial-only / AAD-1 causal-frame-wise case, the configuration most associated with copy-the-condition collapse. A temporal component (frame-difference or multi-frame input) and real positives that move under the given actions are the documented counter-measures. Using a paired real future makes "static" detectably fake whenever the real future moves.
- [inference] "D ignores the condition" is not reported anywhere. It would be invisible in the metrics these papers use. A simple check for our case: logit sensitivity to swapping the context between batch items (real future with own vs other context) during training.
- [inference] AAPT's lessons that do transfer: train on **student-forced rollouts** (we already do), detach past-frame inputs, drop extreme-valued conditions (e.g. extreme throttle/steer values in action-conditioned inputs), and expect segment-local Ds not to enforce long-range consistency. Conditioning D on the *real* context or initial frames (which, unlike AAPT, we have for the whole window) is the one lever AAPT could not use for long segments.

### Gaps
- No paper measures scene substitution or "pull toward dataset scene mix" as a failure of an unconditional D. Radian and OSV (unconditional Ds) do not discuss it.
- No reported study of conditioning a frozen-feature (VGG/DINO) per-frame D on context-image features in AR video. The nearest designs are ADD (image, DINOv2-L CLS projection, small gain) and SF-V (projected first frame + temporal heads, no conditioning ablation).
