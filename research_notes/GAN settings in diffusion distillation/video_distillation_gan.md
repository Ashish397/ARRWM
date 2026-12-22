# GAN hyperparameters in video diffusion distillation and adversarial post-training (causal / autoregressive focus)

Scope note: I read the primary text (arXiv HTML or PDF, including the appendices) and, where code exists, the official repos (raw files via GitHub). Values marked **[unverified]** could not be confirmed word for word in a primary source. Values marked **[inference]** are my own calculations or readings, not author statements. Abbreviations: NS = non-saturating logistic loss; RpGAN = relativistic pairing loss; aR1/aR2 = the finite-difference ("approximated") R1/R2 introduced by APT; D = discriminator; G = generator.

## Q0. Which works use a GAN term at all?

### Takeaway
Among the canonical causal-video distillation works, CausVid, Self Forcing++, Rolling Forcing, LongLive, Infinity-RoPE, Reward Forcing and Causal-rCM use **no** GAN term. Self Forcing ships a GAN variant, but it is a **pure GAN** run that replaces DMD rather than adding to it. The causal works that add a GAN *on top of* DMD are 2026 papers: One-Forcing, Radian, ASD and a DMD+GAN baseline in Uncertainty DMD. APT, AAPT (APT2) and AAD-1 use a GAN as the sole objective in their final stage.

### Cited Findings
- **CausVid: no GAN.** The paper trains with ODE regression and then asymmetric DMD only. AdamW lr 2e-6 for 6000 iterations, guidance 3.5 — [CausVid arXiv 2412.07772](https://arxiv.org/html/2412.07772). The released code has placeholder comments `# Step 3: TODO: Implement the GAN loss` and `# Step 4: TODO: Compute the GAN loss` in `causvid/dmd.py` — [CausVid dmd.py](https://github.com/tianweiy/CausVid/blob/master/causvid/dmd.py). `configs/wan_causal_dmd.yaml` has no GAN keys: lr 2e-6, betas (0.9, 0.999), `dfake_gen_update_ratio: 5`, `real_guidance_scale: 3.5`, `num_frame_per_block: 3` — [CausVid config](https://github.com/tianweiy/CausVid/blob/master/configs/wan_causal_dmd.yaml).
- **Self Forcing: the GAN is an alternative objective, not an auxiliary one.** Table 2 reports "Self Forcing (Ours, GAN)" next to DMD and SiD (chunk-wise VBench Total 83.88 vs 84.31 for DMD; frame-wise 83.27 vs 84.26) — [Self Forcing arXiv 2506.08009](https://arxiv.org/html/2506.08009). In `trainer/gan.py` the generator loss is only `gan_G_loss` (no DMD term). The only released configs are `self_forcing_dmd.yaml` and `self_forcing_sid.yaml`; there is no GAN yaml — [Self-Forcing repo](https://github.com/guandeh17/Self-Forcing/tree/main/configs).
- **Self Forcing++: no GAN.** Text search of the full PDF finds no discriminator or adversarial term; it uses DMD-style rollout training plus GRPO — [Self-Forcing++ arXiv 2510.02283](https://arxiv.org/abs/2510.02283).
- **Rolling Forcing and LongLive: no GAN terms in the papers** (no "discriminator", "adversarial loss", "GAN" or "R1" hits in the full HTML text) — [Rolling Forcing 2509.25161](https://arxiv.org/html/2509.25161); [LongLive 2509.22622](https://arxiv.org/html/2509.22622). Rolling Forcing's repo copies Self Forcing's `model/gan.py` and `trainer/gan.py`, but ships only `rolling_forcing_dmd.yaml` — [RollingForcing repo](https://github.com/TencentARC/RollingForcing).
- **Infinity-RoPE: training-free** (an inference-time RoPE scheme); zero GAN mentions — [Infinity-RoPE 2511.20649](https://arxiv.org/abs/2511.20649).
- **Reward Forcing (Re-DMD + EMA-Sink): no GAN term in the method.** Only 2 passing mentions of adversarial/GAN in the PDF — [Reward Forcing 2512.04678](https://arxiv.org/abs/2512.04678).
- **Causal-rCM** deliberately avoids "GAN-style post-training". It lists GAN as needing "heavy architecture/hyperparameter tuning" with "unstable training", and describes APT2 as relying "on a relatively cumbersome GAN objective during the self-forcing stage" — [Causal-rCM 2606.25473](https://arxiv.org/abs/2606.25473).
- **T2V-Turbo and T2V-Turbo-v2: no GAN** (consistency distillation + reward feedback; the one "adversarial" hit in T2V-Turbo is a citation) — [T2V-Turbo 2405.18750](https://arxiv.org/html/2405.18750); [T2V-Turbo-v2 2410.05677](https://arxiv.org/html/2410.05677).
- **DOLLAR dropped the GAN on purpose:** "we abandon the adversarial loss in distillation since the GAN training can be unstable and the improvement can be marginal" — [DOLLAR 2412.15689](https://arxiv.org/html/2412.15689).
- **VSA / FastVideo DMD:** the VSA paper has no GAN term — [VSA 2505.13389](https://arxiv.org/html/2505.13389). A code search of the FastVideo repo finds "discriminator" only in a `tests/local_tests/cosmos25/README.md` note, with no GAN trainer for Wan DMD — [FastVideo repo](https://github.com/hao-ai-lab/FastVideo).
- **lightx2v / LightX2V:** the inference repo now has a training package with an optional GAN objective (`lightx2v_train/trainers/gan.py`). The shipped MiniMax-H3 DMD config sets `gan: enabled: false`, and the Wan2.1 DMD configs have no GAN block — [LightX2V gan.py](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/lightx2v_train/trainers/gan.py); [LightX2V configs](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_train/configs/train/dmd).
- **TMD's DMD2-v baseline and its stage-2 training include a GAN.** "w/o GAN" lowers one-step Wan2.1-1.3B VBench from 83.24 to 81.63 — [TMD 2601.09881](https://arxiv.org/abs/2601.09881).
- **Works that use a GAN as an auxiliary term with DMD (or SDS/VSD):** One-Forcing, Radian, ASD, MagicDistillation, TMD, POSE (with conditional SDS), Uncertainty DMD's "DMD + GAN" baseline — sources in the sections below.
- **Works that use a GAN as the primary objective:** APT, AAPT/APT2, AAD-1 (stage III), AnimateDiff-Lightning (with progressive distillation), SF-V, OSV, ADM (adversarial replacement for the DMD loss) — sources below.

### Inferences
- In the open causal Wan2.1 line (CausVid → Self Forcing → Rolling Forcing / LongLive / Self Forcing++ / Reward Forcing), no widely used recipe has a GAN on top of DMD. "DMD + GAN for causal Wan" is a 2026 development (One-Forcing, Radian, ASD), and its settings are much less established than DMD's own.

### Gaps
- Uncertainty DMD's "DMD + GAN" baseline settings are not given in the text I found — [UDMD 2609.11265](https://arxiv.org/abs/2609.11265).
- I found no public training code for APT, AAPT or AAD-1. All of their numbers come from the papers.

## Q1. Generator-side GAN weight relative to the distillation loss; reported gradient ratios

### Takeaway
Where a GAN is added to DMD on causal Wan2.1, the reported generator weights are **0.03** (One-Forcing; TMD's DMD2-v) and **1.0** (Radian). Code defaults are 0.01 (Self Forcing's pure-GAN code) and 0.005 (LightX2V). The **only reported gradient ratio** is Radian's: a median adversarial-to-DMD gradient-norm ratio of **0.838**, with cosine about −0.02 (nearly orthogonal).

### Cited Findings
- **One-Forcing (causal Wan2.1-1.3B, one-step, frame-wise):** L_G = L_DMD + λ_G L_adv and L_critic = L_fake + λ_D L_adv. Appendix Table 6: "Non-relativistic logistic loss, **λG = λD = 0.03**"; discriminator regularisation "None"; 200 iterations to convergence — [One-Forcing 2605.23458](https://arxiv.org/abs/2605.23458).
- **TMD / DMD2-v (Wan2.1 1.3B and 14B):** "Discriminator loss weight λ … **0.03**", with L = VSD(x̂) + λ·Discriminator(x̂) (Algorithm 2). Learning rates (student, discriminator, fake score) = (1e-5, 1e-5, 1e-5) — [TMD 2601.09881 Table 7](https://arxiv.org/abs/2601.09881).
- **Radian (causal Wan2.1-1.3B, DINOv2 representation GAN):** Stage III "L_G(u) = λ_DMD L_DMD + g_u λ_adv L_adv, **λ_DMD = λ_adv = 1**", with gate g_u = 1 throughout Stage III — [Radian 2609.40037 Appendix, Eq. 16](https://arxiv.org/abs/2609.40037).
- **Radian gradient measurement:** "In an auxiliary VideoMAE-based run, measurements over 127 generator updates yield a GAN–DMD gradient cosine similarity of −0.0234 ± 0.0534 … The **median adversarial-to-DMD gradient-norm ratio is 0.8381**". These are "loss-weighted, pre-clipping measurements" — [Radian 2609.40037](https://arxiv.org/abs/2609.40037).
- Radian also warns: "identical discriminator learning rates and adversarial weights do not imply equal supervision strength and require separate calibration" (DINOv3 "produces larger gradients … harder to stabilize") — [Radian](https://arxiv.org/abs/2609.40037).
- **ASD (causal Wan2.1, Self-Forcing based):** L_total = L_DMD + α·L_ASD, where L_ASD is an RpGAN loss between n-step and (n+1)-step outputs. The value of α is not stated in the text I extracted; an ablation says results are "robust across a wide range of hyperparameter" values of α and degrade most at α = 0 — [ASD 2511.01419](https://arxiv.org/abs/2511.01419). Default α **[unverified]**.
- **MagicDistillation (HunyuanVideo-based Magic141):** Algorithm 1 line 11: L_Gφ ← L_DMD + L_reg + L_dis. That is unweighted, so the effective GAN weight is **1** **[inference from pseudo-code; the line says L_dis where L_gen is meant]** — [MagicDistillation 2503.13319 Appendix F](https://arxiv.org/html/2503.13319).
- **Self Forcing GAN code:** `self.gan_g_weight = getattr(args, "gan_g_weight", 1e-2)` and `gan_d_weight` default 1e-2; this is a pure GAN objective, so there is no DMD term to weigh against — [Self-Forcing model/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/gan.py).
- **LightX2V GAN head:** defaults `generator_weight` 0.005 and `discriminator_weight` 0.01. The MiniMax-H3 doc: "Generator and discriminator loss weights are `0.005` and `0.01`" (an audio-video model, not Wan) — [LightX2V gan.py](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/lightx2v_train/trainers/gan.py); [minimax_h3_distill.md](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/docs/minimax_h3_distill.md).
- **POSE / V-PAE (Wan2.1-I2V-14B one-step):** L_G = L_UAE-G + λ·L_C-SDS with **λ = 10** on the SDS term, so the GAN weight is 1 against SDS weight 10. An ablation over λ ∈ {0, 2.5, 10, 100} gives the best score at 10 — [POSE 2508.21019](https://arxiv.org/abs/2508.21019).
- **DCM (detail expert, HunyuanVideo/CogVideoX):** L_G = E[1 − f_D(Ω(x_fake))] + L_FM, with unit weights on GAN and feature matching — [DCM 2506.03123](https://arxiv.org/abs/2506.03123).
- **SF-V (SVD I2V, one-step):** L_G = L_G_adv + λ L_recon with **λ = 0.1**, so the GAN has weight 1 and reconstruction 0.1 — [SF-V 2406.04324](https://arxiv.org/abs/2406.04324).
- **OSV (SVD I2V):** λ_LGP = λ_ACD = **0.1** on the hinge GAN term, against a Huber (c = 0.001) consistency/regression term — [OSV 2409.11367 Appendix C](https://arxiv.org/abs/2409.11367).
- **APT and AAPT:** the GAN is the only generator objective at that stage (after consistency-distillation initialisation), so there is no relative weight — [APT 2501.08316](https://arxiv.org/html/2501.08316); [AAPT 2506.09350](https://arxiv.org/html/2506.09350).
- **AAD-1:** Stage III is adversarial only, after a 100-step DMD warm-up. The authors separate DMD and GAN into sequential stages because "the DMD loss pulls the generator toward the teacher while the GAN loss pulls it toward real data, resulting in unstable training dynamics" — [AAD-1 2606.03972](https://arxiv.org/abs/2606.03972).

### Inferences
- Loss weights are not comparable across codebases, because Self-Forcing-style DMD normalises its gradient (One-Forcing notes the DMD gradient "is normalized by the average absolute real-score residual"). The DMD loss magnitude therefore depends on the implementation. A gradient-norm ratio is the only portable comparison, and Radian is the only video paper that reports one: about 0.84 at λ_adv = 1.

### Gaps
- None of APT, AAPT, Self Forcing, One-Forcing, TMD, AAD-1, ASD or MagicDistillation report a GAN-to-distillation gradient ratio.
- ASD's default α was not found.

## Q2. Discriminator regularisation (R1/R2, gamma, normalisation, approximate R1, lazy regularisation)

### Takeaway
Large video discriminators almost all use APT's **finite-difference approximate R1 (and R2)**: perturb the D input with Gaussian noise σ and penalise the squared change in the logit. The settings are: APT λ=100, σ=0.1 (video) / 0.01 (image); AAPT λ=1000, σ=0.1 with R1+R2; Self Forcing GAN λ=30, σ=0.05; AAD-1 λ=20, σ=0.05; ASD λ=600, σ=0.05; POSE uses a spatio-temporal variant normalised by ‖perturbation‖² with σ_s=0.01, σ_t=0.1. Lightweight-head designs (Radian, One-Forcing frame-wise) use **no** R1. I found no lazy regularisation; APT says aR1 is applied on every D step.

### Cited Findings
- **APT:** L_aR1 = ‖D(x,c) − D(N(x, σI), c)‖²₂, added to L_D with λ. "we use **λ=100, σ=0.01 for images and σ=0.1 for videos**." "The approximated R1 is applied on **every discriminator step**." Motivation: FSDP, gradient checkpointing and FlashAttention do not support double backward. Without aR1, "training collapses rapidly", the "discriminator loss … quickly approaches zero" and "the generator produces colored plates" (Sec. 5.1, Fig. 5) — [APT 2501.08316 Sec. 3.4](https://arxiv.org/html/2501.08316).
- **AAPT / APT2:** "apply both the approximated R1 and R2 regularizations as proposed in APT". L_aR1 = λ‖D(x0,c) − D(N(x0,σI),c)‖² and L_aR2 = the same on G(ε,c), "where **ε=0.1 and λ=1000**" — [AAPT 2506.09350 Appendix](https://arxiv.org/html/2506.09350). Note: the text writes "ε=0.1" while the equations use σ; I read this as σ = 0.1 **[inference: probable typo]**.
- **Self Forcing (paper):** L_reg = ½ E[‖f(x_t) − f(x_t + σε)‖² + ‖f(x̂_t) − f(x̂_t + σε̂)‖²] on **noisy** real and fake latents; L_D = RpGAN + λ L_reg; "We use **λ=30, σ=0.05** for all experiments." — [Self Forcing 2506.08009 Appendix A](https://arxiv.org/html/2506.08009).
- **Self Forcing (code) differs from the paper.** `r1_grad = (noisy_real_logit_perturbed - noisy_real_logit) / self.r1_sigma` and `r1_loss = self.r1_weight * torch.mean((r1_grad)**2)` (likewise for R2). Defaults are `r1_weight 0.0, r2_weight 0.0, r1_sigma 0.01, r2_sigma 0.01`, and the trainer sums `gan_D_loss + 0.5 * (r1_loss + r2_loss)`. So the code divides by σ (a finite-difference gradient estimate), while the paper equation does not — [Self-Forcing model/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/gan.py); [trainer/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/trainer/gan.py). Which form produced the paper's numbers is **[unverified]**.
- **AAD-1:** approximate R1 and R2 on noisy clips, δ ∼ N(0, σ²I) at the same τ; "setting the regularization weight **λ = 20** with a perturbation scale of **σreg = 0.05**" (Wan2.1-14B D) — [AAD-1 2606.03972](https://arxiv.org/abs/2606.03972).
- **ASD:** R1 and R2 "from the R3GAN objective" in the Self Forcing finite-difference form (with the ½); "We use **λ = 600, σ = 0.05** for all experiments." — [ASD 2511.01419 Appendix](https://arxiv.org/abs/2511.01419).
- **One-Forcing:** "the framewise configuration trains stably **without R1/R2** regularization, whereas the chunkwise counterpart requires these penalties"; Table 6: "Discriminator regularization: None" — [One-Forcing 2605.23458](https://arxiv.org/abs/2605.23458). The chunk-wise R1/R2 values are **[unverified]** (not found).
- **POSE / V-PAE (spatio-temporal differential R1):** x̃ = x̂_t + σ_s ε_s + σ_t ε_t; L_STR1 = E[‖D(x̃) − D(x̂)‖² / ‖σ_s ε_s + σ_t ε_t‖²]; "**σs = 0.01** … per frame, and **σt = 0.1** for disturbing the temporal distribution across the frames"; L_D = L_UAE-D + L_STR1, used "to avoid the gradient explosion of the discriminator heads". It is applied to the generated (fake) sample, i.e. R2-like — [POSE 2508.21019](https://arxiv.org/abs/2508.21019).
- **Radian:** no R1/R2. The heads use **spectrally normalised** Conv1d layers ("spectrally normalized Conv1d layers, local normalization, LeakyReLU with slope 0.2…"), with hinge loss and gradient-norm clipping at 10 — [Radian 2609.40037 Appendix](https://arxiv.org/abs/2609.40037).
- **TMD:** no R1/R2 found in the text. The discriminator is Conv3D heads on frozen-teacher features — [TMD](https://arxiv.org/abs/2601.09881).
- **SF-V:** real R1 gradient penalty with weight γ in L_D (hinge) — [SF-V 2406.04324 Eq. 11](https://arxiv.org/abs/2406.04324). The value of γ is **[unverified]** (not found in the extracted text).
- **MagicDistillation, ADM, AnimateDiff-Lightning, DCM, OSV:** no R1 settings found in the text.
- **Self Forcing D-side gradient clipping:** `max_grad_norm_critic` default 10.0 — [Self-Forcing trainer/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/trainer/gan.py).

### Inferences
- **Converting approximate R1 to an R3GAN γ [inference].** For small σ, E_ε[(D(x+σε) − D(x))²] ≈ σ²‖∇ₓD‖². That gives:
  - APT video λ=100, σ=0.1: ≈ 1·‖∇D‖² on real only, i.e. an R3GAN-style γ/2 ≈ 1, so γ ≈ 2.
  - APT image σ=0.01: ≈ 0.01·‖∇D‖².
  - AAPT λ=1000, σ=0.1: ≈ 10·(‖∇D‖²_real + ‖∇D‖²_fake), so γ ≈ 20.
  - Self Forcing paper λ=30, σ=0.05, with the ½: ≈ 0.0375 per term, so γ ≈ 0.075.
  - ASD λ=600, σ=0.05, with the ½: ≈ 0.75 per term, so γ ≈ 1.5.
  - AAD-1 λ=20, σ=0.05 (no ½ visible): ≈ 0.05 per term, so γ ≈ 0.1.
  - Self Forcing code (÷σ): γ_equiv = r1_weight. No released config sets it.
- All of these penalties act on the **latent (often noised latent)** input of billion-parameter DiT discriminators. Gradient norms scale with input dimension and parameterisation, so these γ-equivalents do **not** transfer to a pixel-input discriminator on 5×240×416×3 RGB with a tiny head. They only show that the video precedents span roughly two to three orders of magnitude.

### Gaps
- No video paper reports lazy regularisation (R1 every k steps). APT explicitly applies it every step.
- SF-V's γ was not found; One-Forcing's chunk-wise R1/R2 values were not found.

## Q3. Discriminator architecture (backbone, init, frozen/trainable, heads, feature layers)

### Takeaway
The dominant video design copies APT: the D backbone is **initialised from the diffusion model**, works in latent space, and gets cross-attention-only heads with a learnable query token at about 45%, 70% and 100% depth (APT 8B MMDiT: 16/26/36; Self Forcing Wan-1.3B: blocks 13/21/29 of 30; AAD-1 Wan-14B: 19/29/39; One-Forcing: 21/29). APT and AAD-1 train the whole backbone; Self Forcing, One-Forcing and ASD share the trainable fake-score backbone; TMD and DCM use frozen-teacher features with conv heads. **Frozen pretrained-encoder + light heads** designs (Radian on DINOv2-S/14, OSV on DINOv2, SF-V on a frozen SVD encoder) are the closest relatives of a frozen-VGG pixel discriminator.

### Cited Findings
- **APT:** D backbone = the pre-trained diffusion DiT (36 layers, 8B), in latent space, all parameters trained. "initializing it with the original diffusion model weights, as opposed to the distilled model weights used by the generator, yields better results." Cross-attention-only blocks at the **16th, 26th, 36th** layers; "Each block uses a single learnable token as the query to cross-attend to all the visual tokens", then the outputs are "channel-concatenated, normalized, and projected to yield a single scalar logit". Multi-layer features improve "structure and composition" — [APT Sec. 3.3](https://arxiv.org/html/2501.08316). Appendix F: freezing the backbone "produces undesirable artifacts"; lowering the backbone lr "causes slow convergence" — [APT App. F](https://arxiv.org/html/2501.08316).
- **AAPT / APT2:** D uses "the same causal generator architecture", initialised from the diffusion-adaptation weights, with logit projection layers. It "computes output logit for **every frame** instead of for the whole clip", which enables "parallel multi-duration discrimination". 8B MMDiT, 36 blocks; G+D = 16B — [AAPT Sec. 3 and Appendix](https://arxiv.org/html/2506.09350).
- **Self Forcing GAN (code):** heads are attached to the fake-score Wan2.1-T2V-1.3B (`fake_score.model.requires_grad_(True)`). The code is `if classify_mode and ii in [13, 21, 29]` with 3 register tokens (`RegisterTokens(num_registers=3, dim=1536)`, init std 0.02) and 3 `GanAttentionBlock`s. `_cls_pred_branch = Sequential(LayerNorm(1536*3), Linear(4608,1536), SiLU, Linear(1536, num_class))` produces one logit per clip. The comment reads "hard coded for WAN2.1-T2V-1.3B" — [Self-Forcing wan_wrapper.py](https://github.com/guandeh17/Self-Forcing/blob/main/utils/wan_wrapper.py); [wan/modules/model.py](https://github.com/guandeh17/Self-Forcing/blob/main/wan/modules/model.py). Paper: "we add additional cross-attention layers and classification heads to the initialized critic network" — [Self Forcing App. A](https://arxiv.org/html/2506.08009).
- **AAD-1:** D = Wan2.1-T2V(-14B) backbone, pretrained init, APT-style cross-attention heads at layers **19, 29, 39**. The D is **bidirectional** with one **video-level** logit while G stays causal. The ablation finds causal or frame-wise D variants revert "to motion collapse behaviors" (static videos). This contradicts AAPT's per-frame logits — [AAD-1 2606.03972](https://arxiv.org/abs/2606.03972).
- **One-Forcing:** a discriminator head on the trainable fake-score network (shared backbone), giving one logit for the whole sequence. Table 6: "Layers {21, 29}, 2 registers, 1536 feature dim, 2048 FFN dim, 12 heads" — [One-Forcing App. A](https://arxiv.org/abs/2605.23458).
- **ASD:** cross-attention layers and classification heads at layers **12, 21, 29** of the fake-score model. "These discriminator heads operate solely on backbone features and query tokens, without access to the timestep t." Per-step discriminators D_n share one backbone, with the n-th output logit dimension. The text says "we use the frozen fake score function as the backbone … following DMD2" — [ASD 2511.01419](https://arxiv.org/abs/2511.01419).
- **TMD / DMD2-v:** Conv3D heads on **unpatchified frozen-teacher features** at layers **(15, 22, 29)** for 1.3B and **(19, 29, 39)** for 14B. Discriminator parameters are **68M / 172M**. Teacher features were "more stable than using fake score features". Head ablation (one-step 1.3B VBench): Conv3D 83.24 > attention 82.36 ≈ Conv1D-2D 82.32 > no GAN 81.63 — [TMD Table 3, Table 7, App. A.3](https://arxiv.org/abs/2601.09881).
- **ADM (CogVideoX video):** frozen backbone; 3D heads made of 3×3×3 Conv3d (stride 1), 3×3 Conv2d (stride 2), GroupNorm(32), SiLU, 256 channels, AdaptiveAvgPool3d and Linear(256,1). Features are taken "every 3 DiT blocks", giving **10 heads (2B) / 14 heads (5B)** — [ADM 2507.18569 App. B.2](https://arxiv.org/abs/2507.18569).
- **MagicDistillation:** a DiT-based D that takes "the output from the final double block as the input" and uses "the initial layer of the single blocks" (pretrained weights, not shared) — [MagicDistillation Sec. 3.4](https://arxiv.org/html/2503.13319).
- **POSE / V-PAE:** a "self discriminator", where the backbone is the generator itself via **EMA** weights θ⁻, plus lightweight heads d_ψ with a semantic multimodal-attention head and learnable queries. "For the large-scale video model, the convolution head is unable to stabilize adversarial training" — [POSE 2508.21019](https://arxiv.org/abs/2508.21019).
- **Radian (closest to a frozen-feature pixel D):** frozen **DINOv2-S/14**, feature levels = patch-input + blocks **{6, 8, 10, 11}**, with the CLS readout broadcast-added to the patch tokens. Each level has an independent head of "spectrally normalized Conv1d layers, local normalization, LeakyReLU with slope 0.2, and a residual kernel-9 block with circular padding", then a kernel-1 layer giving **dense** per-token logits. The D is unconditional (no text) — [Radian App. A.6](https://arxiv.org/abs/2609.40037). Alternatives tested: DINOv3-S/16, SigLIP2-B/16, V-JEPA 2.1, VideoMAE, DINOv2+VideoMAE, and a DiT-GAN on Wan-14B features at {21, 28, 35, 39} — [Radian Table 8](https://arxiv.org/abs/2609.40037).
- **OSV:** "we adopt the same structure as StyleGAN-T, utilizing DINOv2. We freeze the pretrained weight of DINOv2 and add trainable temporal discriminator heads (1D conv) and spatial discriminator heads (2D conv)" — [OSV 2409.11367](https://arxiv.org/abs/2409.11367).
- **SF-V:** frozen SVD UNet encoder as the backbone, with a spatial and a temporal head after each of the 4 down-blocks (8 heads). Spatial heads fold time into batch; temporal heads fold space into batch — [SF-V 2406.04324](https://arxiv.org/abs/2406.04324).
- **AnimateDiff-Lightning:** the UNet encoder and mid-block (AnimateDiff with SD1.5 + motion module) as D backbone. The head is "3D convolution with a kernel size of 4 and a stride of 2, group normalization, and SiLU". "The entire discriminator, including the backbone, is trained." — [AnimateDiff-Lightning 2403.12706 Sec. 3.3](https://arxiv.org/html/2403.12706).
- **DCM:** frozen teacher as feature backbone, "extracting intermediate features with a fixed stride", with a trainable head and a feature-matching loss — [DCM 2506.03123](https://arxiv.org/abs/2506.03123).
- **LightX2V GanHead:** features from one block (`feature_block`, e.g. 49) are mean-pooled into `head_temporal_bins` (default 4) temporal bins, RMS-normalised, then MLP Linear→SiLU→Linear(1) (hidden 1024) — [LightX2V gan.py](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/lightx2v_train/trainers/gan.py).

### Inferences
- Video precedent splits into (a) trainable diffusion-backbone discriminators, which need aR1/aR2 and small learning rates, and (b) frozen-feature + light-head discriminators (Radian, OSV, SF-V, TMD, ADM), which use spectral norm or nothing and larger head learning rates. A frozen-VGG tiny-head D belongs to family (b). Its closest documented video relative is Radian, but Radian uses a much stronger feature network (DINOv2-S, 4–5 levels) and dense spectral-norm heads.

### Gaps
- No video work I found uses VGG features for the discriminator.

## Q4. Discriminator optimiser (lr, betas, D:G ratio, EMA)

### Takeaway
Large-backbone discriminators use tiny learning rates (1e-6 to 1e-5) with β1 = 0 (APT/AAPT RMSProp α=0.9 ≡ Adam(0, 0.9); Self Forcing, One-Forcing and ASD use AdamW(0, 0.999)). Light-head discriminators use larger rates (Radian 3e-5 then 3e-6, AdamW(0, 0.95); SF-V 1e-4). The DMD+GAN works update D with the critic **every iteration and G every 5th** (5:1). Self Forcing's pure GAN uses 1:1. EMA is applied to the generator only.

### Cited Findings
- **APT:** lr **5e-6** for both G and D (image), lowered to **3e-6** for video; batch 9062 (image) and 2048 (video). "RMSProp optimizer is used with **α=0.9**, which is equivalent to Adam with β1=0, β2=0.9"; no weight decay or gradient clipping; BF16. G EMA decay **0.995**; the EMA checkpoint is taken after 350 G updates. 1e-6 is too small and 1e-5 too large — [APT Sec. 3.5, App. F](https://arxiv.org/html/2501.08316). The D:G update ratio is not stated **[unverified]**.
- **AAPT:** RMSProp α=0.9 "following APT"; lr **3e-6**, batch 256, for 500 G updates. Long-video extension: batch 64 and lr raised to **1e-5** — [AAPT Appendix](https://arxiv.org/html/2506.09350).
- **Self Forcing GAN (Table 3):** batch 768. G and D optimiser AdamW β1=0, β2=0.999, ε=1e-8, weight decay 0.01. lr(G) = lr(D) = **2e-6**. **Generator/critic update ratio 1**. EMA 0.99 — [Self Forcing App. A Table 3](https://arxiv.org/html/2506.08009). Code: D-head parameters (`_cls_pred_branch`, `_gan_ca_blocks`) get `critic_lr * discriminator_lr_multiplier`, default 1.0 — [Self-Forcing trainer/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/trainer/gan.py); [default_config.yaml](https://github.com/guandeh17/Self-Forcing/blob/main/configs/default_config.yaml). The DMD config, for reference: lr 2e-6, lr_critic 4e-7, betas (0, 0.999), `dfake_gen_update_ratio: 5`, `ema_weight 0.99`, `ema_start_step 200` — [self_forcing_dmd.yaml](https://github.com/guandeh17/Self-Forcing/blob/main/configs/self_forcing_dmd.yaml).
- **AAD-1:** G lr **4e-7** with EMA 0.98. D: no EMA, backbone lr **1e-6**, head lr **2e-6**. Batch 256 via accumulation; 200 G steps — [AAD-1 Implementation details](https://arxiv.org/abs/2606.03972).
- **One-Forcing:** AdamW β1=0, β2=0.999, wd 0.01; lr **1e-5** for G and the fake-score critic (the D head shares the critic). "One critic update per iteration; one generator update every five iterations". EMA 0.99 starting after 50 iterations; 8 GPUs × batch 1 — [One-Forcing Table 6](https://arxiv.org/abs/2605.23458).
- **TMD DMD2-v:** lr 1e-5 for student, discriminator and fake score; "Student update frequency every 5-th iteration" — [TMD Table 7](https://arxiv.org/abs/2601.09881).
- **Radian (Table 7, chunk-wise):** D AdamW **(0, 0.95)**, wd 0, lr **3e-5** (Stage II calibration) → **3e-6** (Stage III), grad clip 10, no EMA. G AdamW (0, 0.999), lr 2e-6 → 5e-7, EMA 0.99. Fake score lr 4e-7. G updated once every 5 outer iterations. The GAN branch uses 8 videos per update (1 per worker); DMD uses 64 — [Radian App. A](https://arxiv.org/abs/2609.40037).
- **ASD:** AdamW β1=0, β2=0.999, wd 0.01; lr(G) 2e-6, lr(D) 4e-7. "The generator, fake score estimator, and discriminator are optimized alternately with a ratio of **1:4:1**", while elsewhere it states "generator/discriminator update ratio: 5:1" — [ASD Appendix](https://arxiv.org/abs/2511.01419). The two ratio statements conflict within the same appendix.
- **POSE:** adversarial phase lr 2e-6, Adam **β=(0.5, 0.999)**, EMA 0.995 (also used as the self-D backbone); 1000 steps — [POSE Sec. 4.1](https://arxiv.org/abs/2508.21019).
- **SF-V:** SM3 optimiser, lr **1e-5 (G)** and **1e-4 (D)**, momentum 0.5 and β 0.999; EMA 0.95; batch 32 — [SF-V Sec. 4](https://arxiv.org/abs/2406.04324).
- **MagicDistillation / vanilla DMD2 baseline:** lr 3e-6, batch 4; LoRA fake score and G "updated at a frequency ratio of 5:1". D is updated jointly with the LoRA (update(ζ, L_diffusion + L_dis)) — [MagicDistillation App. B, Alg. 1](https://arxiv.org/html/2503.13319).
- **AnimateDiff-Lightning:** "learning rate, etc., follow SDXL-Lightning exactly"; batch 256 — [ADL Sec. 3.4](https://arxiv.org/html/2403.12706).
- **LightX2V MiniMax-H3 PDMD:** student/fake lr 5e-5/4e-6, AdamW betas **(0, 0.9)**, wd 0; "The GAN head uses the fake optimizer settings" — [minimax_h3_distill.md](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/docs/minimax_h3_distill.md).

### Inferences
- β1 = 0 is near-universal in video precedent: APT, AAPT, Self Forcing, One-Forcing, ASD, Radian and LightX2V. POSE and SF-V use 0.5. β2 is 0.9 (APT/AAPT RMSProp, LightX2V), 0.95 (Radian D) or 0.999 (Self-Forcing lineage).

### Gaps
- APT, AAPT and AAD-1 do not state the D:G update ratio explicitly.

## Q5. Warm-up / delay / ramp schedules for the GAN term

### Takeaway
Video works do **staged** activation rather than a smooth ramp of the generator's GAN weight. Patterns: (i) initialise G by consistency distillation or ODE regression first (APT, AAPT); (ii) a short DMD-only warm-up, then GAN (AAD-1: 100 DMD steps; Radian frame-wise: 500 DMD steps); (iii) a **discriminator-only calibration** phase with the generator GAN gradient gated to 0 (Radian: 200 iterations; Self Forcing code: `discriminator_warmup_steps`, with an optimiser reset afterwards). I found no cosine or linear ramp of λ_G in any video work.

### Cited Findings
- **APT:** direct adversarial training from the diffusion model "leads to collapse"; G is first initialised by consistency distillation (CFG 7.5, fixed negative prompt) — [APT Sec. 3.2](https://arxiv.org/html/2501.08316).
- **AAPT:** diffusion adaptation (AdamW lr 1e-5, 20k + 6k + 4k iterations), then consistency distillation (5k iterations, s=24, no CFG), then adversarial training. The adversarial stage itself has a curriculum: 500 G updates at ≤10 s, then 500 with one extension (19 s), then 5 extensions (55 s) with batch 64 and lr 1e-5 — [AAPT Appendix](https://arxiv.org/html/2506.09350).
- **AAD-1:** Stage I ODE init (2000 steps); Stage II self-forcing DMD for "only **100 steps**" with early stopping ("prolonged training empirically leads to motion collapse"); Stage III GAN — [AAD-1](https://arxiv.org/abs/2606.03972).
- **Radian:** Stage II runs 200 outer iterations of DMD with the D being calibrated; "Generator-side adversarial supervision remains disabled throughout Stage II". A "tunable sanity gate blocks adversarial gradients from affecting the generator during this period, preventing an uninitialized discriminator from destabilizing generator training". Stage III sets g_u = 1 with lower learning rates. Frame-wise recipe: 500 DMD-only iterations, then 100 iterations of D calibration, then joint training — [Radian Sec. 3 and App. A](https://arxiv.org/abs/2609.40037).
- **Self Forcing code:** `discriminator_warmup_steps` (default 0). During warm-up only the parameters named `_cls_pred_branch` and `_gan_ca_blocks` get gradients and the generator is not trained. When warm-up ends the critic optimiser is re-created ("Resetting critic optimizer") — [Self-Forcing trainer/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/trainer/gan.py).
- **POSE:** "stability priming", 500 steps at lr 1e-6 with Adam (0.9, 0.999), before the adversarial phase — [POSE Sec. 4.1](https://arxiv.org/abs/2508.21019).
- **TMD:** KD warm-up helps one-step but "tends to introduce coarse-grained artifacts" in multi-step, so it is used only for one-step — [TMD](https://arxiv.org/abs/2601.09881).
- **One-Forcing:** generator initialised from Causal Forcing's ODE checkpoint; GAN active from the start of the 200 iterations. No warm-up is reported — [One-Forcing](https://arxiv.org/abs/2605.23458).

### Inferences
- A cosine ramp of the G-side GAN weight over 100 steps, with D trained from step 0, is a softer version of Radian's "D calibration then gate on". It differs in that the D is not calibrated before G sees its gradients, and nothing in the video literature compares the two.

### Gaps
- No video paper reports ablating a smooth λ_G ramp.

## Q6. Loss type

### Takeaway
The causal-Wan works split. Relativistic / R3GAN-style: AAPT, Self Forcing GAN, ASD. Non-saturating logistic: APT, AAD-1, One-Forcing, TMD, AnimateDiff-Lightning. Hinge: Radian, MagicDistillation, ADM, SF-V, OSV. AAPT is the only work that reports a direct comparison: relativistic was **more stable** than NS.

### Cited Findings
- **APT:** "we use the simple non-saturating variant", f_D = g_G = log σ(x), f_G = log(1 − σ(x)) — [APT Sec. 3.1](https://arxiv.org/html/2501.08316).
- **AAPT:** "we use R3GAN objective as our preliminary experiments find that it is **more stable than the non-saturating loss**… we adopt the relativistic loss and apply both the approximated R1 and R2"; f_G(x) = −log(1+e^{−x}), f_D(x) = −log(1+e^{x}) — [AAPT Sec. 3.2, Appendix](https://arxiv.org/html/2506.09350).
- **Self Forcing GAN:** RpGAN: L_D = −E log sigmoid(f(x_t) − f(x̂_t)) + λ L_reg; L_G = −E log sigmoid(f(x̂_t) − f(x_t)) — [Self Forcing Eqs. 5–7](https://arxiv.org/html/2506.08009). The code toggles this with `relativistic_discriminator` (default False → plain softplus NS) — [model/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/gan.py).
- **ASD:** "RpGAN objectives with R1 and R2 regularization terms following R3GAN" — [ASD](https://arxiv.org/abs/2511.01419).
- **One-Forcing:** softplus NS losses (Eqs. 4–5), "non-relativistic adversarial losses" — [One-Forcing](https://arxiv.org/abs/2605.23458).
- **AAD-1:** standard log-likelihood minimax / NS (Eq. 2 and L_G = −E log D) — [AAD-1](https://arxiv.org/abs/2606.03972).
- **TMD:** "average minimax loglikelihood objective over separate heads…"; "generator loss … average (non-saturating) negative log-likelihood" — [TMD App. A.3](https://arxiv.org/abs/2601.09881).
- **Radian:** dense **hinge** L_D = E⟨(1 − d_real)+⟩ + E⟨(1 + d_fake)+⟩ and L_adv = −E⟨d_fake⟩, averaged over frames, levels and tokens — [Radian Eqs. 11, 17–18](https://arxiv.org/abs/2609.40037).
- **MagicDistillation:** hinge D; G: −E D(G(ε)) — [MagicDistillation Eq. 4](https://arxiv.org/html/2503.13319). **ADM:** hinge (argued to minimise total-variation distance) — [ADM](https://arxiv.org/abs/2507.18569). **SF-V:** hinge with R1 — [SF-V Eq. 11](https://arxiv.org/abs/2406.04324). **OSV:** hinge (ReLU form) — [OSV Eqs. 6–10](https://arxiv.org/abs/2409.11367).
- **POSE:** the text says "Following the Hinge loss (Miyato et al. 2018)" but Eq. 3 is written in log form — [POSE Eq. 3](https://arxiv.org/abs/2508.21019). The exact form is **[unverified]**.
- **AnimateDiff-Lightning:** NS, L_D = −log p − log(1 − p̂), L_G = −log p̂ — [ADL Eqs. 8–9](https://arxiv.org/html/2403.12706).
- **DCM:** L_G = E[1 − f_D(·)] + L_FM; L_D = E f_D(fake) + E[1 − f_D(real)] (linear, WGAN-like form as written) — [DCM Eq. 10](https://arxiv.org/abs/2506.03123).

### Inferences
- RpGAN with R1+R2 (R3GAN) has direct video precedent in AAPT, Self Forcing GAN and ASD. All three apply it to latent-space DiT discriminators.

### Gaps
- None found beyond AAPT's one-line stability statement; no paper gives a quantitative NS-vs-RpGAN-vs-hinge comparison for video.

## Q7. What the discriminator sees (latent vs pixel, VAE decode, frames, crops, resolution, per-chunk vs whole clip, noise)

### Takeaway
Almost all video discriminators operate on **VAE latents** of the **whole clip** (21 latent frames = 81 RGB frames at 480×832 for Wan). Most use **timestep-noised** inputs (Self Forcing, AAD-1, One-Forcing, TMD, ASD, SF-V). APT feeds clean latents but conditions the backbone on a random shifted timestep. AAPT gives **per-frame** logits; AAD-1 argues for one **whole-video** logit from a bidirectional D. **Radian** is the main pixel-space precedent: it decodes a sparse set of frames through the VAE with gradients kept, uses random crops, and feeds a frozen encoder.

### Cited Findings
- **APT:** D gets "the raw sample x, x̂ without any noise corruptions" in latent space, but t=0 "leads to collapse", so the backbone timestep is sampled t ∼ shift(U(0,T), s) with **s=1 (image), s=12 (video)**, one t per sample. Video: 1280×720, 24 fps, 2 s (49 frames) — [APT Sec. 3.3](https://arxiv.org/html/2501.08316).
- **AAPT:** latent frames are input in place of the noise channels; t ∼ U(0,1), unshifted. Per-frame logits, with all generated frames evaluated in one parallel pass. Long-video training splits a 60 s generation into 10 s segments with 1 s overlap. Videos are 736×416 or 1280×720 — [AAPT Sec. 3.2, Appendix](https://arxiv.org/html/2506.09350).
- **Self Forcing GAN:** noisy real and fake latents at a shared critic timestep. "For a video generated from the output of the s-th step… only sampling t from [t_{s−1}, t_s] helps stabilize the training". Whole 21×16×60×104 latent clip, one logit — [Self Forcing App. A](https://arxiv.org/html/2506.08009); code clamps the critic timestep to [0.02T, 0.98T] and applies `critic_timestep_shift` — [model/gan.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/gan.py).
- **AAD-1:** "Unlike APT which operates on clean inputs, we apply Gaussian noise to the discriminator inputs… This noise injection is **essential** for stabilizing the training"; τ ∼ U[0, 1000]; whole-clip, video-level logit — [AAD-1](https://arxiv.org/abs/2606.03972).
- **One-Forcing:** "compares real video latents with generated rollouts at matched noise levels"; a "noised-latent GAN" with timestep shift 5.0; sequence-level logit on 21 latent frames of 16×60×104 — [One-Forcing Sec. 3.3, Table 6](https://arxiv.org/abs/2605.23458).
- **TMD:** teacher features at noisy inputs (x̂_t, t) and (x_t, t); latents [21, 60, 104] → 81 frames at 480×832. The "real" videos are **generated by Wan2.1-14B** (500k synthetic) — [TMD Sec. 4.1, App. A.3](https://arxiv.org/abs/2601.09881).
- **Radian (pixel D):** "uniformly sample M latent positions without replacement". For each, "only a short latent neighborhood N_q(i_m) … is decoded" and the centre RGB frame is used. Default **M = 8 of 21** latent positions, using "one-latent decoding chunks". DINOv2 input is area-resized to **518×518** (37×37 patches). "With probability 0.5, a square crop of side **64, 128, or 192** pixels is applied before resizing", with the same augmentation for real and fake. "Generated rollouts are decoded without gradients during discriminator updates, while generator updates retain gradients only through latent neighborhoods." "Checkpointed frozen-encoder and VAE forwards retain input gradients during generator updates." Real frames are aligned by normalised temporal position — [Radian Sec. 3.3, App. A.5–A.6](https://arxiv.org/abs/2609.40037).
- **ADM:** for its pixel-space D (image ADP stage), "the generator output will be first decoded via VAE decoder and then sent into the vision encoder" (SAM/DINOv2 layers 3, 6, 9, 12). The video (CogVideoX) runs use latent-space 3D heads — [ADM Sec. 4.2, App. B](https://arxiv.org/abs/2507.18569).
- **SF-V:** noise is added to real and fake latents before D, σ′ sampled from a discrete set — [SF-V Sec. 3](https://arxiv.org/abs/2406.04324).
- **OSV:** DINOv2 features, which requires decoded frames; training video 1024×768 then 576×320 at 7 fps, 14 frames — [OSV](https://arxiv.org/abs/2409.11367). Whether gradients flow through the decoder is **[unverified]**.
- **AnimateDiff-Lightning:** latent, with the D conditioned on x_t, t, the caption and a flow index — [ADL Sec. 3.3](https://arxiv.org/html/2403.12706).
- **LightX2V GAN:** noised inputs, σ sampled from a discrete grid up to `sigma_max` 0.999 — [LightX2V gan.py](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/lightx2v_train/trainers/gan.py).

### Inferences
- Discriminating one random chunk of 5 frames in pixel space resembles Radian's sparse decoding (8 single frames per video, with gradients through the VAE and the encoder). Radian's frames are single images and spread across the whole rollout. A 5-frame contiguous chunk adds a little temporal information but covers fewer temporal positions. No video precedent uses one fixed-size spatial crop (240×416 of 480×832) on every sample; Radian crops only half the time and resizes back to 518².

### Gaps
- None of the pixel-space precedents reports the GPU memory or time cost of backpropagating through the Wan VAE decoder.

## Q8. Reported instability and fixes

### Takeaway
Reported failure modes: D loss → 0 with "colored plates" (APT, fixed by aR1); motion collapse / static videos (AAD-1, fixed with a bidirectional whole-video D and a short DMD warm-up); DMD-vs-GAN conflict (AAD-1); persistent defects because the D enforces temporal consistency (AAPT); D-head gradient explosion (POSE, fixed with spatio-temporal R1); chunk-wise instability without R1/R2 (One-Forcing); flicker, zoom-ins and deformations with DiT-feature GANs (reported by Radian about One-Forcing); vanilla DMD/DMD2 collapse after ~300 iterations (MagicDistillation).

### Cited Findings
- **APT:** no aR1 leads to collapse (colored plates). A frozen D backbone causes artefacts. lr 1e-5 is too large. Quality degrades after ~350 G updates, hence the EMA checkpoint at 350. One-step outputs show "degradation in structure and text alignment" — [APT Sec. 5, App. D, F](https://arxiv.org/html/2501.08316).
- **AAPT:** "detaching the past-frame input from the gradient graph improves stability"; R3GAN is more stable than NS. "once the defects emerge, they can be kept in the scene for a long time since the discriminator also enforces temporal consistency". Camera-embedding outliers are "detrimental to the stability of adversarial training" — [AAPT Sec. 3.2, limitations, appendix](https://arxiv.org/html/2506.09350).
- **Self Forcing:** restricting the critic t to [t_{s−1}, t_s] and a "large batch size of 768" stabilise GAN training. SiD/GAN runs take 2–3 h on 64 H100s vs 1.5 h for DMD — [Self Forcing App. A](https://arxiv.org/html/2506.08009).
- **AAD-1:** causal or frame-wise D lead to "static-video collapse". Prolonged DMD leads to motion collapse (hence 100-step early stopping). Joint DMD+GAN is unstable (citing Tong 2025; Cheng 2025). Noise on D inputs is essential — [AAD-1](https://arxiv.org/abs/2606.03972).
- **One-Forcing:** frame-wise (1 latent frame per block) trains stably without R1/R2 and converges in 200 iterations. Chunk-wise (3 frames per block) needs R1/R2 and 750 iterations (VBench 81.60 vs 83.76) — [One-Forcing Sec. 4.3](https://arxiv.org/abs/2605.23458).
- **Radian about DiT-feature GANs:** One-Forcing "clips exhibit rapid flickering, unwanted zoom-ins, and structural deformations that inflate metrics despite degrading visual quality". Video-encoder D features (V-JEPA, VideoMAE) reduce motion (Dynamic 0.599 and 0.521). DINOv3 gives larger gradients and is harder to stabilise — [Radian Sec. 4](https://arxiv.org/abs/2609.40037).
- **POSE:** gradient explosion in the D heads leads to spatio-temporal R1. The conv head is unstable at 14B scale. Conditional-frame collapse in I2V needs the conditional SDS term (λ=10) — [POSE](https://arxiv.org/abs/2508.21019).
- **MagicDistillation:** "vanilla DMD suffers from training collapse after approximately 300 iterations" on HunyuanVideo; W2S matching plus a ground-truth regulariser fixes it — [MagicDistillation App. G](https://arxiv.org/html/2503.13319).
- **TMD:** teacher-feature D inputs are "more stable than using fake score features" — [TMD App. A.3](https://arxiv.org/abs/2601.09881).
- **Uncertainty DMD:** "DMD + GAN only brings limited diversity improvement" over DMD on Self-Forcing init — [UDMD 2609.11265](https://arxiv.org/abs/2609.11265).
- **DOLLAR:** GAN "can be unstable and the improvement can be marginal" — [DOLLAR](https://arxiv.org/html/2412.15689).

### Inferences
- Two recurring video-specific risks bear on a pixel D on a single chunk: (1) temporal artefacts the D cannot see (AAD-1's motion collapse comes from a D without global temporal context; a 5-frame chunk D also lacks it); (2) a GAN too weak to matter (UDMD: "limited" effect from DMD+GAN). Neither paper studies a pixel-space D at ~1% gradient share.

### Gaps
- No paper isolates the effect of GAN gradient share on flicker or texture artefacts.

## Comparison: our settings vs the video precedent

### Takeaway
Most of our settings have some video precedent. RpGAN + R1/R2 has precedent in AAPT, Self Forcing and ASD. β1=0 is near-universal. A frozen feature network with tiny heads and a pixel D with gradients through the VAE has precedent in Radian. Two settings sit **far outside** the precedent: (1) our GAN gradient share (~0.3–0.9% of the generator gradient norm) is about **100× smaller** than the only reported video figure (Radian: median GAN/DMD norm ratio 0.84 at λ_adv=1); (2) our D learning rate (2e-4) is about **7×** higher than the highest light-head video precedent (Radian's 3e-5 in D calibration, then 3e-6), although SF-V used 1e-4. Our R1+R2 γ=100 cannot be compared directly, because all video aR1 values act on latent-space DiT discriminators.

### Cited Findings
| Parameter | Ours | Closest video precedent(s) |
|---|---|---|
| G GAN weight vs DMD=1 | 0.1 | 0.03 One-Forcing ([2605.23458](https://arxiv.org/abs/2605.23458)); 0.03 TMD ([2601.09881](https://arxiv.org/abs/2601.09881)); 1.0 Radian ([2609.40037](https://arxiv.org/abs/2609.40037)); ≈1 MagicDistillation pseudo-code ([2503.13319](https://arxiv.org/html/2503.13319)); 0.005 LightX2V default ([gan.py](https://github.com/ModelTC/LightX2V/blob/main/lightx2v_train/lightx2v_train/trainers/gan.py)) |
| Measured GAN gradient share | ~0.3–0.9% of G grad norm | Radian: median adv/DMD norm ratio 0.8381, cosine −0.023 ([2609.40037](https://arxiv.org/abs/2609.40037)); no other video paper reports one |
| Loss | RpGAN | RpGAN: AAPT ([2506.09350](https://arxiv.org/html/2506.09350)), Self Forcing GAN ([2506.08009](https://arxiv.org/html/2506.08009)), ASD ([2511.01419](https://arxiv.org/abs/2511.01419)); NS: APT, AAD-1, One-Forcing, TMD; hinge: Radian, ADM, SF-V, OSV, MagicDistillation |
| D regularisation | R1+R2, γ=100 (R3GAN summed), exact gradients | aR1/aR2 finite differences only: APT λ=100, σ=0.1 (video) ([2501.08316](https://arxiv.org/html/2501.08316)); AAPT λ=1000, σ(ε)=0.1 R1+R2; Self Forcing λ=30, σ=0.05; AAD-1 λ=20, σ=0.05; ASD λ=600, σ=0.05; POSE σs=0.01/σt=0.1 normalised; none in Radian (spectral norm) or One-Forcing frame-wise |
| D architecture | ~0.65M-param trainable head on frozen VGG relu1_2/relu2_2 at 3 scales | Frozen-feature + light heads: Radian (DINOv2-S/14, 5 levels, SN Conv1d dense heads); OSV (DINOv2 + 1D/2D heads); SF-V (frozen SVD encoder, 8 heads); TMD (frozen teacher feats, Conv3D, 68M params at 1.3B). No VGG precedent found |
| D optimiser | Adam lr 2e-4, (0, 0.9) | Radian D AdamW lr 3e-5 → 3e-6, (0, 0.95), wd 0, clip 10; SF-V D lr 1e-4 (SM3, 0.5/0.999); APT/AAPT RMSProp α=0.9 ≡ Adam(0, 0.9) at 3e-6 to 5e-6 (8B trainable D); Self Forcing 2e-6 AdamW(0, 0.999) |
| D:G update ratio | 1:1 | Self Forcing GAN 1:1 ([Table 3](https://arxiv.org/html/2506.08009)); DMD+GAN works update D every iteration and G every 5th: One-Forcing, TMD, Radian, ASD |
| GAN schedule | cosine ramp of λ_G over first 100 steps, D from step 0 | Gated: Radian 200 D-calibration iterations with g=0, then g=1; Self Forcing code `discriminator_warmup_steps` (heads only, then optimiser reset); AAD-1 100-step DMD warm-up then GAN; no smooth ramp found |
| D input | pixels, 1 random chunk, 5 frames, 240×416 crop of 480×832, through VAE decoder with gradients | Radian: 8 sampled single frames per 21-latent rollout, VAE-decoded with G gradients, 518² resize, random 64/128/192 crop with p=0.5; most others: whole-clip noisy latents (Self Forcing, AAD-1, One-Forcing, TMD) or clean latents with timestep ensemble (APT) |
| Noise on D input | none (clean decoded pixels) | Noise "essential" in AAD-1; Self Forcing restricts t to [t_{s−1}, t_s]; APT uses clean latents but a random backbone timestep; Radian uses clean decoded frames (no noise), as we do |

### Inferences
- **GAN strength.** At 0.3–0.9% of gradient norm, our GAN term contributes roughly two orders of magnitude less than Radian's (~84% of the DMD norm). Our nominal weight 0.1 sits between One-Forcing/TMD's 0.03 and Radian's 1, but those weights act on different discriminators and DMD normalisations. On the only measured precedent, our GAN is much weaker. If the aim is a GAN that actually moves the generator, Radian is the evidence that a ratio near 1 with a frozen-feature pixel D can be stable when combined with D calibration first, hinge loss, spectral norm, crops and lower learning rates in the joint phase **[inference]**.
- **Regularisation.** γ=100 with exact R1+R2 on a tiny head over frozen VGG features has no direct video precedent. Radian's analogue uses no gradient penalty and relies on spectral norm + hinge + augmentation. A large γ on a weak, tiny D may itself help explain the small GAN gradient **[inference, untested]**.
- **D learning rate and ratio.** 2e-4 with 1:1 updates is aggressive compared with Radian (3e-5 calibration / 3e-6 joint, D updated every iteration with G every 5th). The β choice (0, 0.9) matches APT/AAPT's RMSProp convention exactly **[inference]**.
- **What D sees.** Single-chunk 5-frame pixel crops match Radian-style sparse decoding in spirit. AAD-1's evidence that local or causal discrimination fails to catch motion collapse suggests our chunk-level D will not police long-horizon temporal drift; it can only police per-chunk appearance and short-range motion **[inference]**.
- **Schedule.** A 100-step cosine ramp has no direct precedent. The closest analogue is Radian's D-only calibration followed by a hard gate on. Our ramp starts G-side gradients while the D is still uncalibrated, which Radian explicitly avoids **[inference]**.

### Gaps
- No video paper reports results with a VGG (or other ImageNet-CNN) pixel discriminator, a fixed-crop chunk discriminator, or R1 γ in R3GAN convention for a pixel-input D. These comparisons are therefore by analogy only.
