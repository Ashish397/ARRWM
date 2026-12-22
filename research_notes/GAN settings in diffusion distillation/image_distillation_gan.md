# GAN hyperparameters in image diffusion-distillation methods that add an adversarial loss

Scope: DMD2, ADD (SDXL-Turbo), LADD (SD3-Turbo), SANA-Sprint, SDXL-Lightning, Hyper-SD, TDM, plus SiDA (a DMD-family follow-up that does report its GAN settings). Unless marked otherwise, every number was read verbatim from the paper PDF text (arXiv) or from the official repo file named. "[derived]" means I computed it from code. "[unverified]" means I could not confirm it verbatim.

Primary sources used:
- DMD2 paper: https://arxiv.org/abs/2405.14867 (Sec. 4.3, App. F.1-F.4). Code: https://github.com/tianweiy/DMD2 (`main/edm/edm_guidance.py`, `main/edm/train_edm.py`, `main/sd_guidance.py`, `main/train_sd.py`, `experiments/*/*.sh`)
- ADD: https://arxiv.org/abs/2311.17042 (Sec. 3.2, Sec. 4, Table 1). No official training code.
- LADD: https://arxiv.org/abs/2403.12015 (Sec. 3, 4.1, 5). No official training code.
- SANA-Sprint: https://arxiv.org/abs/2503.09641 (Sec. 3.3, Tables 3/5/6, Alg. 2, App. F.1/F.2). Code: https://github.com/NVlabs/Sana (`configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml`, `train_scripts/train_scm_ladd.py`, `diffusion/model/nets/sana_ladd.py`, `diffusion/model/nets/ladd_blocks.py`, `diffusion/utils/config.py`)
- SDXL-Lightning: https://arxiv.org/abs/2402.13929 (Sec. 3.2-3.7)
- Hyper-SD: https://arxiv.org/abs/2404.13686 (Sec. 2, 3.1, 3.3, 4.1)
- TDM: https://arxiv.org/abs/2503.06674
- SiDA: https://arxiv.org/abs/2410.14919 (Sec. 3, Eqs. 7-10, appendix hyperparameter tables)

---

## Q1. Generator-side GAN loss weight relative to the distillation loss; any reported gradient-norm ratio

### Takeaway
The nominal generator GAN weights are very different across works: DMD2 uses 1e-3 to 5e-3 on top of a DMD loss of weight 1. SANA-Sprint uses 0.5 (with sCM at 1). ADD uses adversarial weight 1 with distillation weight lambda = 2.5. SiDA uses 0.01 multiplied by C·W·H. LADD and SDXL-Lightning use the adversarial loss alone. No paper reports a GAN-to-distillation gradient-norm ratio. These nominal weights cannot be compared directly, because each work normalises its losses differently.

### Cited Findings
- **DMD2, ImageNet-64:** "The weight for the GAN loss is set to 3 × 10−3" (App. F.2). The code agrees: `--gen_cls_loss_weight 3e-3` in `experiments/imagenet/imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch.sh` and in `..._lr5e-7_resume.sh`. The generator loss is `loss_dm + gen_cls_loss * gen_cls_loss_weight` (`main/edm/train_edm.py` L251-254). The DMD term has implicit weight 1. — [DMD2 paper](https://arxiv.org/abs/2405.14867); [DMD2 ImageNet script](https://github.com/tianweiy/DMD2/blob/main/experiments/imagenet/imagenet_gan_classifier_genloss3e-3_diffusion1000_lr2e-6_scratch.sh); [train_edm.py](https://github.com/tianweiy/DMD2/blob/main/main/edm/train_edm.py)
- **DMD2, SD1.5:** stage 2 "enable[s] the GAN loss with a weight of 10−3" (App. F.3). Script: `--gen_cls_loss_weight 1e-3`. Generator loss = `loss_dm * dm_loss_weight (default 1.0) + gen_cls_loss * gen_cls_loss_weight` (`main/train_sd.py` L369-372, default L664). — [DMD2 paper](https://arxiv.org/abs/2405.14867); [SD1.5 GAN script](https://github.com/tianweiy/DMD2/blob/main/experiments/sdv1.5/laion6.25_sd_baseline_8node_guidance1.75_lr5e-7_seed10_dfake10_diffusion1000_gan1e-3_noode_resume_fixdata.sh); [train_sd.py](https://github.com/tianweiy/DMD2/blob/main/main/train_sd.py)
- **DMD2, SDXL (1-step and 4-step):** `--gen_cls_loss_weight 5e-3`. The paper does not state this value; App. F.4 gives no GAN weight, so it is verified from code only. — [SDXL 4-step script](https://github.com/tianweiy/DMD2/blob/main/experiments/sdxl/sdxl_cond999_8node_lr5e-7_denoising4step_diffusion1000_gan5e-3_guidance8_noinit_noode_backsim_scratch.sh); [SDXL 1-step script](https://github.com/tianweiy/DMD2/blob/main/experiments/sdxl/sdxl_cond399_8node_lr5e-7_1step_diffusion1000_gan5e-3_guidance8_noinit_noode.sh)
- **DMD2 discriminator-side weight:** the fake-score/D network minimises `loss_fake_mean + guidance_cls_loss * w`. Here w = `--cls_loss_weight 1e-2` for ImageNet (`train_edm.py` L280-282) and `--guidance_cls_loss_weight 1e-2` for SD1.5/SDXL (`train_sd.py` L399-401). The GAN classifier loss is therefore down-weighted 100x relative to the fake-score denoising loss. The paper does not state this 1e-2. — [train_sd.py](https://github.com/tianweiy/DMD2/blob/main/main/train_sd.py); [train_edm.py](https://github.com/tianweiy/DMD2/blob/main/main/edm/train_edm.py)
- **DMD2 loss normalisation (relevant to reading the weights):** the DMD loss is `0.5 * F.mse_loss(x, (x - grad).detach(), reduction="mean")`, with `grad = (p_real - p_fake) / mean(|p_real|)` per sample. That is a mean over B·C·H·W elements. The generator GAN loss is `F.softplus(-logits).mean()`, a mean over the batch only (`edm_guidance.py` L105-111, L199; `sd_guidance.py` L238-241, L323). — [edm_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/edm/edm_guidance.py); [sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py)
- **DMD2 gradient ratio:** neither the paper nor the code reports one. The code contains commented-out debug lines that print `grad_dm.abs().mean()` and `grad_cls.abs().mean()` with respect to the generated image (`edm_guidance.py` L240-245; `sd_guidance.py` L353-363). The authors inspected the ratio but did not publish it. — [edm_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/edm/edm_guidance.py); [sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py)
- **DMD2 ablation:** "Omitting the GAN loss results in oversaturated and overly smoothed images" (SDXL). Removing the DM objective "reduces our approach to a pure GAN-based method, which struggles with training stability" (Sec. 5.3). — [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **ADD:** L = L_adv^G + λ·L_distill with "a distillation weighting factor of λ = 2.5 across all experiments" (Sec. 4). The adversarial term has weight 1, so adv:distill = 1:2.5 = 0.4:1. The distillation distance is the squared L2 norm, with weighting c(t) = α_t (exponential) by default. The final model uses NFSD (Table 1d). Table 1d: L_adv alone FID 20.8 / CS 0.315; L_adv + λL_distill,exp 20.6 / 0.319. — [ADD](https://arxiv.org/abs/2311.17042)
- **LADD:** "training on synthetic data can be effectively conducted using only an adversarial loss"; a distillation loss helps only with real data (Sec. 4.2). An additional distillation loss is used for the inpainting model, and its weight is not given (Sec. 5.2). — [LADD](https://arxiv.org/abs/2403.12015)
- **SANA-Sprint:** "ℒ = ℒsCM + λℒadv, where λ = 0.5 by default, as in Tab. 5" (Sec. 3.3). Table 5 (sCM:LADD → FID/CLIP): 1.0:1.0 → 8.81/27.93; 1.0:0.5 → 8.43/27.85; 1.0:0.1 → 8.90/27.76. Code config: `adv_lambda: 0.5`, `scm_lambda: 1`. The code default `adv_lambda` is 1.0 (`config.py` L300). The generator hinge loss is `-torch.mean(pred_fake)`, where pred_fake comes from the summed multi-head output (`train_scm_ladd.py` L571-583). — [SANA-Sprint](https://arxiv.org/abs/2503.09641); [SANA-Sprint config](https://github.com/NVlabs/Sana/blob/main/configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml); [train_scm_ladd.py](https://github.com/NVlabs/Sana/blob/main/train_scripts/train_scm_ladd.py)
- **SANA-Sprint Table 3:** sCM only FID 8.93 / CLIP 27.51; LADD only 12.20 / 27.00 ("results in instability and suboptimal performance"); both 8.11 / 28.02. — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- **SDXL-Lightning:** the adversarial stages replace MSE with the adversarial objective ("Instead of using the MSE loss … we use an adversarial discriminator", Sec. 3.2). MSE is used only for the first 128→32 stage. No mixing weight is given. — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **Hyper-SD:** "we employ a hybrid of adversarial loss, as proposed in sdxl-lightning, and MSE Loss … we dynamically increase the weight of the adversarial loss and diminish that of the MSE loss across the training stages" (Sec. 3.1). No numeric weights are given. — [Hyper-SD](https://arxiv.org/abs/2404.13686)
- **SiDA:** generator loss = Σ (ω(t)a²/2σ⁴)·[λ_sid·L_sid + λ_adv,θ·C·W·H·L_adv], "where we set λsid = 100 and λadv,θ = 0.01 by default" (Eq. 8). The fake-score/D side uses λ_adv,ψ = 1 for EDM and 100 for EDM2, chosen "to approximately balance the loss scales" (Eq. 9 and text). — [SiDA](https://arxiv.org/abs/2410.14919)
- **TDM:** a text search of the arXiv PDF found no adversarial, discriminator or GAN term, so TDM reports no GAN settings. — [TDM](https://arxiv.org/abs/2503.06674)

### Inferences
- DMD2's 3e-3 is not "0.3% of the DMD strength". The DMD loss is a per-element mean, so its gradient on each latent or pixel element is about grad/(B·C·H·W). The GAN loss is a per-sample mean. Relative to the per-sample GAN term, the DMD gradient is divided by C·H·W. [derived] C·H·W is 12,288 for ImageNet-64 pixels, 16,384 for SD1.5 64×64×4 latents, and 65,536 for SDXL 128×128×4 latents. In a "sum over elements" convention, DMD2's effective GAN:DMD weight would therefore be much larger than 3e-3. Treat this as an inference from the code. The authors' commented-out gradient printing suggests they tuned the weight by looking at gradient magnitudes.
- SiDA explicitly multiplies λ_adv by C·W·H to put the per-image adversarial loss on the same per-pixel footing as the distillation loss. It is the only work that documents this normalisation.

### Gaps
- No work reports a measured gradient-norm ratio between the GAN and distillation terms.
- ADD and LADD give no learning rates or optimiser settings (see Q4).

---

## Q2. Discriminator regularisation (R1/R2, gamma, normalisation convention, approximate R1, lazy interval)

### Takeaway
Only ADD uses R1 in its reported setup. It uses γ = 1e-5, computed on the inputs of each discriminator head (feature space), not on pixels. SANA-Sprint's code has an optional head-input R1 (default weight 1e-5), but the released config leaves it off. DMD2 uses no gradient penalty. SDXL-Lightning explicitly trains "without the need for expensive R1 regularization". Instead, every latent-space method injects diffusion noise into the discriminator's inputs, at all noise levels. None of these works uses R2, approximate R1, or lazy regularisation.

### Cited Findings
- **ADD:** D loss = Σ_k max(0, 1 − D_k(F_k(x0))) + γR1(φ) + Σ_k max(0, 1 + D_k(F_k(x̂θ))) (Eq. 3). "Rather than computing the gradient penalty with respect to the pixel values, we compute it on the input of each discriminator head Dϕ,k. We find that the R1 penalty is particularly beneficial when training at output resolutions larger than 128² px." "The R1 penalty strength γ is set to 10−5" (Sec. 4). The paper does not state the normalisation (sum versus mean, or any factor of ½). StyleGAN-T++ (App. C) has "R1 penalty applied at each discriminator head". — [ADD](https://arxiv.org/abs/2311.17042)
- **SANA-Sprint code:** `calculate_gradient_penalty` computes, for each head i, the gradients of the head logits (grad_outputs = ones) with respect to that head's input. It reshapes them to (bs, -1), adds `gradients.norm(2, dim=1) ** 2` across heads, and returns `grad_penalty.mean() / len(head_inputs)`. That is a squared L2 norm summed over all feature elements, averaged over the batch and the heads. It is added as `loss_D + r1_penalty_weight * r1_penalty` (`train_scm_ladd.py` L704-739). Defaults are `r1_penalty: False` and `r1_penalty_weight: 1.0e-5` (`config.py` L304-305). The released SanaSprint 1600M config does not set `r1_penalty`, so R1 is off. — [train_scm_ladd.py](https://github.com/NVlabs/Sana/blob/main/train_scripts/train_scm_ladd.py); [config.py](https://github.com/NVlabs/Sana/blob/main/diffusion/utils/config.py); [SANA-Sprint config](https://github.com/NVlabs/Sana/blob/main/configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml)
- **SANA-Sprint paper:** Eq. 11-12 contain no regulariser term. — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- **DMD2:** no R1 term appears in the code. The guidance loss is `loss_fake_mean + w·guidance_cls_loss`, and grad clipping uses `max_grad_norm` (default 10) (`train_sd.py` L399-404; `train_edm.py` L280-285). The paper does not mention R1. The substitute is "diffusion GAN" noise: `--diffusion_gan --diffusion_gan_max_timestep 1000` adds forward-process noise at t ~ U{0, …, 999} to both real and fake inputs before D (`sd_guidance.py` L145-150; `edm_guidance.py` L174-181, Karras sigmas for EDM). — [sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py); [edm_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/edm/edm_guidance.py)
- **SDXL-Lightning:** "We find our training stable without the need for expensive R1 regularization nor switching to L2 attention" (Sec. 3.3). Instead it noises both teacher-predicted and student-predicted x̂0 to t* ∈ {10, 250, 500, 750}, first with 1:1:1:1 weighting and then 5:1:1:1 "after the model is trained stable" (Sec. 3.7.2). The paper says this "can also be viewed from the lens of … discriminator augmentation, and multi-scale discriminator". — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **LADD:** the paper does not mention R1 or any gradient penalty (text search). The discriminator sees teacher features of re-noised latents at t̂ drawn from a logit-normal π(t; m=1, s=1) (Sec. 3, 4.1). — [LADD](https://arxiv.org/abs/2403.12015)
- **Hyper-SD:** "we have integrated a noise perturbation mechanism [8] to reinforce training stability" (Sec. 3.1). No R1 is mentioned. — [Hyper-SD](https://arxiv.org/abs/2404.13686)
- **SiDA:** no R1 or gradient penalty appears in the method. The discriminator sees noisy x_t ("real or fake at various noisy stages of the forward diffusion process", Sec. 3). — [SiDA](https://arxiv.org/abs/2410.14919)

### Inferences
- In this literature, instance noise from the forward diffusion process, spanning the full noise range, takes the place of R1/R2. ADD is the exception because it runs on clean pixels through DINOv2. Even ADD's γ = 1e-5 sits on ViT-feature inputs, whose scale is not comparable to a pixel-space γ.

### Gaps
- ADD's exact R1 normalisation (sum versus mean, ½ factor) and whether it is lazy are not stated. There is no official ADD code to check.
- I found no R2 or R1+R2 (R3GAN-style) use in any image-distillation work in scope.

---

## Q3. Discriminator architecture (feature network, heads, layers, multi-scale)

### Takeaway
There are two families. The first is a frozen feature network with small trainable heads on many layers: DINOv2 ViT-S in ADD, and the frozen teacher transformer in LADD and SANA-Sprint, using StyleGAN-T-style 1D-conv heads. The second is a trainable diffusion-UNet encoder with a single conv head on the bottleneck: the fake-score UNet in DMD2 and SiDA, and a copy of the SDXL encoder in SDXL-Lightning. All of them read deep, semantic layers. None uses shallow VGG layers.

### Cited Findings
- **DMD2:** "we attach a prediction head to the middle block output of the fake diffusion model. The prediction head consists of a stack of 4 × 4 convolutions with a stride of 2, group normalization, and SiLU activations. All feature maps are downsampled to 4 × 4 resolution, followed by a single convolutional layer with a kernel size and stride of 4 … then passed to a linear projection layer" (App. F.1). The design is "inspired by SDXL-Lightning". — [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **DMD2 code:**
  - ImageNet head: Conv4×4 s2 (768→768) → GN32 → SiLU → Conv4×4 s4 (768→768) → GN32 → SiLU → Conv1×1 (768→1), on the 8×8 EDM bottleneck (`edm_guidance.py` L47-57).
  - SD1.5 head: the same with 1280 channels (`sd_guidance.py` L124-133).
  - SDXL head: three Conv4×4 s2 layers (32→16→8→4) plus Conv4×4 s4 and Conv1×1, 1280 channels (`sd_guidance.py` L107-122).
  - The backbone is the fake-score UNet (`fake_unet.requires_grad_(True)`), trained jointly by the denoising loss and the GAN loss. Only the bottleneck is used ("we only use the bottleneck layer", `rep[-1]`). There is no multi-scale.
  - — [edm_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/edm/edm_guidance.py); [sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py)
- **DMD2 head sizes [derived from code]:** ImageNet ≈ 18.9M params (2 × 768·768·16). SD1.5 ≈ 52.4M (2 × 1280·1280·16). SDXL ≈ 104.9M (4 × 1280·1280·16). These are in addition to the trainable UNet encoder.
- **ADD:** "a frozen pretrained feature network F and a set of trainable lightweight discriminator heads Dϕ,k … applied on features Fk at different layers of the feature network". It follows "the proposed design and training procedure in [StyleGAN-T]". It conditions on the text embedding and on an image embedding (the CLS token of DINOv2 ViT-L) via projection. Table 1a (FID/CS): ViT-S DINOv1 21.5/0.312; **ViT-S DINOv2 20.6/0.319 (default)**; ViT-L DINOv2 24.0/0.302; ViT-L CLIP 23.3/0.308. Table 1b: conditioning on text and image is best (20.6/0.319) versus none (21.2/0.302). — [ADD](https://arxiv.org/abs/2311.17042)
- **StyleGAN-T-style head (code adapted in SANA):** `DiscHead` = `make_block(k=1)` followed by `ResidualBlock(make_block(k=9))`. Each block is SpectralConv1d (spectral norm, circular padding) → BatchNormLocal (virtual_bs = 8) → LeakyReLU(0.2). The output layer is SpectralConv1d to 1 channel, or a cmap_dim = 64 projection when conditional. The file is marked "Adapted from https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py" (`ladd_blocks.py`). That ADD uses exactly this head is [unverified]; ADD only says it follows StyleGAN-T. — [ladd_blocks.py](https://github.com/NVlabs/Sana/blob/main/diffusion/model/nets/ladd_blocks.py)
- **LADD:** "we renoise the generated latents … We then apply the teacher model to the noised latents, extracting the full token sequence after each attention block. On each token sequence, we apply independent discriminator heads. Additionally, each discriminator is conditioned on the noise level and pooled CLIP embeddings." The heads follow ADD/StyleGAN-T but use 2D instead of 1D convolutions, with tokens reshaped to their spatial layout (Sec. 3). No table ablates feature networks; the argument for generative over discriminative features is qualitative. — [LADD](https://arxiv.org/abs/2403.12015)
- **SANA-Sprint:** the discriminator is the frozen pretrained teacher (`self.transformer.requires_grad_(False)`; `disc.model.requires_grad_(False)`) with unconditional heads `DiscHead(hidden_size, 0, 0)` (`sana_ladd.py` L31-40; `train_scm_ladd.py` L1200-1205). The config sets `ladd_multi_scale: true` and `head_block_ids: [2, 8, 14, 19]` (4 heads for the 1.6B, 20-block model). The code default for multi-scale is blocks {2, 8, 14, 20, 27}. — [sana_ladd.py](https://github.com/NVlabs/Sana/blob/main/diffusion/model/nets/sana_ladd.py); [SANA-Sprint config](https://github.com/NVlabs/Sana/blob/main/configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml)
- **SDXL-Lightning:** "copy the encoder and mid-block of the pre-trained SDXL model as our discriminator backbone … concatenate the hidden features after the midblock in the channel dimension [for x_{t−ns} and x_t] … prediction head … 4 × 4 convolution with a stride of 2, group normalization with 32 groups, and SiLU … projected to a single value and clamped to [0, 1] with sigmoid". "We train the entire discriminator without freezing the backbone." The D is "re-initialize[d] … at each stage". It has a conditional form D(x_t, x_{t−ns}) and an unconditional form D′(x_{t−ns}) (Eq. 22-23). — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **SiDA:** "The discriminator shares the weight with the encoder modules of the fake score network." It "performs average pooling on the output of the last U-Net encoder block of fψ along the channel dimension and returns a 2D discriminator map". The loss is computed per spatial position, so there are no extra head parameters. — [SiDA](https://arxiv.org/abs/2410.14919)

### Inferences
- Heads on frozen backbones (ADD, LADD, SANA) are "lightweight" but sit on wide features (for example 2240-dim tokens for SANA 1.6B [unverified width]). Their parameter count is probably in the millions per head, not ~0.65M in total. I could not confirm exact head parameter counts for ADD/LADD/SANA.

### Gaps
- ADD's exact layer indices and number of heads are not stated in the paper. StyleGAN-T's own choice (which DINO layers) was not checked, since it is outside scope.
- LADD's head size and its noise-level conditioning mechanism are not specified numerically.

---

## Q4. Discriminator optimiser (lr, betas, D:G ratio; DMD2 dfake_gen_update_ratio)

### Takeaway
In every work the discriminator learning rate equals the generator learning rate, and both are tiny (5e-7 to 1e-5; SiDA EDM2-XS 5e-5), because the discriminator is a large pretrained backbone or sits on one. β1 = 0 is used by SDXL-Lightning (0, 0.99) and SiDA (0, 0.999). DMD2 uses AdamW (0.9, 0.999, wd 0.01), and SANA-Sprint uses CAME (0.9, 0.999, 0.9999). D:G is 1:1 in SANA-Sprint and SDXL-Lightning (alternating). In DMD2 it is 5:1 (ImageNet, SDXL) or 10:1 (SD1.5), because the discriminator shares the fake-score update.

### Cited Findings
- **DMD2:**
  - The guidance (fake-score + D head) optimiser is AdamW, `betas=(0.9, 0.999)`, `weight_decay=0.01` (`train_sd.py` L197-201; `train_edm.py` L97-101).
  - lr = `--guidance_lr`, which equals `--generator_lr` in every script: 2e-6 for ImageNet scratch; 5e-7 for the ImageNet resume, the SD1.5 GAN stage and SDXL.
  - `--dfake_gen_update_ratio` is 5 for ImageNet, 10 for SD1.5 and 5 for SDXL. The generator steps only when `step % dfake_gen_update_ratio == 0`; the guidance network (fake score + GAN head) steps every iteration (`train_sd.py` L330, L367-404).
  - Grad clip `max_grad_norm` = 10 for both networks. Batch: ImageNet 40/GPU × 7 GPUs = 280; SD1.5 32/GPU × 64; SDXL 2/GPU × 64 GPUs.
  - The paper says: "The number of fake diffusion model update per generator update is set to 5" (F.2), "updated 10 times per generator update" (F.3, SD1.5 stage 1), and "updated 5 times" (F.4).
  - — [train_sd.py](https://github.com/tianweiy/DMD2/blob/main/main/train_sd.py); [DMD2 scripts](https://github.com/tianweiy/DMD2/tree/main/experiments); [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **DMD2 TTUR ablation:** 1 fake update per generator update "suffers from training instability". 5 "stabilizes training and is more effective than using a larger number" (App. C, Fig. 9-10). This ablation concerns the fake score; the GAN head rides along. — [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **SANA-Sprint:**
  - `optimizer_D`: CAMEWrapper, lr 2.0e-6, betas [0.9, 0.999, 0.9999], eps [1e-30, 1e-16], weight_decay 0. These are the same as the generator optimiser.
  - `gradient_clip: 0.1`. The training loop alternates phase "G" and phase "D" one step each (`train_scm_ladd.py` L288, L602-609, L756-757).
  - Paper: lr 2e-6, global batch 512, 20,000 iterations, 32 A100s (App. F.1).
  - — [SANA-Sprint config](https://github.com/NVlabs/Sana/blob/main/configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml); [train_scm_ladd.py](https://github.com/NVlabs/Sana/blob/main/train_scripts/train_scm_ladd.py); [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- **SDXL-Lightning:** "learning rates 1e-6 with LoRA and 5e-7 without LoRA for both the student and the discriminator networks. The Adam optimizer uses β1 = 0, β2 = 0.99 following prior works without weight decay." Batch is 512 on 64 A100s. D and student are trained "in alternating steps" (Sec. 3.2, 3.6). — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **Hyper-SD:** "512 batch size and learning rate 1e−6" for the TSCD stages. No separate D optimiser is reported. — [Hyper-SD](https://arxiv.org/abs/2404.13686)
- **SiDA:** the appendix hyperparameter tables list "Learning rate of (ψ, θ)" as 1e-5 / 4e-6 / 1e-5 / 5e-6 across EDM settings and 5e-5 for EDM2. Adam β1 = 0, β2 = 0.999, eps 1e-8 or 1e-6. The same lr is used for the fake-score/D (ψ) and the generator (θ). — [SiDA](https://arxiv.org/abs/2410.14919)
- **ADD / LADD:** no optimiser, lr, betas or D:G ratio is reported. ADD's ablations use batch 128 for 4,000 iterations (Table 1 caption); LADD trains for 10k iterations. — [ADD](https://arxiv.org/abs/2311.17042); [LADD](https://arxiv.org/abs/2403.12015)

### Inferences
- None of these works trains a randomly initialised small head at a GAN-from-scratch lr such as 2e-4. Even SANA-Sprint's randomly initialised heads use 2e-6 with a 0.1 grad clip.

### Gaps
- ADD and LADD give no optimiser settings, and no code is released.

---

## Q5. GAN warm-up / delay / ramp; whether GAN is on from step 0

### Takeaway
No work uses an explicit ramp on the GAN weight. Two strategies appear instead. DMD2 delays the GAN to a second stage in its best SD1.5 and extended-ImageNet runs, but also has a from-step-0 ImageNet run and from-step-0 SDXL runs. LADD warms up the student noise-level distribution, which is not a GAN-weight ramp. DMD2 also has a generic 500-step LR warm-up on both networks.

### Cited Findings
- **DMD2, ImageNet standard:** GAN is on from step 0 (scratch script: `--gan_classifier --gen_cls_loss_weight 3e-3`, 200K iterations). ImageNet extended: "we first pretrain the model without GAN loss for 400K iterations. We then resume from the best checkpoint …, enable the GAN loss with a weight of 3 × 10−3, reduce the learning rate to 5 × 10−7, and continue training for an additional 150K iterations" (F.2). — [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **DMD2, SD1.5:** "In the first stage, we disable the GAN loss" (40K iterations, lr 1e-5). "In the second stage, we enable the GAN loss with a weight of 10−3, reduce the learning rate to 5 × 10−7, and continue training for an additional 5K iterations" (F.3). The stage-1 script has no GAN flags. — [DMD2 paper](https://arxiv.org/abs/2405.14867); [SD1.5 stage-1 script](https://github.com/tianweiy/DMD2/blob/main/experiments/sdv1.5/laion6.25_sd_baseline_8node_guidance1.75_lr1e-5_seed10_dfake10_from_scratch.sh)
- **DMD2, SDXL:** GAN is on from step 0 of DMD training. The 1-step model is initialised from a short regression pretraining "using a small set of 10K pairs" (F.4; `--generator_ckpt_path …ode_pretraining…`). The 4-step model starts from scratch (the SDXL weights). — [DMD2 paper](https://arxiv.org/abs/2405.14867); [SDXL 1-step script](https://github.com/tianweiy/DMD2/blob/main/experiments/sdxl/sdxl_cond399_8node_lr5e-7_1step_diffusion1000_gan5e-3_guidance8_noinit_noode.sh)
- **DMD2 LR warm-up:** `constant_with_warmup` with `--warmup_step` default 500 for both the generator and the guidance optimisers (`train_sd.py` L206-215, L633; `train_edm.py` L112-122, L469). No script overrides it. — [train_sd.py](https://github.com/tianweiy/DMD2/blob/main/main/train_sd.py)
- **LADD:** "At higher resolutions (> 512² pixels), an initial warm-up phase is crucial for training stability; thus, we start with lower noise levels (initial probability distribution p = [0, 0, 0.5, 0.5]). After 500 iterations, the focus shifts towards full noise (p = [0.7, 0.1, 0.1, 0.1])", over student timesteps t ∈ [1, 0.75, 0.5, 0.25] (Sec. 5). — [LADD](https://arxiv.org/abs/2403.12015)
- **SANA-Sprint:** GAN is on from step 0 of distillation (Alg. 2). There is a "tangent warmup" r = min(1, Iters/H) with `tangent_warmup_steps: 4000`, but it applies to the sCM term, not the GAN. The config also has `lr_schedule: constant` with `num_warmup_steps: 5000`; whether `constant` honours the warm-up was not checked. — [SANA-Sprint](https://arxiv.org/abs/2503.09641); [SANA-Sprint config](https://github.com/NVlabs/Sana/blob/main/configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml)
- **SDXL-Lightning:** the first stage (128→32) uses MSE only. Adversarial loss starts at 32→8 and continues through 8→4→2→1. Each stage first trains the conditional D, then the unconditional D. The D is re-initialised every stage. Discriminator noise-level weighting starts at 1:1:1:1 and moves to 5:1:1:1 "after the model is trained stable" (Sec. 3.6, 3.7.2). — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **Hyper-SD:** the adversarial weight is "dynamically increase[d]" across segment stages 8→4→2→1. This is a stage-wise rather than a per-step ramp, and no numbers are given. — [Hyper-SD](https://arxiv.org/abs/2404.13686)

### Inferences
- In DMD2, the GAN term is effectively ramped only by the shared 500-step LR warm-up. Its best SD1.5 and ImageNet numbers come from enabling GAN late, at a reduced lr (5e-7).

### Gaps
- No work reports a per-step cosine or linear ramp of the GAN weight.

---

## Q6. Loss type

### Takeaway
DMD2, SDXL-Lightning and SiDA use the non-saturating (logistic) loss. ADD and SANA-Sprint use hinge; LADD probably does too [unverified]. None of the works in scope uses a relativistic loss.

### Cited Findings
- **DMD2:** generator `F.softplus(-logit_fake).mean()`; D `softplus(logit_fake) + softplus(-logit_real)` ("standard non-saturating GAN objective", Sec. 4.3; `sd_guidance.py` L323, L392; `edm_guidance.py` L199, L210). — [DMD2 paper](https://arxiv.org/abs/2405.14867); [sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py)
- **ADD:** "Following [57, 59], we use the hinge loss as the adversarial objective". Generator −Σ_k D_k (Eq. 2-3). — [ADD](https://arxiv.org/abs/2311.17042)
- **SANA-Sprint:** "Following LADD, we use a hinge loss" (Sec. 3.3, Eq. 11-12). Code: `discriminator_loss: "hinge"`. D = `0.5*(mean(relu(1−real)) + mean(relu(1+fake)))`; G = `−mean(pred_fake)`. The code default is "cross entropy" (`config.py` L310). — [SANA-Sprint](https://arxiv.org/abs/2503.09641); [train_scm_ladd.py](https://github.com/NVlabs/Sana/blob/main/train_scripts/train_scm_ladd.py)
- **LADD:** the paper does not state the loss type. SANA-Sprint's statement "Following LADD, we use a hinge loss" is the secondary evidence. [unverified from LADD itself] — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- **SDXL-Lightning:** "We use non-saturated adversarial loss and train the discriminator and the student model in alternating steps" (Sec. 3.2). — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **Hyper-SD:** Eq. 6-7 write G = −E[D(fake)] and D = E[D(fake)] − E[D(x0)] (WGAN-like), but the text says it uses the adversarial loss "as proposed in sdxl-lightning". This is internally inconsistent, and the actual loss is unverified. — [Hyper-SD](https://arxiv.org/abs/2404.13686)
- **SiDA:** log-loss per spatial position of a 2D D map (Eq. 7, 10). — [SiDA](https://arxiv.org/abs/2410.14919)

### Inferences
- An RpGAN (relativistic pairing) loss has no precedent in this image-distillation set.

### Gaps
- The LADD loss type is not in the LADD paper.

---

## Q7. Latent vs pixel space; gradients through VAE decoder; crop vs full image; resolution

### Takeaway
Every method after ADD moved the discriminator into latent space to avoid decoding (LADD, SANA-Sprint, SDXL-Lightning, DMD2 for SD and SDXL). Only ADD discriminates decoded pixels, at 512 px (518 for DINOv2), and LADD names that decoding as ADD's main scaling limitation. No work uses random crops for the discriminator. All of them discriminate the full image or latent, at most downsampled.

### Cited Findings
- **ADD:** "All experiments are conducted at a standardized resolution of 512x512 pixels; outputs from models generating higher resolutions are down-sampled to this size" (Sec. 4). The method is formulated in pixel space, and the distillation loss is also computed in pixel space "as this yields more stable gradients when distilling latent diffusion model" (Sec. 3). — [ADD](https://arxiv.org/abs/2311.17042)
- **LADD on ADD:** "when distilling latent diffusion models, ADD needs to decode to RGB space, as the discriminator has not been trained in latent space, which significantly hinders high-resolution training > 512² pixels". ADD is limited to "518 × 518 pixels" (Sec. 1). Fig. 2 shows ADD "requiring expensive decoding from latent space to pixel space". — [LADD](https://arxiv.org/abs/2403.12015)
- **LADD:** "we operate exclusively on latents … Generative features eliminate the need for decoding to image space, thereby saving memory". Supports multi-aspect, megapixel training (Sec. 3). — [LADD](https://arxiv.org/abs/2403.12015)
- **SANA-Sprint:** latent space (DC-AE f32c32, `scale_factor 0.41407`). Real inputs are pre-encoded VAE latents (`load_vae_feat: true`). Training is 1024 px multi-aspect (`multi_scale: true`). D input `noised_predicted_x0 / sigma_data` (`train_scm_ladd.py` L571). — [SANA-Sprint config](https://github.com/NVlabs/Sana/blob/main/configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml)
- **DMD2:** SD/SDXL D operates on latents ("we are operating on the VAE latent space", `sd_guidance.py` L146). Real data are precomputed VAE latents (`--real_image_path …sd_vae_latents_laion_500k_lmdb/`, `…sdxl_vae_latents_laion_500k_lmdb/`) at 64×64 (SD1.5, 512 px) and 128×128 (SDXL, 1024 px) latents. ImageNet uses the full 64×64 RGB in pixel space (EDM). There are 500K LAION-Aesthetic 5.5+ real images of at least 1024×1024 (F.3-F.4). — [sd_guidance.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py); [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **SDXL-Lightning:** the backbone "directly operates in the latent space, supports noised input at all timesteps, and supports text condition" (Sec. 3.3). It argues against DINOv2-style backbones, which must "decode … to the pixel space" and are limited in resolution (Sec. 2.5). — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **SiDA:** EDM pixel models (CIFAR-10, ImageNet-64 etc.) are discriminated in pixel space. EDM2 (ImageNet-512) is discriminated in the EDM2 latent space, through the fake-score encoder. — [SiDA](https://arxiv.org/abs/2410.14919)

### Inferences
- Backpropagating a pixel-space D through the VAE decoder into the generator is the ADD design. LADD, SDXL-Lightning and SANA-Sprint all explicitly moved away from it, on memory and resolution grounds rather than quality grounds. I found no precedent for crop-based pixel discrimination in these works.

### Gaps
- ADD does not state explicitly that gradients flow through the decoder. This is implied by the pixel-space discriminator plus the latent student (LADD's description).

---

## Q8. Reported instability and fixes

### Takeaway
The reported instabilities are almost all about the discriminator's input noise level or the update ratio, not the GAN weight.

### Cited Findings
- **DMD2:** dropping the regression loss causes instability that is fixed by 5 fake-score updates per generator update (TTUR, App. C). A pure GAN (no DM term) "struggles with training stability" (Sec. 5.3). SDXL 1-step block-noise artifacts are fixed by conditioning timestep 399 and a short regression pre-init (F.4). — [DMD2 paper](https://arxiv.org/abs/2405.14867)
- **SDXL-Lightning:**
  - Passing x̂0 at t = 0 to the UNet-encoder discriminator "leads to images with bad shapes and even divergence". Fix: noise both predictions to t* ∈ {10, 250, 500, 750}.
  - Training the student on {250, 500, 750, 1000} "improves stability".
  - Moving the 1-step model to x0-prediction fixes noise artifacts.
  - The unconditional-D finetune fixes "Janus" artifacts (Sec. 3.4, 3.7).
  - — [SDXL-Lightning](https://arxiv.org/abs/2402.13929)
- **LADD:** the noise-level warm-up at >512² is "crucial for training stability". Biasing D noise toward low t loses global coherence, while m = 2, s = 2 loses detail; m = 1, s = 1 is chosen (Sec. 4.1, 5). — [LADD](https://arxiv.org/abs/2403.12015)
- **SANA-Sprint:**
  - LADD alone is unstable (Table 3).
  - The D noise distribution (P_mean, P_std) = (−0.6, 1.0) was chosen for "stable training dynamics" (App. F.2; config `logit_mean_discriminator: -0.6`, `logit_std_discriminator: 1.0`).
  - The generator's GAN timesteps use max-time weighting: p = 0.5 at t = π/2 (`largest_timestep_prob: 0.5`; Table 6: 0% FID 9.44, 50% 8.32, 70% 8.11; 50% chosen on qualitative grounds).
  - NaN/Inf gradient-norm iterations are skipped in code (`train_scm_ladd.py` L599, L753).
  - — [SANA-Sprint](https://arxiv.org/abs/2503.09641); [train_scm_ladd.py](https://github.com/NVlabs/Sana/blob/main/train_scripts/train_scm_ladd.py)
- **ADD:** R1 is "particularly beneficial" above 128² px (Sec. 3.2). — [ADD](https://arxiv.org/abs/2311.17042)
- **Hyper-SD:** "noise perturbation mechanism [8] to reinforce training stability" (Sec. 3.1). — [Hyper-SD](https://arxiv.org/abs/2404.13686)

### Inferences
- The consistent fix across UNet- and DiT-feature discriminators is to control the noise level the discriminator sees. Methods with frozen or trainable diffusion backbones treat that noise level as the main GAN hyperparameter.

### Gaps
- No work reports gradient-norm explosions specific to the GAN head, or a fix based on the GAN weight.

---

## Comparison to our setup (precedent per parameter)

### Takeaway
Our design mixes ADD-style elements (a pixel-space D through the decoder, a frozen feature net with trainable heads) with GAN-from-scratch optimiser settings (RpGAN, R1+R2 γ = 100, Adam 2e-4 (0, 0.9)). Those settings have no precedent in image diffusion distillation. The closest precedents differ in three ways: they noise the discriminator's inputs with diffusion noise, they use deep semantic features, and they train D at the generator's small lr.

### Cited Findings
| Parameter | Ours | Precedent found |
|---|---|---|
| G GAN weight vs DMD | 0.1 : 1 | DMD2: 3e-3 (ImageNet), 1e-3 (SD1.5), 5e-3 (SDXL, code only) vs DMD 1, with the DMD loss a per-element mean and the GAN loss a per-sample mean. SANA-Sprint: 0.5 vs sCM 1 (1.0 and 0.1 both slightly worse). ADD: 1 vs distill 2.5. SiDA: 0.01·C·W·H vs SiD 100. — [DMD2](https://arxiv.org/abs/2405.14867); [SANA-Sprint](https://arxiv.org/abs/2503.09641); [ADD](https://arxiv.org/abs/2311.17042); [SiDA](https://arxiv.org/abs/2410.14919) |
| Gradient-norm ratio | (not stated) | No work reports one. DMD2 code has commented-out |grad| printing. — [DMD2 code](https://github.com/tianweiy/DMD2/blob/main/main/sd_guidance.py) |
| Loss | RpGAN | NS (DMD2, SDXL-Lightning, SiDA); hinge (ADD, SANA-Sprint, LADD per SANA). No relativistic loss. |
| D regulariser | R1+R2, γ = 100, summed (R3GAN) | ADD: R1 γ = 1e-5 on head inputs (feature space). SANA code: optional head-input R1 1e-5, off in the release. DMD2, SDXL-Lightning ("without … R1"), LADD, SiDA: none, using diffusion-noise instance noise instead. No R2 anywhere. — [ADD](https://arxiv.org/abs/2311.17042); [SDXL-Lightning](https://arxiv.org/abs/2402.13929) |
| Feature net | Frozen VGG relu1_2/relu2_2, 3 scales | Frozen DINOv2 ViT-S multi-layer (ADD; Table 1a best). Frozen teacher DiT, every block (LADD) or blocks [2, 8, 14, 19] (SANA). Trainable UNet encoder bottleneck (DMD2, SDXL-Lightning, SiDA). None uses shallow or low-level layers. |
| Head size | ~0.65M total | DMD2 heads ≈ 18.9M / 52.4M / 104.9M [derived] plus a trainable backbone. SANA/ADD use StyleGAN-T 1D-conv heads on wide tokens (size not reported). |
| D optimiser | Adam 2e-4, (0, 0.9) | D lr = G lr everywhere: 2e-6 (DMD2 ImageNet, SANA), 5e-7 to 1e-6 (DMD2 SD/SDXL, SDXL-Lightning), 4e-6 to 5e-5 (SiDA). β1 = 0: SDXL-Lightning (0, 0.99), SiDA (0, 0.999). DMD2 AdamW (0.9, 0.999, wd 0.01). SANA CAME (0.9, 0.999, 0.9999), grad clip 0.1. |
| D:G updates | 1:1 | SANA-Sprint 1:1, SDXL-Lightning alternating (1:1). DMD2 5:1 (ImageNet, SDXL) and 10:1 (SD1.5), since the D head is updated with the fake score. |
| Space | Pixel, 240×416 crop, gradients through the VAE decoder | Only ADD is pixel space (full 512² downsampled, gradients through the decoder implied). LADD, SANA-Sprint, SDXL-Lightning, DMD2 (SD/SDXL) are latent, full latent. No crop precedent. |
| Schedule | Cosine 0→1 over 100 steps | No per-step GAN-weight ramp anywhere. DMD2: 500-step LR warm-up on both nets. DMD2 SD1.5 and extended ImageNet enable GAN only after DMD-only pretraining (40K / 400K iterations), at reduced lr. DMD2 ImageNet standard and SDXL: GAN from step 0. LADD: 500-iteration noise-level warm-up. SDXL-Lightning: stage-wise. |
| D input noise | (none stated) | Used by every latent method: DMD2 t ~ U[0, 1000); SDXL-Lightning t* ∈ {10, 250, 500, 750}; LADD logit-normal (1, 1); SANA logit-normal (−0.6, 1.0). |

### Inferences
- Our 0.1 weight is nominally 20-100x DMD2's, but DMD2's DMD loss is averaged over C·H·W elements, so the nominal gap may run the other way. Only a measured |∇GAN|/|∇DMD| at the generator output can place us relative to DMD2. DMD2's code was set up to print exactly this ratio.
- γ = 100 (summed) on a pixel-space D is far stronger regularisation than anything in this literature, which uses either no penalty or γ = 1e-5 on feature inputs. The reference point for it is R3GAN-style GAN-from-scratch training, not distillation.
- An lr of 2e-4 for D is 100-400x the D learning rates used here. Those works train large or pretrained discriminators, though; a tiny randomly initialised head on frozen VGG is closer to the ADD/StyleGAN-T setting, whose lr is unreported.

### Gaps
- ADD and LADD do not disclose optimiser settings, and their head sizes are unknown. The ADD/StyleGAN-T head learning rate would be the most relevant precedent for a small head on a frozen feature network, and it is unavailable from the ADD paper.
