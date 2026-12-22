# Diffusion distillation and adversarial post-training works that use a frozen DINO / DINOv2 discriminator (image and video, 2024–2026)

Scope: few-step / one-step diffusion distillation and adversarial post-training that use a DINO-family feature network as the discriminator backbone (frozen backbone, trainable heads). ADD/SDXL-Turbo and StyleGAN-T are excluded because they are covered elsewhere. Retrieved 2026-12-13. Each paper was read as full text from its arXiv PDF (pdftotext). Official code was read through raw.githubusercontent.com where a repository exists.

Marking convention:
- **VERIFIED** means an exact quote from the paper (with section, table or appendix) or from code (file and line).
- **UNVERIFIED** means the item was not stated in the paper or code I read, or I inferred it.
- Code line numbers refer to the `main` branch on the retrieval date.

---

## Q1. Which works actually use a DINO(v2) discriminator, and which candidates do not?

### Takeaway
I verified 12 works that use a frozen DINO-family discriminator, and one more that trains DINOv2-S itself as the discriminator.

**Core distillation and adversarial post-training works (image and video):**
- **MCM** (video, NeurIPS 2024): DINOv2 ViT-S/14.
- **OSV** (video I2V): DINOv2, fed upsampled latents.
- **SenseFlow** (image, ICLR 2026): DINOv2 ViT-L/14 + CLIP text.
- **Radian** (causal video, 2026): DINOv2-S/14.
- **Single-Trajectory Distillation, STD** (image + video stylization): DINOv2.
- **EVE / Factorized Diffusion Distillation** (video editing): DINOv2.
- **AddSR** (super-resolution, SR): StyleGAN-T DINO-v1 ViT-S/16 discriminator, conditioned on DINOv2 CLS features.
- **OPAD** (one-step personalization): DINOv1 + DINOv2 + CLIP discriminators.
- **Adversarial Training for Pixel Diffusion** (adversarial post-training, 2026): DINOv2 ViT-B/14.
- **ROAD** (pure-adversarial one-step distillation, 2026): DINOv3 ViT-B/16.

**Adjacent restoration and tokenizer works:**
- PixRestore (DINOv2-S/B/L by model size).
- Accelerating Diffusion Decoders (DINO patch D, variant not stated).
- SPGSR (DINOv2-S, but no teacher, so not distillation).
- OS-DiffVSR trains DINOv2-S itself as a contrastive discriminator, so the backbone is not frozen.

**Used DINO only as a rejected or ablated alternative:** PCM and ADM.

**Do not use DINO:** SDXL-Lightning, LADD/SD3-Turbo, SANA-Sprint, DMD2, Diffusion2GAN, YOSO, NitroFusion, AnimateDiff-Lightning, SF-V, MagicDistillation, Seaweed-APT/APT2, AccVideo, Flash Diffusion, Flash-DMD, Hyper-SD, and most SR works. Several of these explicitly argue against DINOv2: SDXL-Lightning, LADD, YOSO, TAD-SR and PCM.

### Cited Findings

**Verified DINO users (details in Q2):**
- MCM: "the discriminator first extracts features using a pre-trained, frozen DINOv2 … Features are extracted from layers 2, 5, 8, and 11 … we use the ViT-S/14 variant" (App. C.1) — [MCM arXiv 2406.06890](https://arxiv.org/abs/2406.06890). VERIFIED. Code loads `torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")` — [mcm main.py L499-501](https://github.com/yhZhai/mcm/blob/main/main.py). VERIFIED.
- OSV: "For the discriminator, we adopt the same structure as StyleGAN-T [22], utilizing DINOv2 [19]. We freeze the pretrained weight of DINOv2 and add trainable temporal discriminator heads and spatial discriminator heads" (Sec. 4) — [OSV arXiv 2409.11367](https://arxiv.org/abs/2409.11367). VERIFIED.
- SenseFlow: "the discriminator integrates pretrained vision (DINOv2) and language (CLIP) encoders … processed by a frozen DINOv2 vision transformer to extract multi-level semantic features" (App. B.2) — [SenseFlow arXiv 2506.00523](https://arxiv.org/abs/2506.00523). VERIFIED. Code: `dino_name = 'vit_large_patch14_dinov2.lvd142m'` — [trainer_sdxl_senseflow.py L387](https://github.com/XingtongGe/SenseFlow/blob/main/senseflow/trainer/trainer_sdxl_senseflow.py). VERIFIED.
- Radian: "Our default instantiation uses a frozen DINOv2-S/14 encoder as its adversarial feature backbone" (Sec. 3.4) — [Radian arXiv 2609.40037](https://arxiv.org/abs/2609.40037). VERIFIED. A "Radian" work **does exist** (arXiv 2609.40037, "Enhancing Autoregressive Video Generation via Representation Adversarial Distillation", project page rslinfy.github.io/Radian-Project-Page). I found no code repository linked in the paper.
- STD: "we implement an asymmetric adversarial loss using DINO-v2"; "Employing a DINO-v2 discriminator when performing video distillation offers greater memory efficiency" (Sec. 4.3) — [STD arXiv 2412.18945](https://arxiv.org/abs/2412.18945). VERIFIED.
- EVE (Factorized Diffusion Distillation, Meta): "we utilize DINO [26] as a frozen feature network and add trainable heads to it". Reference [26] is the DINOv2 paper (Oquab et al.) (Sec. 3.3) — [EVE arXiv 2403.09334](https://arxiv.org/abs/2403.09334). VERIFIED.
- AddSR: "As for the discriminator, we follow StyleGAN-T … conditioned on c_img extracted from x_LR by DINOv2" (Sec. 3.1) — [AddSR arXiv 2404.01717](https://arxiv.org/abs/2404.01717). In code the discriminator backbone is DINO **v1**: `timm.create_model('vit_small_patch16_224_dino', …)` — [AddSR ADD/models/discriminator.py L114](https://github.com/NJU-PCALab/AddSR/blob/main/ADD/models/discriminator.py). The conditioning features come from DINOv2 ViT-S/14: `dinov2_vits14_pretrain.pth`, `ProjectedDiscriminator(c_dim=384)` — [train_addsr.py L1108-1113](https://github.com/NJU-PCALab/AddSR/blob/main/train_addsr.py). VERIFIED.
- OPAD: "We employ K = 3 discriminators, each using a different pretrained backbone—DINOv1, DINOv2, and CLIP—as feature extractors. Each backbone is followed by a two-layer trainable projection head … while the feature extractors remain frozen" (Sec. 3.3.2) — [OPAD arXiv 2510.20512](https://arxiv.org/abs/2510.20512). VERIFIED.
- Adversarial Training for Pixel Diffusion (Adobe/UCSD): "DINOv2 (our main choice) taps patch tokens from blocks {2, 5, 8, 11} of a frozen DINOv2 ViT-B/14" (App.). The paper "performs no distillation, and does not reduce the number of sampling steps"; it is adversarial post-training of a 25-step pixel model — [arXiv 2609.38170](https://arxiv.org/abs/2609.38170). VERIFIED.
- ROAD: "Across the paper, DINOv3 ViT-B is chosen as the backbone for feature extraction unless otherwise specified" (Sec. 4) — [ROAD arXiv 2610.39539](https://arxiv.org/abs/2610.39539). It uses DINOv3, not v2. VERIFIED.
- PixRestore (PolyU, restoration): "we add a DINO-based adversarial objective. Reusing the same frozen encoder and layers, a lightweight multi-layer discriminator D distinguishes the restored features … with an independent head per layer" (Sec. 3.3). DINOv2-S/B/L by model size — [PixRestore arXiv 2608.16793](https://arxiv.org/abs/2608.16793). VERIFIED.
- Accelerating Diffusion Decoders (tokenizer decoder distilled to 1 step): "an adversarial signal from a DINO-based patch-level discriminator Dϕ. This discriminator extracts hierarchical ViT features and processes them using spectral and residual convolutions" (Sec. 4) — [arXiv 2603.19570](https://arxiv.org/abs/2603.19570). VERIFIED. DINO version and size are UNVERIFIED.
- SPGSR: "We use a token-wise MLP discriminator head at each selected frozen DINO layer"; "DINOv2-S uses 448 × 448 inputs and zero-based layers {1, 2, 4, 6, 8, 10}" — [SPGSR arXiv 2611.34418](https://arxiv.org/abs/2611.34418). VERIFIED. Out of strict scope: "requires no separate SR teacher", so it is not distillation.
- OS-DiffVSR (one-step VSR): "We use SGD optimizer to synchronously train the DINOv2-S discriminator … warm up 500 iterations to reach the learning rate of 5e-4". The loss is a patch-token contrastive loss with temperature τ = 100 (Sec. 3.3, 4.1) — [OS-DiffVSR arXiv 2509.16507](https://arxiv.org/abs/2509.16507). VERIFIED. **The DINOv2 backbone is trained, not frozen**, and there is no head (Fθ "is our discriminator DINOv2").

**DINO tried and rejected:**
- PCM: "We apply DINO [4] as the pixel-based backbone … resize the generated image into the resolution that DINO trained with (e.g., 224 × 224) … When applying this backbone design with high-dimensional image generation with Stable-Diffusion XL, we observe unsatisfactory results." The final model uses the teacher U-Net (App. VI.4.1) — [PCM arXiv 2405.18407](https://arxiv.org/abs/2405.18407). VERIFIED.
- ADM/DMDX: the final pixel-space discriminator is "initialized from the vision encoder of SAM". DINOv2 appears only as ablation "A2: DINOv2 as pixel-space" (Sec. 4.2, Tab. 4) — [ADM arXiv 2507.18569](https://arxiv.org/abs/2507.18569). VERIFIED.

**Candidates verified NOT to use DINO, and what they use instead:**
- SDXL-Lightning uses the diffusion U-Net encoder as the discriminator backbone. It argues against DINOv2: "using an off-the-shelf vision encoder means it must operate in the pixel space instead of the latent space, which significantly increases computation, memory consumption" (Sec. 2.5) — [SDXL-Lightning arXiv 2402.13929](https://arxiv.org/abs/2402.13929). VERIFIED.
- LADD/SD3-Turbo uses teacher (generative) features. ADD's "fixed and pretrained DINOv2 network restricts the discriminator's training resolution to 518 × 518 pixels … ADD needs to decode to RGB space" (Sec. 1) — [LADD arXiv 2403.12015](https://arxiv.org/abs/2403.12015). VERIFIED.
- SANA-Sprint: "multiple discriminator heads on the teacher model" (LADD-style) — [SANA-Sprint arXiv 2503.09641](https://arxiv.org/abs/2503.09641). VERIFIED.
- DMD2 uses the fake-score network (per the prior notes in this folder, file `image_distillation_gan.md`). The DMD2 paper text contains no "DINO" except prompts — [DMD2 arXiv 2405.14867](https://arxiv.org/abs/2405.14867). VERIFIED (absence).
- YOSO uses "half UNet for the discriminator followed by a simple predict head". It criticises ADD's DINOv2 discriminator, which "moves the training from latent space to pixel space … requires … expensive R1 regularization" — [YOSO arXiv 2403.12931](https://arxiv.org/abs/2403.12931). VERIFIED.
- Diffusion2GAN uses a "multi-scale conditional diffusion discriminator" — [arXiv 2405.05967](https://arxiv.org/abs/2405.05967). VERIFIED.
- NitroFusion: "we utilize the teacher's UNet encoder and mid-block as a frozen discriminator backbone" (Sec. 3.2) — [arXiv 2412.02030](https://arxiv.org/abs/2412.02030). VERIFIED.
- AnimateDiff-Lightning uses the AnimateDiff U-Net encoder and mid-block, with the whole discriminator trained (prior notes, `video_distillation_gan.md`). The paper contains 0 "DINO" hits — [arXiv 2403.12706](https://arxiv.org/abs/2403.12706). VERIFIED (absence).
- SF-V uses the frozen SVD U-Net encoder with spatial and temporal heads (0 DINO hits) — [arXiv 2406.04324](https://arxiv.org/abs/2406.04324). VERIFIED.
- MagicDistillation: "we incorporate a DiT-based discriminator" — [arXiv 2503.13319](https://arxiv.org/abs/2503.13319). VERIFIED.
- Seaweed-APT: "ours are transformer models with 8B parameters". APT2/AAPT uses a "Discriminator Transformer" initialised from the diffusion model (0 DINO hits) — [APT 2501.08316](https://arxiv.org/abs/2501.08316); [AAPT 2506.09350](https://arxiv.org/abs/2506.09350). VERIFIED.
- AccVideo uses "a noise-aware feature extractor and m timestep-aware projection heads" built from diffusion features — [arXiv 2503.19462](https://arxiv.org/abs/2503.19462). VERIFIED.
- T2V-Turbo, FlashVideo (2502.05179), VideoScene (2504.01956), TCD (2402.19159) and SwiftBrush v2 use no GAN discriminator, or only use DINO as an evaluation metric. SwiftBrush v2: "we opt not to utilize SD Turbo's adversarial training" — [T2V-Turbo](https://arxiv.org/abs/2405.18750); [FlashVideo](https://arxiv.org/abs/2502.05179); [VideoScene](https://arxiv.org/abs/2504.01956); [TCD](https://arxiv.org/abs/2402.19159); [SwiftBrush v2](https://arxiv.org/abs/2408.14176). VERIFIED.
- Flash Diffusion: "we also apply the discriminator directly within the latent space … samples are first passed through the frozen teacher model, followed by the trainable discriminator" — [arXiv 2406.02347](https://arxiv.org/abs/2406.02347). VERIFIED.
- Flash-DMD: "the discriminator in our model is constructed upon the frozen vision encoder of the Segment Anything Model (SAM)" — [arXiv 2511.20549](https://arxiv.org/abs/2511.20549). VERIFIED.
- Hyper-SD writes an adversarial loss (Eq. 7) but never names the discriminator backbone (2 "discriminator" mentions, 0 "DINO") — [arXiv 2404.13686](https://arxiv.org/abs/2404.13686). The backbone is UNVERIFIED.
- SR/restoration works:
  - TAD-SR uses a latent "time-aware discriminator that leverages diffusion priors" and criticises "training the DINOv2 discriminator in pixel space, which is both costly and complex" — [arXiv 2408.07476](https://arxiv.org/abs/2408.07476).
  - AdcSR uses a "LoRA-finetuned SD UNet (ADC-discriminator)" — [2411.13383](https://arxiv.org/abs/2411.13383).
  - D3SR uses a diffusion discriminator: "extracts the UNet Mid-block outputs" — [2410.04224](https://arxiv.org/abs/2410.04224).
  - OSDFace: "The setting of the discriminator is followed by D3SR" — [2411.17163](https://arxiv.org/abs/2411.17163).
  - SeedVR2 uses an APT-style discriminator "initialized by the pretrained diffusion network" — [2506.05301](https://arxiv.org/abs/2506.05301).
  - OSEDiff uses VSD with no GAN (0 DINO hits) — [2406.08177](https://arxiv.org/abs/2406.08177).
  - DriftSR uses DINOv2/DINOv3 inside a *drifting loss*, not a discriminator — [2610.04819](https://arxiv.org/abs/2610.04819).
  - All VERIFIED.
- Other non-DINO works:
  - SnapGen-V: "The discriminator employs the encoder of the UNet as its backbone, which remains frozen" — [2412.10494](https://arxiv.org/abs/2412.10494).
  - SnapGen: the discriminator is "partially initialized" from the teacher — [2412.09619](https://arxiv.org/abs/2412.09619).
  - Align Your Flow: "we use the StyleGAN2 discriminator … RpGAN … R1 and R2 regularization … β = 0.1" — [2506.14603](https://arxiv.org/abs/2506.14603).
  - NitroFusion2/TSAD uses heads on MMDiT text-token states; DINOv2 is mentioned only for ADD — [2611.05648](https://arxiv.org/abs/2611.05648).
  - VERIFIED.
- UACD (few-step video): the discriminator runs on *teacher transformer* features. DINOv2 ViT-B/14 is used only as a frozen *alignment target* for the discriminator's features, "Lalign = −E[cos(Proj(D(hreal)), fvis(y))]", with λalign = 1 and λadv = 0.5 (Sec. 3, 4) — [UACD arXiv 2609.39132](https://arxiv.org/abs/2609.39132). VERIFIED. **This is not a DINO-backbone discriminator.**

### Inferences
- In 2024–2025 the large-scale text-to-image (T2I) and text-to-video (T2V) distillation stacks moved away from DINO discriminators. They moved to latent and teacher-feature discriminators (LADD, SANA-Sprint, Lightning, DMD2, APT, NitroFusion). The stated reasons are pixel decoding cost, the fixed 518/224 input resolution, and that DINO cannot see noisy inputs.
- DINO discriminators survive where pixel-space realism matters more than cost:
  - sparse-frame video (MCM, Radian, STD);
  - real-data quality transfer (MCM uses a high-quality image set as "real");
  - human-preference-oriented image distillation (SenseFlow);
  - restoration and SR;
  - recent "representation GAN" papers (Radian, Pixel-Diffusion adversarial training, ROAD).

### Gaps
- I did not find official code for OSV, Radian, STD, EVE, OPAD or PixRestore. Their head-level details rest on the paper text only.
- The Hyper-SD discriminator backbone is not stated in the paper. I did not check its code.

---

## Q2. Exactly how each DINO-discriminator work trains it

### Takeaway
The dominant recipe is a StyleGAN-T/ADD projected discriminator:
- frozen DINO(v2) ViT;
- 4 hooked blocks (often plus the patch embedding);
- per-level spectral-norm 1D-conv heads with BatchNormLocal and LeakyReLU 0.2;
- hinge loss;
- DiffAugment (color, translation, cutout);
- area resize to the ViT resolution;
- no gradient penalty, or a tiny feature-space one (MCM code uses a WGAN-GP-style penalty with λ = 1e-5).

D learning rates are usually 10× the generator's: MCM and STD 5e-5 vs 5e-6; Radian 3e-5 vs 2e-6 in Stage II. SenseFlow uses the same lr for both (1e-6). Video works apply D per frame to 2 (MCM) or 8 (Radian) sparsely sampled frames. Adversarial weights range from 0.02 (AddSR) through 0.1 (OSV), 0.1/0.5/2.0 (SenseFlow by teacher) and 1 (MCM, Radian) to 2.5·λ inside EVE's weighting.

### Cited Findings

#### MCM — Motion Consistency Model (video LCM + DINOv2 image D; NeurIPS 2024)
- **Loss (paper):** "L^G_adv = −E[1/l Σ_i Dψ(v̂^{θ,s}_{0,i})]", "L^D_adv = E[max(0, 1 + 1/l Σ_i Dψ(v̂…))] + E_mi[max(0, 1 − Dψ(mi))]". That is hinge D and −D G. "We omit the gradient penalty term [18, 48] for conciseness" (Sec. 3.2, Eq. 4–5) — [MCM](https://arxiv.org/abs/2406.06890). VERIFIED.
- **Loss (released code):** both release scripts use `--disc_loss_type wgan` — [scripts/animatediff_distillation.sh L42](https://github.com/yhZhai/mcm/blob/main/scripts/animatediff_distillation.sh). The "wgan" branch computes `torch.max(-1, -d_real)` and `torch.max(-1, d_fake)` — [main.py L1681-1687](https://github.com/yhZhai/mcm/blob/main/main.py). VERIFIED. This equals hinge minus a constant, since max(−1, −d) = relu(1−d) − 1, so the gradients are identical to hinge. The generator uses `-disc_pred_gen.mean()` (L1581-1582). The equivalence is my INFERENCE.
- **Gradient penalty (code):** `--disc_lambda_r1 1e-5` in both scripts (L45). The implementation is **not R1**:
  - It interpolates real and fake images with random α.
  - It takes gradients w.r.t. the DINO *features* of the interpolation.
  - It computes `grad_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()` (WGAN-GP form, L1736).
  - The code comments: "not sure if this is the correct way to calculate the gradient penalty".
  - An adaptive rule multiplies λ by 5 if GP ≥ 100, checked at most every 500 steps (L1737-1742).
  - VERIFIED.
- **D steps per G step:** 1:1, with D updated inside the same loop iteration after the student (main.py L1603-1752). VERIFIED.
- **lr / optimizer:**
  - Paper: "learning rates for the diffusion model and discriminator are set to 5e−6 and 5e−5, respectively, with batch size 128, Adam optimizer … 30k training steps" (Sec. 4). VERIFIED.
  - Code: disc betas default (0.9, 0.999) (args.py `--disc_adam_beta1/2`), with the same weight decay as the generator (`adam_weight_decay`; scripts set 0.0) and 8-bit Adam (`--use_8bit_adam`).
  - With `--scale_lr` the disc lr is multiplied by `total_batch_size * disc_tsn_num_frames / 128` (main.py L389-393).
  - VERIFIED.
- **DINO variant / layers / head:**
  - ViT-S/14, layers 2, 5, 8, 11 (App. C.1); code default `--disc_dino_hooks [2, 5, 8, 11]`.
  - Heads: StyleGAN-T `DiscHead` = SpectralConv1d k=1 + residual block k=9, with BatchNormLocal (models/discriminator_handcraft.py L76-116).
  - Text conditioning uses "CLIP-ViT-g-14 text encoder" embeddings (App. C.1).
  - VERIFIED.
- **Input / resize / augmentation:** `preprocess_dino_input(diffaug=True, resize=224, p_crop=0.5)`. The pipeline is DiffAugment "color,translation,cutout", then a random 224 crop with p = 0.5 if the image is larger, then area interpolate to 224, then ImageNet normalisation (models/discriminator_handcraft.py L209-235). VERIFIED.
- **Video handling:**
  - "we apply the adversarial loss only to a set of sparsely sampled frames … randomly sample l frames" (Sec. 3.2).
  - Code `--disc_tsn_num_frames 2` (scripts L48). That is 2 frames per 16-frame video, decoded through the VAE, and the D is per frame.
  - "Real" data may be WebVid frames or a separate high-quality image set (LAION etc., `--disc_gt_data`).
  - VERIFIED.
- **Adversarial weight:** "λadv = 1 and λreal = 0.5" (Sec. 4); code `--disc_loss_weight 1`. VERIFIED.
- **Instability:** the adaptive GP multiplier exists in code. The paper does not discuss D saturation; its main conflict is "conflicting frame learning objectives" between the video-distillation and image-D objectives (Sec. 1). VERIFIED.
- **Combined backbone:** CLIP text conditioning only. VERIFIED.

#### OSV — One Step is Enough for High-Quality Image to Video Generation (SVD, 2024)
- **Loss:** hinge. "L^d = ReLU(1 − Dψ(x0)) + ReLU(1 + Dψ(fθ(xtn, tn)))". The generator uses "λLGP ∗ ReLU(1 − Dψ(fθ(xtn, tn))) + d(x0, fθ(…))", which is hinge-style on the generator side too, not −D. Stage 2 uses "ReLU(1 − Dψ(fθ−(xϕtn, tn))) + ReLU(1 + Dψ(fθ(xtn+m, tn+m)))", with *teacher-generated* data as real (Eq. 6–7, 9–10) — [OSV](https://arxiv.org/abs/2409.11367). VERIFIED.
- **Gradient penalty / spectral norm:** not stated. UNVERIFIED. "Same structure as StyleGAN-T" would imply spectral-norm heads; that is an INFERENCE.
- **D steps per G step, D lr, betas:** not stated separately. "the learning rate at 5e-6 … All stages use the Adam optimizer" (Sec. 5). D lr is UNVERIFIED.
- **DINO variant:** "DINOv2", size not stated (UNVERIFIED). The heads are "trainable temporal discriminator heads … composed of 1D convolution blocks. The spatial discriminators are composed of 2D convolution blocks" (Sec. 4). VERIFIED.
- **Input:**
  - The VAE decoder is **replaced**. "we directly feed the upsampled video latent into the discriminator whose backbone is pretrained on the real image/video space (DINOv2)".
  - The upsampler is "First, we increase the number of channels of the latent space features, and then upsample … using the PixelShuffle operation. We set r = 4" (Sec. 1; App. D).
  - Videos have "14 frames" (App. C); resolution is 1024×768 in stage 1, and 576×320 then 1024×768 in stage 2 (Sec. 5).
  - VERIFIED.
  - Whether the upsampler is trainable: UNVERIFIED.
- **Adversarial weight:** "λLGP and λACD are set to 0.1. In the Huber Loss, we set c = 0.001" (App. C). VERIFIED.
- **Instability:**
  - "full-parameter training tends to result in the generation of static images", so the first stage uses LoRA for a short run.
  - "The second training stage addresses GANs training instability in the later training phase" (Sec. 1, 4).
  - VERIFIED.
- **Ablation:** a VAE decoder in front of DINOv2 gives FVD 232.25 vs 171.15 without it (Tab. 2e). See Q3.

#### SenseFlow (SDXL / SD3.5-Large / FLUX.1-dev, ICLR 2026) — official code
- **Loss:**
  - Hinge D: "Ld = E[max(0, 1 − D(X, c, r))] + E[max(0, 1 + D(X̂0, c, r))]".
  - Generator: "Lg = −ω(t)·E[D(X̂0, c, r)] = −α_t²·E[D(…)]" with ω(t) = (1 − σt)² (Sec. 3.4, Eq. 14–15).
  - VERIFIED.
  - Code: `GANLoss(gan_type="hinge")` (trainer_sdxl_senseflow.py L400-405). The time weight is applied to **both** G and D losses (`l_d_real * timew`, `l_d_fake * timew`, L857-866). For SDXL it is `sqrt_alphas_cumprod ** 1` (L785-791), not α² as the paper says. SD3.5-L uses `sigmas_timew ** 2` (sd35 trainer L813-819) and FLUX uses `(1 - sigmas) ** 2` (flux trainer L914). VERIFIED. This SDXL paper–code mismatch is a discrepancy to note.
- **Gradient penalty:** none found in the trainer. Heads use spectral norm, via `SpectralNorm.apply` in `SpectralConv1d/2d` ([vfmgan.py](https://github.com/XingtongGe/SenseFlow/blob/main/senseflow/models/vfmgan.py)). VERIFIED (absence of R1 in the trainer I read).
- **D steps per G step:** the generator is updated every 5 iterations, and the fake-score model and D every iteration. `self.GD = 5` (L682); "We set the default TTUR … ratio to 5" (App. B.1). VERIFIED.
- **Optimizer:**
  - "AdamW … β1 = 0.9 and β2 = 0.999. The learning rate is set to 1e−6 for the distillation of SDXL and SD 3.5 Large, and 1e−5 for FLUX.1 dev" (App. B.1).
  - In code D uses AdamW over `self.net_d.module.heads.parameters()` only (L494-499) with the same scheduler as G: lr 1e-6 for SDXL/SD3.5; FLUX warms from 5e-6 to 1e-5 over 500 steps (configs). Weight decay is 0.
  - D gradients are clipped at 1.0 (L869-871).
  - VERIFIED.
- **DINO variant / layers / head:**
  - Default ViT-L/14 DINOv2 (`vit_large_patch14_dinov2.lvd142m`) with hooks `[2, 5, 8, 10, 14, 19, 23]`. With the patch hook (`hook_patch=True` default), that makes 8 heads.
  - Settings: `dis_conv2d=True`, `downsample=3` (trainer L387-395).
  - The 2D head `DiscHeadPlus_2d` is SpectralConv2d k1, then three stride-2 SpectralConv2d with residual 3×3 blocks, BatchNormLocal (virtual_bs = 8) and LeakyReLU(0.2) (vfmgan.py L244-337).
  - Output: `(out * (cmap + refmap)).sum(1) / sqrt(64)`. cmap is a projection of the CLIP text embedding. refmap is the same head structure applied to DINO features of a **reference real image** (L299-337).
  - Paper: "the text prompt is encoded by a CLIP (ViT-L/14) text encoder … r = fVFM(xref) is obtained using the same DINOv2 backbone" (App. B.2).
  - VERIFIED.
- **Input resolution:** `fix_res_dino = False`, `crop_plan = 'none'` (L389-390). The DINO input is therefore *not* resized to 224/518; the ViT pos-embeds are dynamically resized (`_resize_pos_embed`, vfmgan_utils.py L74-101). VERIFIED. The effective input size (presumably the decoded 1024 px image) is UNVERIFIED, because I did not trace the decode size.
- **Augmentation:** "differentiable data augmentation (including color jitter, translation, and cutout)" (App. B.2); code `DiffAugment(x, policy='color,translation,cutout')` (vfmgan.py L437). The reference image is not augmented. VERIFIED.
- **Adversarial weight:** "λG … is set to 0.5, 0.1, and 2.0 for SDXL, SD 3.5 Large, and FLUX.1 dev" (App. B.10); code `gan_weight` is 0.5, 0.1 and 2.0 respectively. VERIFIED.
- **Gradient path:** the generator's adversarial loss decodes latents to pixels with gradients (`differentiable_decode_first_stage`, L776). VERIFIED.
- **Instability / fixes:**
  - The adversarial term is weighted by signal power "To avoid overpowering the DMD signal under high noise" (Sec. 3.4).
  - "Plain DMD2 collapses to all-black samples; adding VFM recovers basic structure" on SD3.5-L (Fig. 13).
  - The VFM D "raises FID-T", which they attribute to a quality–diversity trade-off (Sec. 4).
  - VERIFIED.
- **Combined backbone:** DINOv2 visual features + CLIP ViT-L/14 text. VERIFIED.

#### Radian (causal Wan2.1-1.3B, Self-Forcing / Causal-Forcing init; 2026)
- **Loss:**
  - Dense hinge: "LD = E⟨(1 − dreal)+⟩ + E⟨(1 + dfake)+⟩, LΦ_adv = −E⟨dfake⟩". "Levels receive equal weight when their token counts match; otherwise, the reduction is token-weighted. The discriminator is unconditional" (App. A.6, Eq. 17–18; Sec. 3.3 Eq. 11).
  - "the logistic objective may be replaced by hinge" (Sec. 2).
  - VERIFIED.
- **Gradient penalty:** none mentioned. Spectral norm is used: "spectrally normalized Conv1d layers" (App. A.6). VERIFIED (absence of GP in text).
- **D steps per G step:** "Training follows a five-iteration update cycle: the generator is updated once every five outer iterations, while fake-score and discriminator updates occupy the intervening iterations" (App. A.5). VERIFIED.
- **Optimizer (Tab. 7):**
  - D: AdamW, (β1, β2) = (0, 0.95), weight decay 0, Stage II lr 3×10⁻⁵, Stage III lr 3×10⁻⁶, grad clip 10.
  - Generator: AdamW (0, 0.999), wd 0.01, 2×10⁻⁶ then 5×10⁻⁷.
  - Fake-score: 4×10⁻⁷.
  - Frame-wise recipe: "the discriminator and fake-score learning rates are 3 × 10−6 and 4 × 10−7".
  - VERIFIED.
- **DINO variant / layers / head:**
  - DINOv2-S/14. "The default discriminator uses transformer blocks {6, 8, 10, 11} together with the patch-input feature after positional embedding. At each level, the CLS readout is broadcast-added to the patch tokens."
  - Each head: "spectrally normalized Conv1d layers, local normalization, LeakyReLU with slope 0.2, and a residual kernel-9 block with circular padding and scaling 1/√2. A final kernel-1 layer predicts dense logits … Local normalization uses virtual groups of eight" (App. A.6).
  - VERIFIED.
- **Input / resize / augmentation:** "DINOv2-S/14 uses area resizing to 518 × 518 and ImageNet normalization, producing a 37 × 37 patch grid. With probability 0.5, a square crop of side 64, 128, or 192 pixels is applied before resizing. Real and generated inputs share the same augmentation distribution" (App. A.6). VERIFIED.
- **Video handling:**
  - "The image branch samples eight of the 21 latent positions uniformly without replacement … Selected one-latent decoding chunks"; the centre RGB frame of each decoded neighbourhood is used.
  - "Generated rollouts are decoded without gradients during discriminator updates, while generator updates retain gradients only through latent neighborhoods."
  - "Checkpointed frozen-encoder and VAE forwards retain input gradients during generator updates" (Sec. 3.3; App. A.5–A.6).
  - The D is per frame, 8 frames per video, and the GAN branch batch is 8 videos.
  - VERIFIED.
- **Adversarial weight:** "λDMD = λadv = 1" in Stage III (App. A.5, Eq. 16). VERIFIED.
- **Instability / fixes:**
  - Stage II warms up the D for 200 iterations with the generator-side adversarial gradient gated off: "A tunable sanity gate blocks adversarial gradients from affecting the generator during this period, preventing an uninitialized discriminator from destabilizing generator training" (Sec. 3.2). Frame-wise: "500 DMD-only iterations followed by 100 iterations of discriminator calibration" (App. A.5).
  - "DINOv3-S produces larger gradients … although its aggressive updates are harder to stabilize"; "identical discriminator learning rates and adversarial weights do not imply equal supervision strength and require separate calibration" (Sec. 4.3).
  - VERIFIED.
- **GAN–DMD gradient relation:** in a VideoMAE-based auxiliary run, the "GAN–DMD gradient cosine similarity of −0.0234 ± 0.0534 … median adversarial-to-DMD gradient-norm ratio is 0.8381" (App. A.6). VERIFIED.
- **Combined backbone:** the default is DINOv2 alone. The ablation "DINOv2 + VideoMAE" adds "a final-layer video branch … spatial pooling … 768 → 512 projection, and temporal convolutions", with "Separate heads and optimizers" (App. A.6). VERIFIED.

#### STD — Single Trajectory Distillation (SDXL and AnimateDiff-SDXL/Hotshot-XL stylization, 2024)
- **Loss:**
  - Asymmetric hinge. "L^G_adv := −E[1/l Σ_i Dψ(F(x̂^{ϕ,θ}_{s,i}))]".
  - "L^D_adv := E[max(0, 1 + 1/l Σ_i Dψ(F(x̂…)))] + E[max(0, 1 − Dψ(F(x_{r,i})))], r ∈ [0, s]". Here "F represents the DINO-v2 model" and "xr refers to the sample obtained by adding noise to x0 for r steps": the "real" input is a *noised* ground truth at a smaller timestep (Sec. 4.3, Eq. 17–18).
  - VERIFIED.
- **Gradient penalty / spectral norm / D steps:** not stated. UNVERIFIED.
- **Optimizer:** "The learning rate for the diffusion model is set to 5 × 10−6, the learning rate for the discriminator is set to 5 × 10−5, and the batch size is 128. These settings are consistent with MCM … We use the Adam optimizer and train for 12k steps" (Sec. 5.1). VERIFIED.
- **Video:** "we follow the MCM approach by randomly sampling l frames" (Sec. 4.3). VERIFIED. The value of l is UNVERIFIED.
- **Adversarial weight:** "L = L_STD + λadv L^G_adv". Increasing λadv "enhances image contrast and saturation" (Sec. 4.3; Fig. 6). VERIFIED. The default λadv value was not found (UNVERIFIED).
- **DINO size / layers / resolution:** not stated. UNVERIFIED.

#### EVE — Video Editing via Factorized Diffusion Distillation (Meta Emu, ECCV 2024)
- **Loss:** "We further follow ADD and employ the hinge loss". Two discriminators: De (edit, frame-level, conditioned on input frame, instruction and output frame) and Dv (video + caption). The "real" samples are *teacher-generated* (x′ψ, x′ρ "generated from random noise by applying the image editing and video generation teachers"). Note that the printed generator loss is "−E[max(0, 1 + D(x′0))]" (Sec. 3.2). VERIFIED.
- **Architecture:** "similar to [ADD] … DINO [=DINOv2] as a frozen feature network and add trainable heads … To add conditioning to the input image for De, we use an image projection in addition to the text and noisy image projection, and combine the conditions with an additional attention layer. To support video conditioning for Dv, we add a single temporal attention layer over the projected features of DINO, applied per pixel" (Sec. 3.3). VERIFIED.
- **Weights:** "L_G = α(L_G-Edit + λ L_SDS-Edit) + β(L_G-Video + λ L_SDS-Video) … we set both α and β to 0.5. Following [ADD], we set λ to 2.5". The SDS term carries λ = 2.5 relative to adversarial weight 1 (Sec. 3.2). VERIFIED.
- **Schedule:** "1500 iterations with a batch size of 64 and a fixed learning rate of 1e-5 … For the first 1000 iterations we train only with the SDS losses, and in the subsequent 500 iterations we add the adversarial losses. We train on 8 frame video clips with a resolution of 512 × 512" (Sec. 4). VERIFIED. The separate D lr, GP, D:G ratio and DINO size are UNVERIFIED.

#### AddSR (SR, ADD-style; code verified)
- **Loss (code):** hinge, `relu(1 - pred_real)` and `relu(1 + pred_fake)`; generator `-mean(pred_fake)` ([train_addsr.py L1468-1490](https://github.com/NJU-PCALab/AddSR/blob/main/train_addsr.py)). VERIFIED.
- **R1:** the code has a head-input R1 branch, but `r1_lamda = 0` (L1458), so it is off. VERIFIED.
- **Backbone:**
  - DINO v1 ViT-S/16 (`vit_small_patch16_224_dino`, weights `dino_deitsmall16_pretrain.pth`), frozen via `.eval().requires_grad_(False)`, hooks [2, 5, 8, 11] + patch.
  - Area-resized to 224.
  - StyleGAN-T DiscHead with SpectralConv1d and BatchNormLocal ([discriminator.py L108-130](https://github.com/NJU-PCALab/AddSR/blob/main/ADD/models/discriminator.py)).
  - Conditioning: the DINOv2 ViT-S/14 CLS token of the LR image, input bilinear-resized to 518 (`c_dim=384`; train L1108-1113, L1448).
  - VERIFIED.
- **Augmentation:** `DiffAugment(x, policy='translation,cutout')` (no color), plus a random 224 crop with p = 0.5 when larger (discriminator.py L158-166). VERIFIED.
- **Optimizer:** D uses AdamW with the same lr as G (default `--learning_rate 2e-5`, optionally scaled by batch), betas (0.9, 0.999), wd 1e-2. The update is 1:1, with D updated before G each step (train L1114-1120, L1447-1510). VERIFIED.
- **Adversarial weight:** "λ is the balance weight, empirically set to 0.02" (Sec. 3.1); code `+ 0.02*gan_loss` (L1504). VERIFIED.

#### OPAD — One-step personalization (SD-Turbo student, 2025)
- **Loss:** non-saturating BCE. "L^G_GAN = Σ_k λk·E[−log Dk(x0^st)]", "L^D_GAN = −Σ_k [E log Dk(x0^r) + E log(1 − Dk(x0^st))]" (Sec. 3.3.2, Eq. 6–7) — [OPAD](https://arxiv.org/abs/2510.20512). VERIFIED.
- **Backbones / heads:** frozen DINOv1, DINOv2 and CLIP, each with "a two-layer trainable projection head". VERIFIED.
- **Weights / optimizer:** "λms = 0.1, while all other weights are set to 1.0 … learning rate of 2 × 10−5 and a batch size of 2 … single NVIDIA A40" (Sec. 4). VERIFIED. GP, D:G ratio, resolution and DINO sizes are UNVERIFIED.

#### Adversarial Training for Pixel Diffusion (DeCo / PixelGen; adversarial post-training, not step distillation; 2026)
- **Loss:** "Hinge GAN: LG = λ E[−D(x̂0)] and LD = ½ E[relu(1 − D(x))] + ½ E[relu(1 + D(x̂0))], with GAN weight λ = 0.1, applied at non-high-noise timesteps t ≥ 0.35" (the main DINOv2-text configuration uses t ≥ 0.53) (App.) — [arXiv 2609.38170](https://arxiv.org/abs/2609.38170). VERIFIED.
- **GP:** none stated. The heads use GroupNorm, not spectral norm (see below). VERIFIED (absence).
- **D:G ratio:** "One generator and one discriminator update per step (1:1), giving a global batch of 512". VERIFIED.
- **Optimizer:** "Generator: AdamW, lr 10−5, betas (0.9, 0.999), weight decay 0. Discriminator: AdamW, lr 2 × 10−4, betas (0.0, 0.99), gradient clip 1.0 (a two-time-scale update; a 10× larger generator lr collapses training)". VERIFIED.
- **Backbone / head:**
  - Frozen DINOv2 ViT-B/14, "blocks {2, 5, 8, 11}".
  - Head: "1×1 conv (768→512), GroupNorm (32 groups), LeakyReLU(0.2), 1×1 conv (512→1) — that emits a per-patch real/fake logit".
  - "the image is fed at its native resolution rounded down to a multiple of 14 (512 → 504), not bilinearly resized to a fixed 224 crop".
  - The DINOv2-text variant uses StyleGAN-T projection conditioning with a pooled Qwen caption embedding: "D(x, y) = Duncond(x) + ⟨V(y), ϕ(x)⟩".
  - VERIFIED.
- **Augmentation:** "DiffAugment (color,translation,cutout) is applied to both real and fake images … and is differentiable". VERIFIED.
- **Combined:** the flow-matching loss is retained, plus "a REPA feature-alignment term (weight 0.5) that aligns denoiser features to DINOv2 layer 6 (distinct from the discriminator's blocks)". VERIFIED.

#### ROAD — pure-adversarial one-step distillation (SDXL, SD3.5-M; 2026; code released)
DINO-family, but v3.
- **Loss:** "LD = E[Σ ωi ζ(−Di(x, c))] + E[Σ ωi ζ(Di(Gθ(ϵ, c), c))], LG = E[Σ ωi ζ(−Di(Gθ(ϵ, c), c))] … ωi = 1/n and ζ is the softplus function. These are the logistic critic and non-saturating generator losses" (Sec. 2, Eq. 1) — [ROAD](https://arxiv.org/abs/2610.39539). VERIFIED.
- **GP:**
  - "Jacobian R1" penalises the full input–logit Jacobian, "R1J = γJ/2 E (1/n)‖J(x)‖²_F", estimated with one Rademacher probe and a lazy interval of 16.
  - γJ = 7.5×10⁻³ (SDXL) and 7.5×10⁻⁴ (SD3.5-M) (Sec. 3.3; App. E.3 Tab. 7); code config `regularization: type: jr1, gamma: 0.0075, lazy_interval: 16` ([configs/sdxl.yaml](https://github.com/Lixiaoou729/ROAD/blob/main/configs/sdxl.yaml)).
  - VERIFIED.
- **D:G ratio:** "the critic and student are updated at a 1:1 ratio" (App. E.3). VERIFIED.
- **Optimizer:** "G learning rate 5×10−7, D learning rate 5×10−6, AdamW, β=(0, 0.99), no weight decay". Grad clipping 10/10 (SDXL) and 1.0/10.0 (SD3.5-M) (Tab. 7). VERIFIED.
- **Backbone / head:**
  - Frozen DINOv3 ViT-B/16 with taps (2, 5, 8, 11) and Projected-GAN random CCM/CSM mixing re-drawn every 5k steps.
  - Heads are "Lipschitz-controlled ViT" blocks (spectral norm, cosine attention, residual scaling) with depths (4, 3, 2, 1) and token-level text cross-attention (Sec. 3; App. E.3).
  - Input: `F.interpolate(x, (224, 224), mode="bicubic", antialias=True)` after ImageNet normalisation ([road/critic/dinov3.py L74-77](https://github.com/Lixiaoou729/ROAD/blob/main/road/critic/dinov3.py)).
  - VERIFIED.
- **Instability:**
  - "a naive Transformer head collapses" (Tab. 1).
  - "a fixed random feature mixing leads to long-horizon degradation … generator–critic co-adaptation", fixed by periodic re-draws.
  - "neither augmentation [DiffAugment, ADA] materially alleviates late-stage" degradation (Sec. 4.3).
  - VERIFIED.

#### PixRestore (restoration; multi-step pixel flow, then single-step fine-tune)
- **Loss:** BCE per layer on frozen DINO tokens: "LD = 1/|L| Σ_l [ℓbce(Dl(F_l^{yhq}), 1) + ℓbce(Dl(F_l^{ŷhq}), 0)]", "Ladv = 1/|L| Σ ℓbce(Dl(F_l^{ŷhq}), 1)". "The generator and discriminator are updated alternately … all auxiliary weights are set to 0.5" (Sec. 3.3) — [PixRestore](https://arxiv.org/abs/2608.16793). VERIFIED.
- **Settings:** "AdamW with a learning rate of 1 × 10−4 and a batch size of 16 on 512 × 512 image crops … DINO features are extracted from six layers evenly distributed throughout the encoder". DINOv2-S/B/L for the S/B/L models (Sec. 4). VERIFIED. The D lr and GP are UNVERIFIED.

#### Accelerating Diffusion Decoders (tokenizer, one-step decoder distillation, 2026)
- **Loss:** NS-BCE, "Ladv = −log Dϕ(x̂θ^(S)); Ldisc = −log Dϕ(x0) − log(1 − Dϕ(x̂θ^(S)))".
- **D lr:** "lightweight discriminator is added in this stage and trained with a learning rate of 5 × 10−5". The generator uses AdamW 1e-4, (0.9, 0.95).
- ImageNet 256² (Sec. 4–5) — [arXiv 2603.19570](https://arxiv.org/abs/2603.19570). VERIFIED. λadv value and DINO variant are UNVERIFIED.

#### SPGSR / OS-DiffVSR (adjacent)
- SPGSR: BCE, "real/fake targets of 0.8/0"; heads use spectral normalization; D AdamW β=(0.9, 0.95), wd 0.01, clip 1; λadv = 0.1; DINOv2-S at 448×448 with layers {1, 2, 4, 6, 8, 10} (App.) — [SPGSR](https://arxiv.org/abs/2611.34418). VERIFIED.
- OS-DiffVSR: contrastive "adjacent frame adversarial training", "LD = −1/(PQ) Σ log [e^{⟨F_{i−1}, F_i⟩/τ} / (e^{⟨F_{i−1}, F̂_i⟩/τ} + e^{⟨F_{i−1}, F_i⟩/τ})]"; DINOv2-S trained with SGD at lr 5e-4 after 500 warm-up steps; τ = 100. "utilizing the patch token of DINOv2 … better performance than using the class token" (Sec. 3.3, 4) — [OS-DiffVSR](https://arxiv.org/abs/2509.16507). VERIFIED.

### Inferences
- **Loss.** Hinge on D is used by MCM, OSV, SenseFlow, Radian, STD, EVE, AddSR and Pixel-Diffusion. Logistic/NS losses appear in OPAD, ROAD, PixRestore and the decoder paper. No relativistic or least-squares DINO-discriminator loss was found.
- **Gradient penalty.**
  - Most DINO-discriminator works use **no** gradient penalty: SenseFlow, Radian, AddSR (off), and Pixel-Diffusion.
  - They rely instead on spectral-norm heads, DiffAugment and frozen features.
  - The exceptions are MCM's feature-space WGAN-GP-like term (λ = 1e-5, adaptive ×5) and ROAD's Jacobian R1 on a DINOv3 critic.
- **Learning-rate ratio.**
  - The D lr is 10× the G lr in MCM, STD (5e-5/5e-6) and Radian Stage II (3e-5/2e-6).
  - It is 20× in Pixel-Diffusion (2e-4/1e-5) and 10× in ROAD (5e-6/5e-7).
  - SenseFlow and AddSR use equal learning rates, with SenseFlow compensating through a 5:1 D:G update ratio.
  - β1 = 0 appears in Radian (0, 0.95), Pixel-Diffusion (0, 0.99) and ROAD (0, 0.99). MCM, SenseFlow and AddSR keep (0.9, 0.999).
- **Video handling.** Every video DINO-discriminator work applies DINO per frame on a few sampled, decoded frames: MCM 2 frames, Radian 8 of 21 latent positions, STD l frames. OSV is the exception: it skips decoding and feeds PixelShuffle-upsampled latents. Temporal modelling, when present, is a light extra head: OSV's 1D temporal heads, EVE's temporal attention, Radian's VideoMAE branch.

### Gaps
- OSV, STD, EVE, OPAD: GP, D:G ratio, D lr (OSV, EVE) and DINO size are not stated in the papers, and I found no code.
- STD's default λadv and frame count l were not found in the main text. The supplementary material may have them, but I did not access it.
- SenseFlow's effective DINO input resolution with `fix_res_dino=False` was not traced through the data pipeline.

---

## Q3. Works that explicitly compared DINO against other discriminator backbones (with numbers)

### Takeaway
Eight works ran explicit comparisons: Radian, SenseFlow, Pixel-Diffusion, ADM, ROAD, OSV, OPAD and PCM.
- Larger DINO is not better. Radian (S best on VBench), SenseFlow (B best on FID-T, L default) and ROAD (DINOv3 B > S, L) all find non-monotonic scaling, consistent with ADD.
- DINOv2 beat DINOv3, SigLIP2, V-JEPA, VideoMAE and a DiT-feature GAN on Radian's VBench Total.
- Frozen DINO/SigLIP discriminators beat from-scratch PatchGAN and StyleGAN discriminators on FID in Pixel-Diffusion.
- SAM beat DINOv2 in ADM, attributed to resolution (1024 vs 518).
- A latent DINO input beat a decoded-pixel DINO input in OSV.
- PCM found DINO at 224 px worse than a teacher-U-Net latent discriminator on SDXL (qualitative).

### Cited Findings
- **Radian Table 2** (Wan2.1-1.3B causal, 4-step; VBench Total / Dynamic / VideoAlign Total) — [Radian](https://arxiv.org/abs/2609.40037). VERIFIED.

  | Feature model | VBench Total | Dynamic | VA Total |
  |---|---|---|---|
  | DINOv2 | 0.8444 | 0.8056 | 0.8033 |
  | DINOv3 | 0.8401 | 0.7685 | 0.8006 |
  | SigLIP2 | 0.8391 | 0.6343 | 0.6226 |
  | V-JEPA 2.1 | 0.8360 | 0.5991 | 0.5892 |
  | VideoMAE | 0.8372 | 0.5213 | 0.5888 |
  | DINOv2+VideoMAE | 0.8434 | 0.6593 | 0.4485 |
  | DiT-GAN (Wan-14B features) | 0.8411 | 0.5954 | 0.4327 |

- **Radian Table 3** (DINOv2 size; VBench Total / VA Total): S 0.8444 / 0.8033; B 0.8322 / 0.8910; L 0.8301 / 0.3686; G 0.8387 / 0.3257 — [Radian](https://arxiv.org/abs/2609.40037). VERIFIED.
- **Radian Table 4** (DINOv2-S layer count; VBench Total / VA Total), with the patch head always included:
  - 1 layer {11}: 0.8182 / 0.6747
  - 2 layers {6, 11}: 0.8283 / 0.6586
  - 4 layers {6, 8, 10, 11}: 0.8444 / 0.8033
  - 8 layers {2, 4, 6–11}: 0.8381 / 0.7228
  - "the final block overemphasizes invariant semantics … early layers can overemphasize textures" — [Radian](https://arxiv.org/abs/2609.40037). VERIFIED.
- **SenseFlow Table 11** (DINOv2 size in the D, SDXL; FID-T / CLIP / HPSv2 / PickScore / ImageReward). "ViT-L as the default backbone" — [SenseFlow](https://arxiv.org/abs/2506.00523). VERIFIED.

  | Size | FID-T | CLIP | HPSv2 | PickScore | ImageReward |
  |---|---|---|---|---|---|
  | ViT-S | 17.26 | 0.3262 | 0.2983 | 23.12 | 0.9635 |
  | ViT-B | 16.58 | 0.3234 | 0.2991 | 23.07 | 0.9218 |
  | ViT-L | 17.53 | 0.3239 | 0.3003 | 23.15 | 0.9326 |

- **SenseFlow Table 2** (diffusion-feature D vs VFM D on SDXL; FID-T / HPSv2 / Pick / IR / AESv2): DMD2-SDXL 15.04 / 0.2964 / 22.98 / 0.9324 / 5.530 vs "DMD2 w VFM" 18.55 / 0.2995 / 23.00 / 0.9744 / 5.625 — [SenseFlow](https://arxiv.org/abs/2506.00523). VERIFIED.
- **Adversarial Training for Pixel Diffusion, Table 7** (DeCo; DPG / FID / pFID / MANIQA) — [arXiv 2609.38170](https://arxiv.org/abs/2609.38170). VERIFIED.

  | Discriminator | DPG | FID | pFID | MANIQA |
  |---|---|---|---|---|
  | no-GAN SFT | 81.6 | 33.27 | 27.91 | 0.636 |
  | PatchGAN (t≥0.20) | 81.9 | 32.51 | 26.44 | 0.666 |
  | StyleGAN | 82.1 | 32.93 | 26.73 | 0.603 |
  | DINOv2 (B/14) | 83.4 | 31.02 | 26.70 | 0.729 |
  | DINOv2-Large | 83.2 | 30.70 | 26.81 | 0.730 |
  | DINOv3 | 83.3 | 30.45 | 26.42 | 0.730 |
  | SigLIP | 83.2 | 30.17 | 25.50 | 0.721 |
  | DINOv2-text | 83.3 | 28.59 | 24.38 | 0.712 |

  "discriminators built on frozen pretrained backbones … tend to produce lower FID (28.6–31.0)" than from-scratch ones (32.5–33.5) (Sec. 5.3).
- **ADM Table 4** (SDXL one-step ADP stage; CLIP / Pick / HPSv2 / MPS): A2 "DINOv2 as pixel-space" 34.1836 / 21.8750 / 27.1039 / 10.2407 vs A5 (SAM pixel D, ADP only) 35.7723 / 22.0095 / 27.3499 / 10.6646. "Using SAM offers more imaging fidelity compared to the widely adopted DINOv2 … likely due to SAM's higher resolution of 1024px (compared to DINOv2's 518px)". In the appendix they "can clearly see the structural collapse of both the robot and the face" with DINOv2 (Sec. 5.3; App. C). The SAM and DINOv2 layers tapped are "3, 6, 9 and 12, yielding 4 discriminator heads"; the heads are 4×4 stride-2 conv + GroupNorm(32) + SiLU; D AdamW (0.0, 0.99) at lr 5e-6 (App. B.1, B.5) — [ADM](https://arxiv.org/abs/2507.18569). VERIFIED.
- **ROAD Table 4(b)** (one-step SDXL; FID / CLIP): PE-Spatial ViT-B 13.59 / 0.332; SigLIP2 ViT-B 13.37 / 0.334; DINOv3 ViT-S 15.14 / 0.328; DINOv3 ViT-B 12.08 / 0.335; DINOv3 ViT-L 16.33 / 0.325 — [ROAD](https://arxiv.org/abs/2610.39539). VERIFIED. ROAD also compares regularisers on the DINOv3 critic (Tab. 4c, FID / CLIP): pooled R1 12.08 / 0.335; "Feature R1" (penalty on frozen-feature taps, ADD-style) 13.65 / 0.327; "Approx. R1" (APT) 14.49 / 0.330; JR1 11.03 / 0.338. VERIFIED.
- **OSV Table 2e:** VAE decoder before the DINOv2 D gives FVD 232.25; no decoder (upsampled latent into DINOv2) gives 171.15. Table 2d: no adversarial training gives FVD 405.41; with adversarial training 171.15 — [OSV](https://arxiv.org/abs/2409.11367). VERIFIED.
- **OPAD Table 9** (CLIP-T / CLIP-I / DINO score): full 0.252 / 0.783 / 0.637; w/o all discriminators 0.200 / 0.566 / 0.105; w/o DINOv1 D 0.231 / 0.689 / 0.441; w/o DINOv2 D 0.246 / 0.736 / 0.534; w/o CLIP D 0.227 / 0.678 / 0.409 (App.) — [OPAD](https://arxiv.org/abs/2510.20512). VERIFIED. A search-engine summary had given different "full model" numbers (0.231 / 0.713 / 0.470). These are wrong; the table reads as above.
- **PCM Fig. 9** (qualitative): "Replacing latent discriminator with DINO causes detail loss." No numeric table for this comparison — [PCM](https://arxiv.org/abs/2405.18407). VERIFIED.
- **OS-DiffVSR:** patch tokens beat the CLS token for the DINOv2 discriminator (Sec. 4.3, text only in my extraction) — [OS-DiffVSR](https://arxiv.org/abs/2509.16507). VERIFIED (qualitative statement).
- **ADD** (excluded, covered elsewhere), Table 1a (FID / CLIP): ViT-S DINOv1 21.5 / 0.312; ViT-S DINOv2 20.6 / 0.319; ViT-L DINOv2 24.0 / 0.302; ViT-L CLIP 23.3 / 0.308. Several of the papers above cite this result (Radian, SenseFlow) — [ADD](https://arxiv.org/abs/2311.17042). VERIFIED (from the PDF downloaded for this task and prior notes).

### Inferences
- **Size.** Across ADD, Radian, SenseFlow and ROAD, the S or B backbone of a DINO family is never clearly beaten by L or G on the main fidelity metric. Radian and ADD favour S, ROAD favours B, and SenseFlow favours B on FID-T while defaulting to L for preference metrics.
- **Generative-feature discriminators.** Radian's DiT-feature and SenseFlow's DMD2 diffusion-feature discriminators give better or comparable distribution metrics (Semantic, FID-T) but worse perceptual/preference metrics than DINO. Radian reports DiT-GAN gradients are "strongly coupled with DMD" while DINO gradients are "approximately orthogonal".
- **Resolution.** The low DINO input resolution is the most repeated failure cause: PCM (224 on SDXL), ADM (518 vs SAM 1024) and LADD (518 limit). Pixel-Diffusion and SenseFlow avoid it by feeding native resolution with interpolated position embeddings. Radian uses 518 plus random small crops (64–192 px) that upsample local detail.

### Gaps
- No work reports a controlled DINOv2-vs-VGG (or other CNN) discriminator comparison inside diffusion distillation. Pixel-Diffusion's PatchGAN/StyleGAN rows are the closest from-scratch CNN controls.
- No head-to-head DINOv1 vs DINOv2 comparison on video was found.
- OPAD's ablation removes discriminators from an ensemble rather than swapping backbones.
