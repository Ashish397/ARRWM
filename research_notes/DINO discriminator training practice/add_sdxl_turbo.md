# ADD / SDXL-Turbo frozen-DINOv2 discriminator: training details + open-source re-implementations

Primary source read: the full arXiv LaTeX source of 2311.17042 (downloaded from `https://arxiv.org/e-print/2311.17042`; only v1 exists on arXiv, checked on the abs page 2026-12-13). Files read in full: `sec/3_method.tex` (Sec. 3), `sec/4_experiments.tex` (Sec. 4), `sec/X_suppl.tex` (supplementary A-D), `all_tables.tex` (Table 1 ablations, Table 2). Line numbers below refer to those `.tex` files. Paper: [ADD, arXiv 2311.17042](https://arxiv.org/abs/2311.17042) (PDF: https://arxiv.org/pdf/2311.17042).
Code read in full (cloned): autonomousvision/stylegan-t, MFaceTech/AIGC-SD-Acceleration (`add_turbo/`), NJU-PCALab/AddSR (`ADD/`, `train_addsr.py`), csslc/CCSR (`ADD/`, diffed only), leffff/adversarial-diffusion-distillation (README), thehydrowave/Adversarial-diffusion-distillation-pokemon (grep only).

**Headline: the ADD paper does NOT give the discriminator learning rate, optimizer, betas, weight decay, D:G step ratio, lazy-regularisation interval, augmentations, DINO tap layers, head design, or D input resolution.** For all of these it defers to StyleGAN-T: "For the discriminator, we follow the proposed design and training procedure in [StyleGAN-T] ... for details, we refer the reader to the original work." (Sec. 3.2, `3_method.tex` l.67). Stability AI released no ADD training code: a GitHub code search of `Stability-AI/generative-models` for "discriminator" gives 6 hits, all in the autoencoder loss code. "turbo" only hits `scripts/demo/turbo.py` (inference) and the README.

---

## Q1. Adversarial loss type for D and G

### Takeaway
Hinge loss for D, and for G the "non-saturating hinge" generator loss −E[D(fake)]. Both are summed over the K discriminator heads. VERIFIED.

### Cited Findings
- VERIFIED: "Following \cite{sauer2021projected,sauer2023stylegan}, we use the hinge loss~\cite{lim2017geometric} as the adversarial objective function." (Sec. 3.2, `3_method.tex` l.80) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, generator equation (Eq. 2, l.84-86): `L_adv^G(x̂_θ(x_s,s), φ) = − E_{s,ε,x0} [ Σ_k D_{φ,k}( F_k( x̂_θ(x_s,s) ) ) ]` — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, discriminator equation (Eq. 3, l.96-98): `L_adv^D = E_{x0}[ Σ_k max(0, 1 − D_{φ,k}(F_k(x0))) + γ R1(φ) ] + E_{x̂θ}[ Σ_k max(0, 1 + D_{φ,k}(F_k(x̂θ))) ]` — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, total generator objective (Eq. 1, l.55): `L = L_adv^G(x̂_θ(x_s,s), φ) + λ L_distill(x̂_θ(x_s,s), ψ)` — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED (StyleGAN-T reference code, which ADD says it follows): D fake term `loss_gen = (F.relu(torch.ones_like(gen_logits) + gen_logits)).mean() / batch_size` (`training/loss.py` l.98), D real term `loss_real = (F.relu(torch.ones_like(real_logits) - real_logits)).mean() / batch_size` (l.104), G term `loss_gen = (-gen_logits).mean() / batch_size` (l.118). Logits from all heads and all tokens are concatenated (`networks/discriminator.py` l.168-171), so in code the hinge is averaged over every token of every head, not summed per head. — [stylegan-t](https://github.com/autonomousvision/stylegan-t/blob/main/training/loss.py)

### Inferences
- The paper writes Σ_k over heads, and the StyleGAN-T code takes the mean over the concatenated per-token logits. The two differ only by a constant scale, but that scale interacts with γ and λ (see Q2, Q6). The paper does not say which reduction ADD used.

### Gaps
- Whether ADD-XL used per-token or per-image (pooled) logits is not stated.

---

## Q2. Gradient penalty (R1/R2, γ, applied to what), spectral norm

### Takeaway
R1 only (on real data), γ = 1e-5. It is computed on the input features of each discriminator head (the frozen ViT features), not on pixels. No R2 is mentioned. The paper does not mention spectral norm, but the StyleGAN-T head it follows puts spectral norm on every conv. R1 and γ: VERIFIED. Spectral norm in ADD: UNVERIFIED (inherited from the StyleGAN-T code).

### Cited Findings
- VERIFIED: "where $R1$ denotes the R1 gradient penalty~\cite{mescheder2018training}. Rather than computing the gradient penalty with respect to the pixel values, we compute it on the input of each discriminator head $\mathcal{D}_{\phi, k}$. We find that the $R1$ penalty is particularly beneficial when training at output resolutions larger than $128^2$ px." (Sec. 3.2, `3_method.tex` l.105-107) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: "Additionally, the R1 penalty strength $\gamma$ is set to $10^{-5}$." (Sec. 4, `4_experiments.tex` l.9) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: in Eq. 3 the γR1(φ) term sits inside the real-data expectation, written once (not inside Σ_k): `E_{x0}[ Σ_k max(0,1−D_k(F_k(x0))) + γ R1(φ) ]` (l.97). — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: per-head R1 is listed as a *new* ingredient relative to StyleGAN-T: "The main differences are extended training (...), the improved discriminator architecture proposed in Sec. 3.2, and R1 penalty applied at each discriminator head." (Supp. C, `X_suppl.tex` l.91) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: the public StyleGAN-T code has no R1 at all. A grep for r1/gamma in `training/loss.py` and `training/training_loop.py` finds nothing. — [stylegan-t](https://github.com/autonomousvision/stylegan-t)
- VERIFIED (StyleGAN-T head regularisation): every conv in the head is spectrally normalised: `SpectralNorm.apply(self, name='weight', n_power_iterations=1, dim=0, eps=1e-12)` (`networks/discriminator.py` l.32), used in `make_block` (l.66) and the final `cls` conv (l.92/94). — [stylegan-t](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py)

### Inferences
- The R1 convention (γ vs γ/2, sum vs mean over the token dimension, normalisation by the number of heads) is not given, so the effective strength of "1e-5" cannot be pinned down exactly. The very small γ fits a penalty on ViT token features of dimension (tokens × C), summed over many elements, rather than on pixels.
- R1 is on real samples only (it sits in the E_{x0} term). No R2 (fake-sample penalty) appears anywhere in the paper.

### Gaps
- Lazy regularisation interval: not mentioned in the paper. Its absence suggests R1 runs every step, but this is UNVERIFIED.
- Whether ADD kept spectral norm in the heads alongside R1 is not stated.

---

## Q3. D update frequency, lazy regularisation

### Takeaway
Not stated in the ADD paper. The StyleGAN-T code ADD follows does one G step and one D step per iteration (1:1). UNVERIFIED for ADD.

### Cited Findings
- VERIFIED (StyleGAN-T code): training phases are built with `phases += [dnnlib.EasyDict(name=name, module=module, opt=opt, interval=1)]` (`training/training_loop.py` l.331), i.e. G and D each update every iteration. — [stylegan-t](https://github.com/autonomousvision/stylegan-t/blob/main/training/training_loop.py)
- No sentence in `3_method.tex`, `4_experiments.tex`, `X_suppl.tex` or `all_tables.tex` mentions D steps per G step or a regularisation interval (full-text read). — [ADD](https://arxiv.org/abs/2311.17042)

### Gaps
- ADD's actual D:G ratio and any lazy R1 are unknown from primary sources.

---

## Q4. Learning rates, optimizer, betas, weight decay, batch size, iterations

### Takeaway
The paper gives no LR, optimizer, betas or weight decay for D or G. The only schedule numbers it gives: ablations ran 4000 iterations at batch 128, and the StyleGAN-T++ GAN baseline ran ~2M iterations at batch 2048. The batch size and iteration count of the final ADD-M/ADD-XL (SDXL-Turbo) runs are not given.

### Cited Findings
- VERIFIED: "The training length is 4000 iterations with a batch size of 128." (Table 1 caption, `all_tables.tex` l.145) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED (GAN baseline, not ADD): "extended training ($\sim$2M iterations with a batch size of 2048, which is comparable to GigaGAN's schedule)" (Supp. C, `X_suppl.tex` l.91) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED (StyleGAN-T code defaults, which ADD points to "for details"): `c.G_opt_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', betas=[0, 0.99], eps=1e-8, lr=0.002)` and the same for D (`train.py` l.111-112). These are for a from-scratch StyleGAN generator, not a pretrained UNet student. — [stylegan-t](https://github.com/autonomousvision/stylegan-t/blob/main/train.py)
- A grep of the whole ADD LaTeX source for "learning rate|lr|adam|optimi|batch|iteration" turns up only the two batch/iteration sentences above. — [ADD](https://arxiv.org/abs/2311.17042)

### Inferences
- Applying StyleGAN-T's lr = 2e-3 to a pretrained SDXL UNet would almost certainly diverge. ADD must have used different, unpublished student LRs, and probably a different D LR as well. Treat any "ADD LR" seen in secondary sources as UNVERIFIED.

### Gaps
- D/G LR, optimizer, betas, weight decay, EMA, grad clipping, and the final-model batch size and iterations are all unpublished.

---

## Q5. Discriminator architecture (DINO variant, layers, head, conditioning, resolution)

### Takeaway
Default feature network: DINOv2 ViT-S, frozen, with trainable lightweight heads on features from several layers. The ablation table names ViT-S DINOv2 as the default and best. Conditioning is by projection on (a) a CLIP-ViT-g-14 text embedding and (b) the CLS embedding of a separate DINOv2 ViT-L applied to the real image x0. Tap layers, head design and D input resolution are not stated (they defer to StyleGAN-T). The same authors' later LADD paper says the DINOv2 discriminator was restricted to 518×518 (UNVERIFIED for ADD itself).

### Cited Findings
- VERIFIED: "We use a frozen pretrained feature network $F$ and a set of trainable lightweight discriminator heads $\mathcal{D}_{\phi, k}$. For the feature network $F$, Sauer et al. find vision transformers (ViTs) to work well, and we ablate different choice for the ViTs objective and model size in Sec. 4. The trainable discriminator heads are applied on features $F_k$ at different layers of the feature network." (Sec. 3.2, `3_method.tex` l.69-70) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: "The default training settings are: DINOv2 ViT-S as the feature network, text and image conditioning for the discriminator, pretrained student weights, a small teacher and student model, and a single teacher step." (Table 1 caption, `all_tables.tex` l.144) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, conditioning mechanism: "To improve performance, the discriminator can be conditioned on additional information via projection~\cite{miyato2018cgans}. Commonly, a text embedding $c_{\mathrm{text}}$ is used ... our training configuration also allows to condition on a given image. For $\tau < 1000$, the ADD-student receives some signal from the input image $x_0$. Therefore, for a given generated sample $\hat{x}_{\theta}(x_s, s)$, we can condition the discriminator on information from $x_0$. This encourages the ADD-student to utilize the input effectively. In practice, we use an additional feature network to extract an image embedding $c_{\mathrm{img}}$." (Sec. 3.2, l.72-77) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, conditioning encoders: "For discriminator conditioning, we use a pretrained CLIP-ViT-g-14 text encoder to compute text embeddings $c_{\mathrm{text}}$ and the CLS embedding of a DINOv2 ViT-L encoder for image embeddings $c_{\mathrm{img}}$." (Sec. 4, `4_experiments.tex` l.10) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, resolution context (not D input size): "All experiments are conducted at a standardized resolution of 512x512 pixels; outputs from models generating higher resolutions are down-sampled to this size." (Sec. 4, l.7) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED (same authors, LADD arXiv 2403.12015, `sec/1_intro.tex` l.15): "First, the usage of the fixed and pretrained DINOv2 network restricts the discriminator's training resolution to $518 \times 518$ pixels." And l.16: "for distilling latent diffusion models, ADD needs to decode to RGB space, as the discriminator has not been trained in latent space". This is a secondary source for ADD, so a 518 px D input is UNVERIFIED for ADD. — [LADD](https://arxiv.org/abs/2403.12015)
- VERIFIED (StyleGAN-T reference head, the design ADD says it follows):
  - Backbone `timm.create_model('vit_small_patch16_224_dino', pretrained=True)` (DINO **v1** ViT-S/16), `hooks: list[int] = [2,5,8,11], hook_patch: bool = True` (`networks/discriminator.py` l.108-115). That gives 5 heads: blocks 2, 5, 8, 11 plus the patch-embedding output (`pretrained.model.pos_drop.register_forward_hook(get_activation('4'))`, `networks/vit_utils.py`).
  - Input resizing: `x = F.interpolate(x, self.img_resolution, mode='area')` to 224 (l.124), after `RandomCrop(self.dino.img_resolution)` with probability `p_crop=0.5` when the image is larger (l.161-162), then ImageNet normalisation (l.120, l.125).
  - Head `DiscHead`: `make_block(channels, kernel_size=1)` followed by `ResidualBlock(make_block(channels, kernel_size=9))` (l.85-88). Each block is SpectralConv1d over the token sequence with circular padding, `BatchNormLocal` (virtual_bs=8), LeakyReLU(0.2) (l.64-75). The residual is scaled by `/ np.sqrt(2)` (`networks/shared.py`).
  - Projection conditioning: `self.cmapper = FullyConnectedLayer(self.c_dim, cmap_dim)` with `cmap_dim=64` and `out = (out * cmap).sum(1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))` (l.79-102). Output is one logit per token.
  - Source: [stylegan-t discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py)

### Inferences
- ADD swaps StyleGAN-T's DINO v1 ViT-S/16 (224 px) for DINOv2 ViT-S (patch 14). LADD's "518×518" matches DINOv2's native 518 = 37×14 resolution. That suggests ADD fed the D roughly 518 px images (from 512 px outputs) rather than resizing to 224, but this is an inference.
- How two conditioning vectors (c_text and c_img) enter a single-cmap projection head is unstated: concatenation, sum, or two projections.
- The c_img network (DINOv2 ViT-L CLS) is separate from the feature network (DINOv2 ViT-S) and sees the *real* x0 that was noised to make the student input. In other words, D judges whether the generated sample fits that source image.

### Gaps
- Tap layers for DINOv2 ViT-S, head width/kernel, normalisation choice, and the exact D input resolution are not published for ADD.

---

## Q6. Augmentations on D inputs

### Takeaway
The ADD paper does not mention D augmentations. StyleGAN-T's code applies DiffAugment `color,translation,cutout`, random 224 crops with p=0.5, and a blur on D inputs that fades out over training. Whether ADD kept any of this is UNVERIFIED.

### Cited Findings
- VERIFIED (StyleGAN-T): `x = DiffAugment(x, policy='color,translation,cutout')` when `diffaug=True` (default) (`networks/discriminator.py` l.131, l.154-155). Blur: `blur_init_sigma`/`blur_fade_kimg` in `training/loss.py` l.31-65, CLI defaults `--blur-init 32`, `--blur-fade-kimg 1000` (`train.py` l.76-77). — [stylegan-t](https://github.com/autonomousvision/stylegan-t)
- The words augment, DiffAug, crop and blur do not appear in the ADD method, experiments or supplementary text (full read). — [ADD](https://arxiv.org/abs/2311.17042)

### Gaps
- ADD's augmentation policy is unknown.

---

## Q7. Adversarial vs distillation weight; distillation weighting

### Takeaway
λ = 2.5 on L_distill, adversarial weight 1. d = squared L2, computed in pixel space. The weighting c(t) is exponential (c(t)=α_t) in ablations and NFSD for the final model. VERIFIED.

### Cited Findings
- VERIFIED: "We employ a distillation weighting factor of $\lambda = 2.5$ across all experiments." (Sec. 4, l.9) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: "we define the distance function $d(x,y) \coloneqq ||x - y||_2^2$. Regarding the weighting function $c(t)$, we consider two options: exponential weighting, where $c(t) = \alpha_t$ (higher noise levels contribute less), and score distillation sampling (SDS) weighting" (Sec. 3.3, l.125-126). NFSD is also evaluated (l.129). — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: "While we use the exponential schedule as the default setting in all other ablations, we opt for the NFSD weighting for training our final model." (Sec. 4.1, l.48) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: "We compute the distillation loss in pixel space as this yields more stable gradients when distilling latent diffusion model" (Sec. 3.1, l.62). Student timesteps: "In practice, we choose $N=4$ ... we set $\tau_n=1000$ and enforce zero-terminal SNR" (l.41-42). — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, loss-term ablation (Table 1d, `all_tables.tex`; FID5k ↓ / CLIP score ↑): L_adv only 20.8 / 0.315; L_distill only 315.6 / 0.076; L_adv + λL_distill,exp 20.6 / 0.319 (default); + λL_distill,sds 22.3 / 0.325; + λL_distill,nfsd 21.8 / 0.327. — [ADD](https://arxiv.org/abs/2311.17042)

---

## Q8. Reported D overfitting/instability; ablations of feature network and conditioning

### Takeaway
The paper reports no D overfitting, saturation or instability fixes beyond "R1 helps above 128² px". It ablates the feature network (DINOv2 ViT-S best; the bigger ViT-L is worse) and the conditioning (text + image best). VERIFIED numbers below; all are 4000-iteration, batch-128, ADD-M-scale ablations, single student step.

### Cited Findings
- VERIFIED, Table 1a "Discriminator feature networks. Small, modern DINO networks perform best." (FID ↓ / CS ↑): ViT-S DINOv1 21.5 / 0.312; **ViT-S DINOv2 20.6 / 0.319 (default)**; ViT-L DINOv2 24.0 / 0.302; ViT-L CLIP 23.3 / 0.308. — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED text: "these models also seem effective as discriminator feature networks, with DINOv2 emerging as the best choice." (Sec. 4.1, l.29) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, Table 1b "Discriminator conditioning. Combining image and text conditioning is most effective." (c_text, c_img → FID / CS): none 21.2 / 0.302; text 21.2 / 0.307; image 21.1 / 0.316; **both 20.6 / 0.319**. Text: "image conditioning outperforms text conditioning, and the combination of both $c_{\mathrm{text}}$ and $c_{\mathrm{img}}$ yields the best results." (l.33-34) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, Table 1c student init: Random 293.6 / 0.065 ("A randomly initialized student network collapses."); Pretrained 20.6 / 0.319. — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: motivation for limiting D's role: "As remarked in [StyleGAN-T], overly utilizing discriminative networks introduces artifacts and image quality suffers." (Sec. 3, l.15) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED: "The enhanced realism comes at the cost of slightly decreased sample diversity." (Sec. 4.3, l.92) — [ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED (same authors, LADD abstract): ADD has "expensive and difficult optimization due to its reliance on a fixed pretrained DINOv2 discriminator". This is a later qualitative claim, with no numbers on D instability. — [LADD](https://arxiv.org/abs/2403.12015)

### Gaps
- No D-overfitting curves, logit statistics, or R1/γ sweeps are reported. No ablation of tap layers or head design.

---

## Q9. Is DINO combined with another backbone?

### Takeaway
The adversarial feature network is a single DINOv2 ViT (S by default). Two other frozen networks are used for D *conditioning* only: a DINOv2 ViT-L (CLS for c_img) and a CLIP-ViT-g-14 text encoder (c_text). No multi-backbone ensemble of feature networks is described. VERIFIED (Sec. 4 l.10, Table 1 caption l.144; quotes in Q5) — [ADD](https://arxiv.org/abs/2311.17042)

---

## Q10. Open-source re-implementations

### Takeaway
No official ADD training code exists. No community repo found is fully faithful: all of them use **DINO v1 ViT-S/16 at 224** (copied StyleGAN-T code), not DINOv2. Only MFaceTech's `add_turbo` implements per-head R1 with γ=1e-5 and λ=2.5, and its own README admits GAN convergence problems. AddSR/CCSR (super-resolution) adapt the head but switch R1 off. leffff uses a ResNet-50 D. AMD Nitro-1 and diffusers SANA-Sprint implement *LADD* (latent, generative-feature D), not ADD.

### Comparison table (all VERIFIED from code unless marked)

| Repo | Loss | R1 | D LR / optim / betas / wd | D:G steps | D backbone | D input | Augs | Cond | λ (adv:distill) | Faithful? |
|---|---|---|---|---|---|---|---|---|---|---|
| ADD paper | hinge (D), −D (G) | per-head features, γ=1e-5 | not given | not given | DINOv2 ViT-S | not given (LADD: 518) | not given | CLIP-g-14 text + DINOv2-L CLS of x0 | 1 : 2.5 | — |
| autonomousvision/stylegan-t (reference ADD cites) | hinge / −D | none | Adam lr 2e-3, betas (0, 0.99), eps 1e-8 | 1:1 | DINO v1 ViT-S/16, hooks [2,5,8,11]+patch | area-resize to 224, p=0.5 random 224 crop | DiffAug color,translation,cutout + blur fade | CLIP text, cmap 64 | n/a (GAN) | n/a |
| MFaceTech/AIGC-SD-Acceleration `add_turbo` | hinge / −D | per-head feats, ×1e-5 | AdamW lr 1e-5 (README), betas 0.9/0.999, wd 1e-2 (defaults) | 1:1 (G then D each step) | DINO v1 ViT-S/16 | 224 (area) + p=0.5 crop | DiffAug color,translation,cutout; blur init 32 fading over `blur_fade_kimg` (README 500) | CLIP text pooled (c_dim 768); no image cond | 1 : 2.5 | Partial (v1 not v2, no c_img, latent MSE distill) |
| NJU-PCALab/AddSR `ADD/` + `train_addsr.py` | hinge / −D | code present, `r1_lamda = 0` (off) | AdamW lr 2e-5, betas 0.9/0.999, wd 1e-2 | 1:1 | DINO v1 ViT-S/16 (local weights), GroupNorm(4) heads | 224 (area) + crop | DiffAug translation,cutout | DINOv2 ViT-S/14 CLS of LR image at 518 (c_dim 384) | gan 0.02 : distill 1 | No (SR task, R1 off) |
| csslc/CCSR `ADD/` | (same file lineage as AddSR) | — | — | — | DINO v1 ViT-S/16 | 224 | — | — | — | No (SR) |
| leffff/adversarial-diffusion-distillation | — | none | — | — | ResNet-50 | — | — | — | — | No (README says so) |

### Cited Findings (code quotes)
- **MFaceTech add_turbo**, [repo](https://github.com/MFaceTech/AIGC-SD-Acceleration/tree/main/add_turbo):
  - `add_turbo/discriminator.py` l.110 `timm.create_model('vit_small_patch16_224_dino', pretrained=True)`, l.121 `x = F.interpolate(x, self.img_resolution, mode='area')`, l.152 `x = DiffAugment(x, policy='color,translation,cutout')`, l.164-167 in phase D the features are detached and re-leafed: `features[k] = features_tmp[k].detach().clone().requires_grad_(True)`. This gives R1 w.r.t. head inputs.
  - `train_add.py` l.84-85 R1: `grad_real = torch.autograd.grad(outputs=prediction_real.sum(), inputs=real_sample, create_graph=True)[0]`; `regularization_loss = grad_real.pow(2).view(grad_real.shape[0], -1).sum(1).mean()`. This is summed over tokens×channels, averaged over batch, with no ½ factor.
  - l.1113-1116: `for i_fea in range(len(real_features)): loss_r1 += r1_loss_calc(prediction_real=real_logits, real_sample=real_features[str(i_fea)])` then `loss_GAN_D = loss_gen + loss_real + loss_r1 * 1e-5`. R1 is summed over the 5 heads.
  - l.1110-1111 hinge `F.relu(torch.ones_like(gen_logits) + gen_logits)).mean()` / `F.relu(torch.ones_like(real_logits) - real_logits)).mean()`; l.1124 `loss_GAN_G = (-gen_logits).mean()`; l.1153 `loss_distillation = F.mse_loss(x_tea.float(), x_stu.float(), reduction="mean")` (latent space); l.1156 `loss = 2.5 * loss_distillation + loss_GAN_G`.
  - l.1041 `for phase in ("G", "D"):` with separate `optimizer` / `optimizer_D` steps, giving 1:1. l.610 `ProjectedDiscriminator(c_dim=768, diffaug=True, p_crop=0.5)`. l.1058 student timesteps `[0, 249, 499, 749, 999]`.
  - Optimizer: l.782 `torch.optim.AdamW`, l.786-797 `lr=args.learning_rate_D, betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.adam_weight_decay`; defaults l.426-428 `adam_beta1 0.9`, `adam_beta2 0.999`, `adam_weight_decay 1e-2`. README launch: `--learning_rate_G=0.00001 --learning_rate_D=0.00001 --train_batch_size=16 --max_train_steps=20000 --blur_fade_kimg=500 --max_grad_norm=1 --resolution=512`.
  - README: "Currently, the code is in an experimental phase. Users should be aware that there are known issues regarding the convergence of the GAN (Generative Adversarial Network) component."
- **NJU-PCALab AddSR**, [repo](https://github.com/NJU-PCALab/AddSR):
  - `ADD/models/discriminator.py`: `timm.create_model('vit_small_patch16_224_dino', pretrained=False)` + `reload_model_(self.model, torch.load('weights/dino_deitsmall16_pretrain.pth'))`; `make_block` uses `nn.GroupNorm(4, channels)` with `#BatchNormLocal(channels)` commented out; `DiffAugment(x, policy='translation,cutout')`.
  - `train_addsr.py` l.1108 `model_fea = vit_small(patch_size=14, img_size=518, ...)` loading `dinov2_vits14_pretrain.pth`; l.1448 `_, cls_lr = model_fea(F.interpolate(controlnet_image, size=518, mode='bilinear'))`; l.1113 `ProjectedDiscriminator(c_dim=384)`; l.1458 `r1_lamda = 0`; l.1468-1473 hinge `torch.relu(1.0 - pred_real)` / `torch.relu(1.0 + pred_fake)`; l.1484 `gan_loss = -torch.mean(pred_fake)`; l.1504 `loss = (dis_loss1.mean() + dis_loss2.mean()) / 2 + 0.02*gan_loss`; l.1114-1118 `torch.optim.AdamW(... lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.adam_weight_decay ...)`, defaults lr `2e-5` (l.418), betas 0.9/0.999, wd 1e-2 (l.457-459); README `--learning_rate=2e-5 --train_batch_size=2 --max_train_steps=50000`.
- **csslc/CCSR**: `ADD/models/discriminator.py` differs from AddSR's only in imports and `timm.create_model('vit_small_patch16_224.dino', ...)` (diffed). Same DINO v1 ViT-S/16 lineage. — [repo](https://github.com/csslc/CCSR)
- **leffff**: README "The discriminator is a single prediction head resnet50 ... but not a ViT conditioned on DINOv2 and CLIP features" and "The discriminator is trained without the R1 penatly". — [repo](https://github.com/leffff/adversarial-diffusion-distillation)
- **thehydrowave pokemon ADD**: `helper_student/s_discriminator.py` defines a plain `class Discriminator(nn.Module)` with no DINO, hinge or R1 found by grep. Not faithful. — [repo](https://github.com/thehydrowave/Adversarial-diffusion-distillation-pokemon)
- **Other StyleGAN-T-style DINO DiscHead copies** found via GitHub code search for `BatchNormLocal` (not ADD, mostly VAE/tokenizer GANs): bytetriper/RAE `src/disc/dinodisc.py`, meituan-longcat/LongCat-Next, lxa9867/ImageFolder, GigaTok, stdstu12/YUME `ADD/models/discriminator.py`, hustvl/MobileI2V `ladd_blocks.py`, AMD-AGI/Nitro-1 `core/network/transformer_D.py` (LADD), huggingface/diffusers `examples/research_projects/sana/train_sana_sprint_diffusers.py` (LADD-style). Not inspected line by line. — [GitHub code search](https://github.com/search?q=BatchNormLocal&type=code)

### Inferences
- Every community "ADD" discriminator traced here descends from the StyleGAN-T `discriminator.py` file. So DINO v1 ViT-S/16 at 224 px with DiffAug is what people actually run, while the paper's default is DINOv2 ViT-S. Anyone copying these repos inherits a 224-px D, not the ~518-px DINOv2 D that LADD implies.
- MFaceTech's R1 reduction (sum over tokens×channels per sample, summed over 5 heads, ×1e-5) is one plausible reading of γ=1e-5. It is not confirmed by the authors.

### Gaps
- No official or author-endorsed ADD discriminator code was found. GitHub code search for multi-term queries ("adversarial diffusion distillation discriminator", "sdxl turbo discriminator dinov2") hit the API rate limit or returned nothing, so smaller repos may have been missed. A web search turned up no other ADD reproduction with a DINOv2 discriminator ([search: LADD ar5iv](https://ar5iv.labs.arxiv.org/html/2403.12015), [sdxl-turbo-cog is inference-only](https://awesome.ecosyste.ms/projects/github.com%2Fdhanushreddy291%2Fsdxl-turbo-cog)).
- HuggingFace hub repos and spaces were not searched separately. sdxl-turbo on HF ships inference weights only (UNVERIFIED; not opened).
