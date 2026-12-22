# Discriminator regularisation conventions and frozen-feature discriminator designs (for a GAN term on a diffusion student)

Method: official code was downloaded from raw.githubusercontent.com and read directly (R3GAN, stylegan2-ada-pytorch, stylegan3, stylegan-t, projected-gan, vision-aided-gan); papers were read via arXiv HTML. A claim marked "verbatim/code" was read in the file named. Anything marked **[unverified]** was not confirmed in a primary source. Anything under "Inferences" is my own reasoning or arithmetic, not a published claim.

---

## 1. R3GAN: exact R1/R2 formula, normalisation, gamma schedules, optimiser, why R1+R2

### Takeaway
R3GAN uses the StyleGAN convention exactly: per-sample penalty = squared input-gradient **summed over C,H,W**, times **gamma/2**, then averaged over the batch with the adversarial loss. It applies R1 and R2 at every D step (no lazy regularisation). Inputs are in [-1,1]. Gamma follows a cosine decay by 10x over the first 20 Mimg (200 Mimg for ImageNet). The values span 0.05 (CIFAR-10) to 150 (FFHQ-256).

### Cited Findings
- Penalty code (verbatim): `Gradient, = torch.autograd.grad(outputs=Critics.sum(), inputs=Samples, create_graph=True); return Gradient.square().sum([1, 2, 3])`. The D loss is `DiscriminatorLoss = AdversarialLoss + (Gamma / 2) * (R1Penalty + R2Penalty)` and `(Scale * DiscriminatorLoss.mean()).backward()`. That is a sum over C,H,W, a factor of 0.5, and a mean over the batch. R1 is taken on real samples and R2 on detached fake samples, and both run in the same pass as the adversarial loss on every D step — [R3GAN/Trainer.py](https://github.com/brownvc/R3GAN/blob/main/R3GAN/Trainer.py)
- RpGAN loss (verbatim): D uses `softplus(-(RealLogits - FakeLogits))` and G uses `softplus(-(FakeLogits - RealLogits))`, each averaged over the batch — [R3GAN/Trainer.py](https://github.com/brownvc/R3GAN/blob/main/R3GAN/Trainer.py)
- Pixel range: real images are mapped with `/ 127.5 - 1`, so to [-1,1]. Gradients are therefore taken with respect to [-1,1] pixels — [training/training_loop.py](https://github.com/brownvc/R3GAN/blob/main/training/training_loop.py)
- Paper definitions: R1 = (γ/2)·E_{x∼p_D}‖∇_x D‖² and R2 = (γ/2)·E_{x∼p_θ}‖∇_x D‖² (Sec. 2.3, Eq. 3) — [R3GAN arXiv 2501.05441](https://arxiv.org/html/2501.05441v1)
- Per-preset schedules in code (`train.py`). All use a cosine schedule from `base_value` to `final_value` over `total_nimg = decay_nimg`, and then hold the final value — [train.py](https://github.com/brownvc/R3GAN/blob/main/train.py), [training_loop.py `cosine_decay_with_warmup`](https://github.com/brownvc/R3GAN/blob/main/training/training_loop.py)

| Preset | γ (R1 and R2) | decay over | lr (G and D) | Adam β | batch (README cmd) | aug p |
|---|---|---|---|---|---|---|
| CIFAR10 (32²) | 0.05 → 0.005 | 2e7 img (20 Mimg) | 2e-4 → 5e-5 | (0, 0.9 → 0.99) | 512 | 0 → 0.55 |
| FFHQ-64 | 2 → 0.2 | 2e7 | 2e-4 → 5e-5 | (0, 0.9 → 0.99) | 256 | 0 → 0.3 |
| FFHQ-256 | **150 → 15** | 2e7 | 2e-4 → 5e-5 | (0, 0.9 → 0.99) | 256 | 0 → 0.3 |
| ImageNet-32 | 0.5 → 0.05 | 2e8 (200 Mimg) | 2e-4 → 5e-5 | (0, 0.9 → 0.99) | 4096 | 0 → 0.5 |
| ImageNet-64 | 1 → 0.1 | 2e8 | 2e-4 → 5e-5 | (0, 0.9 → 0.99) | 4096 | 0 → 0.4 |

- The paper's Table 19 matches the code. It also gives Stacked MNIST γ 1 → 0.1 with a constant lr of 2e-4, and lists "Burn-in (Mimg)" of 20 for CIFAR/FFHQ and 200 for ImageNet, which equals `decay_nimg`. Total durations are 250 (CIFAR-10), 200 (FFHQ-256), 100 (FFHQ-64) and 1000 Mimg (ImageNet) — [R3GAN appendix](https://arxiv.org/html/2501.05441v1)
- Optimiser: `torch.optim.Adam, betas=[0,0], eps=1e-8`. Each step it is overwritten with `g['lr'] = cur_lr; g['betas'] = (0, cur_beta2)`. One lr schedule is shared by G and D, and D:G steps are 1:1 (phases D then G each iteration) — [train.py](https://github.com/brownvc/R3GAN/blob/main/train.py), [training_loop.py](https://github.com/brownvc/R3GAN/blob/main/training/training_loop.py)
- Rationale for a large initial γ (appendix): "We use a large initial γ to account for that early in training"; "a large γ smooths both distributions more aggressively which makes learning easier." On β2: "A lower initial Adam β2 is crucial to the initial large learning rate" — [R3GAN appendix](https://arxiv.org/html/2501.05441v1)
- Lazy regularisation is a negative result. Applying R1/R2 every 8 minibatches "led to slightly worse FID performance on real world datasets like FFHQ and CIFAR-10" and failed to converge on Stacked MNIST and toy data, "indicating potential concerns regarding the mathematical legitimacy of this trick" — [R3GAN appendix](https://arxiv.org/html/2501.05441v1)
- Why R1+R2 (Sec. 2.4): "R1 alone is not sufficient for globally-convergent training"; "regularizing D solely on real data is not likely to have much effect on D's behavior on fake data … Thus, the practical solution is to regularize D on both real and fake data." Fig. 2 caption: "Regardless of which objective is used, training diverges with only R1 and succeeded with both R1 and R2." Footnote: "Varying γ from 0.1 to 100 does not stabilize training" (with R1 only). With both terms, "D tends to satisfy" near-equal expected gradient norms on real and fake, which "potentially reduces discriminator overfitting" — [R3GAN Sec. 2.4](https://arxiv.org/html/2501.05441v1)

### Inferences
- The user's convention (0.5·γ·Σ_{C,H,W} grad², mean over batch, every D step, R1+R2) is identical to R3GAN's in form. Absolute γ values are only comparable if the gradient is taken with respect to the same input scale; see Section 7.
- Every R3GAN preset decays γ by 10x. No preset holds a large γ for the whole run.

### Gaps
- The paper offers no principled rule for choosing per-dataset γ beyond the qualitative "large early" remark.

---

## 2. StyleGAN2 / StyleGAN2-ADA / StyleGAN3: R1 gamma values, heuristic, lazy regularisation

### Takeaway
StyleGAN uses the same summed convention (Σ_{C,H,W}, γ/2, batch mean), with R1 on reals only. The auto heuristic is exactly `gamma = 0.0002 * res**2 / mb`. Lazy R1 runs every 16 minibatches, with the penalty multiplied by 16 and the D lr and betas rescaled by 16/17. StyleGAN3 recommends γ = 0.5/2/8/32 at 128/256/512/1024 (batch 32) and says γ scales quadratically with resolution.

### Cited Findings
- R1 code (verbatim): `r1_grads = torch.autograd.grad(outputs=[real_logits.sum()], inputs=[real_img_tmp], create_graph=True, only_inputs=True)[0]; r1_penalty = r1_grads.square().sum([1,2,3]); loss_Dr1 = r1_penalty * (self.r1_gamma / 2)`, then `(real_logits * 0 + loss_Dreal + loss_Dr1).mean().mul(gain).backward()` — [stylegan2-ada-pytorch training/loss.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py)
- Heuristic (verbatim): `spec.gamma = 0.0002 * (res ** 2) / spec.mb # heuristic formula`, with `spec.mb = max(min(gpus * min(4096 // res, 32), 64), gpus)` and lr `0.002 if res >= 1024 else 0.0025` — [stylegan2-ada-pytorch train.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/train.py)
- Fixed configs (verbatim): `stylegan2` mb=32, γ=10, lr 0.002; `paper256` mb=64, γ=1, lr 0.0025; `paper512` mb=64, γ=0.5; `paper1024` mb=32, γ=2; `cifar` mb=64, γ=0.01. Adam `betas=[0,0.99], eps=1e-8` for both G and D — [stylegan2-ada-pytorch train.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/train.py)
- Lazy regularisation (verbatim): `D_reg_interval = 16`; `mb_ratio = reg_interval / (reg_interval + 1)`; `opt_kwargs.lr = opt_kwargs.lr * mb_ratio`; `opt_kwargs.betas = [beta ** mb_ratio for beta in opt_kwargs.betas]`. The reg phase calls `accumulate_gradients(..., gain=phase.interval)`, so the penalty is multiplied by 16 on the steps where it runs. As a result, γ keeps its meaning as a per-step strength — [stylegan3 training/training_loop.py](https://github.com/NVlabs/stylegan3/blob/main/training/training_loop.py)
- StyleGAN3: `--gamma` is required with no default, `--dlr` defaults to 0.002, and Adam betas are [0,0.99] — [stylegan3 train.py](https://github.com/NVlabs/stylegan3/blob/main/train.py)
- StyleGAN3 guidance (verbatim): "As a rule of thumb, the value of `--gamma` scales quadratically with respect to the training set resolution: doubling the resolution (e.g., 256x256 → 512x512) means that `--gamma` should be multiplied by 4 (e.g., 2 → 8)." Recommended values at batch 32 are **128²: 0.5, 256²: 2, 512²: 8, 1024²: 32**, and AFHQv2-512 uses 8.2. The docs also say "decreasing `--batch` usually necessitates increasing regularization (`--gamma`) and/or decreasing the learning rates (most importantly `--dlr`)", and the procedure is to "try increasing the value by 2x and 4x, and also decreasing it by 2x and 4x. Pick the value that yields the lowest FID." — [stylegan3 docs/configs.md](https://github.com/NVlabs/stylegan3/blob/main/docs/configs.md)

### Inferences
- The StyleGAN3 table implies γ/(H·W) ≈ 3.05e-5, constant across resolutions. The heuristic at mb=32 gives γ/(H·W) = 6.25e-6, i.e. γ = 6.55 at 1024².
- The quadratic rule is consistent with the summed convention. If the per-pixel gradient magnitude a D needs is fixed, Σ‖∇‖² grows with the number of pixels, so γ must grow too in order to keep the same per-pixel smoothing.

### Gaps
- Neither NVIDIA source gives a derivation of the constant 0.0002.

---

## 3. StyleGAN-T: frozen DINO ViT + trainable heads

### Takeaway
StyleGAN-T's discriminator is a frozen DINO ViT-S/16 with 5 small trainable 1D-conv heads that use spectral norm and BatchNormLocal. It uses a hinge loss and **no R1 or any gradient penalty**. Regularisation comes from DiffAugment, random crops, blur and spectral norm. lr is 0.002 with Adam (0, 0.99).

### Cited Findings
- Backbone (verbatim): `timm.create_model('vit_small_patch16_224_dino', pretrained=True)`, hooks `[2,5,8,11]` plus the patch embedding (`hook_patch=True`), so 5 heads. It is set `.eval().requires_grad_(False)`. Input is area-interpolated to 224 and ImageNet mean/std normalised. — [stylegan-t networks/discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py)
- Head (verbatim structure): `DiscHead` = `make_block(channels, kernel_size=1)` then `ResidualBlock(make_block(channels, kernel_size=9))`, followed by a 1x1 `SpectralConv1d` to 1 logit, or to a 64-dim cmap projection when conditional. `make_block` = SpectralConv1d + `BatchNormLocal` + LeakyReLU. The heads output per-token logits that are concatenated — [stylegan-t discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py)
- Augmentation: `DiffAugment(x, policy='color,translation,cutout')`, plus `RandomCrop(224)` with `p_crop=0.5` when the input is larger than 224 — [stylegan-t discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py)
- Loss: hinge for D (`F.relu(1 + gen_logits)` and `F.relu(1 - real_logits)`), and `(-gen_logits).mean()` for G. Real images use `requires_grad_(False)`, so no R1 is computed. Blur defaults to `--blur-init 32`, `--blur-fade-kimg 1000` — [stylegan-t training/loss.py](https://github.com/autonomousvision/stylegan-t/blob/main/training/loss.py), [train.py](https://github.com/autonomousvision/stylegan-t/blob/main/train.py)
- Optimiser: `Adam, betas=[0, 0.99], eps=1e-8, lr=0.002` for both G and D. The G lr drops to 3e-6 when training the text encoder — [stylegan-t train.py](https://github.com/autonomousvision/stylegan-t/blob/main/train.py)

### Gaps
- I did not read the paper text for a stated reason to omit R1. The code is the evidence.

---

## 4. Projected GAN and Vision-aided GAN: frozen feature networks, heads, R1 usage

### Takeaway
Both families freeze a pretrained network and train small spectral-normalised heads with DiffAugment. Projected GAN explicitly disables all regularisation ("no regularization needed for PG"). Vision-aided GAN keeps R1 only on the ordinary StyleGAN2 D and puts **no R1 on the frozen-feature D**. ADD, the diffusion-distillation descendant, applies R1 with γ = 1e-5 on the head inputs (features), not on pixels.

### Cited Findings
- Projected GAN loss (verbatim): `if phase in ['Dreg', 'Greg']: return  # no regularization needed for PG`. It uses a hinge loss and a blur schedule — [projected-gan training/loss.py](https://github.com/autonomousvision/projected-gan/blob/main/training/loss.py)
- Projected GAN backbone: `timm.create_model('tf_efficientnet_lite0', pretrained=True)` — [projected-gan pg_modules/projector.py](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/projector.py). D config: `cout=64, expand=True, proj_type=2` (cross-scale mixing), `num_discs=4`, `diffaug=True`, `interp224=(resolution < 224)` — [projected-gan train.py](https://github.com/autonomousvision/projected-gan/blob/main/train.py). All head convs are `spectral_norm(nn.Conv2d(...))` — [pg_modules/blocks.py](https://github.com/autonomousvision/projected-gan/blob/main/pg_modules/blocks.py)
- Projected GAN optimiser: Adam `betas=[0,0.99], eps=1e-8`. `--dlr` defaults to 0.002. The FastGAN generator configs set `G_opt_kwargs.lr = D_opt_kwargs.lr = 0.0002` — [projected-gan train.py](https://github.com/autonomousvision/projected-gan/blob/main/train.py)
- Vision-aided GAN: models available are `clip, dino, swin, vgg, det_coco, seg_ade, face_seg, face_normals`. The feature extractor is frozen (`discr.cv_ensemble.requires_grad_(False)`). DiffAugment `color,translation,cutout` is "Recommended to keep this as True". Losses include `sigmoid`, `multilevel_sigmoid`, the `_s` label-smoothing variants and hinge. The README advises: "We recommend adding vision-aided adversarial loss after training GAN with standard loss till few warmup_iter" — [vision-aided-gan README](https://github.com/nupurkmr9/vision-aided-gan/blob/main/README.md)
- Vision-aided heads use `spectral_norm` on every Conv2d and Linear (`MultiLevelDViT`, `SimpleD`, `MLPD`) — [vision_aided_loss/cv_discriminator.py](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cv_discriminator.py)
- In the vision-aided StyleGAN2 loss, R1 is `torch.autograd.grad(outputs=[real_logits.sum()], ...)`, which uses only the original D's `real_logits`. The vision-aided logits `logits_cv` get no gradient penalty. The cvD optimiser is `Adam, lr=spec.lrate, betas=[0,0.99]`, the same lr as G/D (0.0025 at <1024² auto), and the ADA target is 0.6 — [vision-aided-gan stylegan2/training/loss.py](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/loss.py), [stylegan2/train.py](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/train.py)
- ADD (Sauer et al. 2023): a frozen feature network with trainable lightweight heads, DINOv2 ViT-S by default, and a hinge loss. It uses R1 with γ = 10⁻⁵ computed "on the input of each discriminator head", i.e. on features, not pixels. R1 is "particularly beneficial when training at output resolutions larger than" 128². The distillation weight is λ = 2.5. Feature-network ablation FIDs: DINOv1 ViT-S 21.5, DINOv2 ViT-S 20.6, DINOv2 ViT-L 24.0, CLIP ViT-L 23.3 — [ADD arXiv 2311.17042](https://arxiv.org/html/2311.17042v1)
- Perceptual discriminator (Sungatullina et al., ECCV 2018) is the closest **frozen-VGG** precedent. Frozen VGG-19 conv blocks "inherited from the network pretrained for large-scale classification" feed trainable feature-mixing blocks and multi-scale patch heads. The authors say this "stabilizes the training" and that D "cannot be overpowered by the generator easily". The paper uses no gradient penalty (LSGAN at high resolution) and no Gram/statistics pooling, and a randomly initialised feature network did not work — [arXiv 1809.01396](https://ar5iv.labs.arxiv.org/html/1809.01396)

### Inferences
- With frozen features, the established designs control D smoothness with spectral norm on the heads, DiffAugment, and blur/crop. They do not use pixel-space R1. Where R1 is used (ADD), γ is tiny (1e-5) and is applied in feature space.
- None of these designs combines pixel-space R1+R2 with γ ~ 100 and a frozen backbone.

### Gaps
- I did not verify a D:G step ratio other than 1:1 for these repos (StyleGAN-family loops alternate one D and one G phase per iteration). Vision-aided GAN's exact warm-up length and the λ for the cv loss in its paper configs are **[unverified]**.

---

## 5. How gamma controls the strength of the generator's GAN gradient; APT approximate R1

### Takeaway
I found no paper that directly measures "large γ ⇒ D at chance ⇒ weak G gradient". The mechanism follows from the penalty's form (see the inference below). The practical precedents are to (a) decay γ by 10x (R3GAN) and (b) log the relativistic logits, their signs and the penalties (R3GAN/StyleGAN logging). APT's approximate R1 with λ = 100, σ = 0.01 is equivalent to a very small effective γ.

### Cited Findings
- Zero-centred gradient penalties give local convergence: "GAN training with instance noise or zero-centered gradient penalties converges" — [Mescheder et al. 2018, arXiv 1801.04406](https://arxiv.org/abs/1801.04406)
- Diagnostics logged in official code: R3GAN reports `Loss/scores/real`, which is the relativistic logit D(real)−D(fake), along with `Loss/signs/real`, `Loss/scores/fake`, `Loss/r1_penalty` and `Loss/r2_penalty` — [R3GAN training/loss.py](https://github.com/brownvc/R3GAN/blob/main/training/loss.py). Vision-aided GAN logs `Acc/D/real` and `Acc/D/fake`, i.e. the sigmoid ≥ 0.5 accuracy — [vision-aided loss.py](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/loss.py)
- APT (Lin et al. 2025, "Diffusion Adversarial Post-Training for One-Step Video Generation"), Eq. 9: L_aR1 = ‖D(x,c) − D(N(x, σI), c)‖²₂, weighted by λ = 100, with σ = 0.01 for images and σ = 0.1 for video, on every D step. It is motivated by FSDP, gradient checkpointing and FlashAttention not supporting double backward. "Without this regularization, training collapses rapidly": D loss goes to ~0 and the generator outputs colored plates. The D is the full 8B diffusion backbone, **not frozen**, with cross-attention heads at layers 16/26/36. It runs in latent space, uses RMSProp α = 0.9 ("equivalent to Adam" β1 = 0, β2 = 0.9) and lr 5e-6 for images, and the paper says that t = 0 inputs "leads to collapse" — [APT arXiv 2501.08316](https://arxiv.org/html/2501.08316v3)

### Inferences
- **APT ↔ γ (my derivation).** For small σ, D(x+σε) − D(x) ≈ σ∇D·ε, and E_ε[(σ∇D·ε)²] = σ²‖∇D‖² for ε ~ N(0,I). So λ·L_aR1 ≈ λσ²‖∇D‖² = (γ/2)‖∇D‖² with **γ_eff = 2λσ²**. For images that is 2·100·1e-4 = **0.02**; for video it is 2·100·0.01 = **2**, in latent space with far fewer dimensions than pixels. APT is R1-only, with no R2 term.
- **Toy model of why large γ kills the G signal (my derivation, not published).** Suppose D can separate real from fake only by a logit gap Δ along an input direction of length d, so that ‖∇D‖ ≈ Δ/d on both real and fake. The RpGAN-with-R1+R2 D objective near chance is ≈ log 2 − Δ/2 + γΔ²/d², which is minimised at **Δ* ≈ d²/(4γ)**. The G gradient through the RpGAN loss is ≈ 0.5·∇_x D ≈ Δ*/(2d) ∝ d/γ. Both the logit gap and the G gradient therefore scale as **1/γ**, and become tiny when the student is close to the data (small d, which is the distillation regime). This matches the observations: at γ = 100 the D loss sits near log 2 and the G-GAN gradient share is 0.3–0.9%; at γ ≈ 0 it is 4–7%.
- **Reading the user's D loss as a logit gap.** softplus(−Δ) = 0.66 ⇒ Δ ≈ 0.067; 0.68 ⇒ Δ ≈ 0.026; 0.69 ⇒ Δ ≈ 0.006. The mean relativistic logit D(real) − D(fake) is about 0.01–0.07, which is essentially chance.
- Suggested diagnostics, combining the logging above with my own suggestions: the mean and sign-rate of D(real) − D(fake); r1_penalty and r2_penalty, and the ratio γ/2·(R1+R2) / adversarial loss; ‖∇_θ L_GAN‖ / ‖∇_θ L_total‖ on the student; and a held-out real-vs-fake accuracy of D.

### Gaps
- No primary source quantifies the "near-chance logits at large γ" effect or recommends a target D(real) − D(fake) gap.
- No public source gives a recommended G-GAN gradient fraction.

---

## 6. RpGAN vs non-saturating GAN: stability, and whether R1+R2 is required

### Takeaway
R3GAN argues that RpGAN's landscape has no mode-dropping local minima, unlike the standard/NS loss. It finds that with R1 alone, both RpGAN and NS diverge for any γ in 0.1–100, while R1+R2 converges. The R1+R2 requirement is presented as an empirical and theoretical claim of R3GAN, not as a property unique to RpGAN.

### Cited Findings
- "the empirical GAN loss encourages G to simply move all fake samples barely past this single boundary"; "RpGAN introduces a simple solution by coupling real and fake data"; per Sun et al., the RpGAN landscape "contains no local minima that correspond to mode dropping solutions", whereas the standard loss has "exponentially many bad local minima" (Sec. 2.2) — [R3GAN](https://arxiv.org/html/2501.05441v1)
- "Regardless of which objective is used, training diverges with only R1 and succeeded with both R1 and R2" (Fig. 2); "Varying γ from 0.1 to 100 does not stabilize training" (footnote, R1 only) — [R3GAN](https://arxiv.org/html/2501.05441v1)
- StyleGAN2/3 use NS loss with R1 only and train stably in practice: `softplus(gen_logits)` + `softplus(-real_logits)` + R1 — [stylegan2-ada loss.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py)

### Inferences
- The R3GAN claim was established with a trainable pixel-space D trained from scratch. Whether a frozen-backbone tiny-head D needs R1+R2 at all is not tested anywhere I found. The frozen-feature precedents (Sections 3–4) use no pixel-space penalty and rely on spectral norm and augmentation.

### Gaps
- I did not fetch Jolicoeur-Martineau 2018 or Sun et al. 2020 directly. The RpGAN landscape claim is cited through R3GAN.

---

## 7. How gamma should scale with input size when the penalty is summed over pixels; the user's 240×416×3, 5-frame setting

### Takeaway
Under the summed convention, precedent says γ scales with pixel count (quadratically in side length, per StyleGAN3). On a per-pixel basis, R3GAN's FFHQ-256 start (150) is the strongest published setting, at about 2.3e-3 per pixel. Scaled to 240×416 that would be ≈ 230 → 23. The StyleGAN3 recommendation scales to ≈ 3. Input scaling ([0,1] vs [-1,1] vs mean/std-normalised) changes the effective γ by 4–16x and must be matched before comparing.

### Cited Findings
- Quadratic rule and recommended values: see Section 2 — [stylegan3 docs/configs.md](https://github.com/NVlabs/stylegan3/blob/main/docs/configs.md). The heuristic `0.0002*res**2/mb` — [stylegan2-ada train.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/train.py)
- R3GAN γ values and the [-1,1] input range — [R3GAN train.py](https://github.com/brownvc/R3GAN/blob/main/train.py), [training_loop.py](https://github.com/brownvc/R3GAN/blob/main/training/training_loop.py)

### Inferences (arithmetic)
- Per-pixel γ (γ divided by H·W) in published settings, all with inputs in [-1,1]:

| Source | res | γ | γ/(H·W) |
|---|---|---|---|
| R3GAN CIFAR-10 | 32² | 0.05 → 0.005 | 4.9e-5 → 4.9e-6 |
| R3GAN ImageNet-32 | 32² | 0.5 → 0.05 | 4.9e-4 → 4.9e-5 |
| R3GAN FFHQ-64 | 64² | 2 → 0.2 | 4.9e-4 → 4.9e-5 |
| R3GAN ImageNet-64 | 64² | 1 → 0.1 | 2.4e-4 → 2.4e-5 |
| R3GAN FFHQ-256 | 256² | 150 → 15 | 2.3e-3 → 2.3e-4 |
| StyleGAN3 rec. (b=32) | 128²–1024² | 0.5–32 | 3.05e-5 |
| StyleGAN2-ADA heuristic (b=32) | any | 0.0002·res²/32 | 6.25e-6 |

- The user's D input has H·W = 240·416 = 99,840 per frame, 1.52× FFHQ-256. At equal per-pixel strength:
  - R3GAN FFHQ-256 start: 2.3e-3 × 99,840 ≈ **228**; its end value gives ≈ **23**.
  - R3GAN FFHQ-64 or ImageNet start: ≈ 24–49 start, 2.4–4.9 end.
  - StyleGAN3: ≈ **3.0**. StyleGAN2-ADA heuristic at b=32: ≈ 0.6.
- **5 frames.** If one logit is produced per clip and the gradient is taken with respect to the whole 5×3×240×416 tensor, the summed penalty covers 5× more elements. By the same logic, the γ equivalents above would scale by 5 (e.g. FFHQ-256-start ≈ 1,140). If each frame gets its own logit and penalty, use the per-frame numbers. Check which applies in the code.
- **Input scale caveat (important).** The penalty is ‖∂D/∂x‖² with respect to whatever tensor `x` requires_grad. If that tensor is in [0,1], then ∂D/∂x_{[0,1]} = 2·∂D/∂x_{[-1,1]}, so the penalty is 4× larger and γ = 100 in [0,1] space equals γ = 400 in R3GAN's [-1,1] convention. If the gradient is taken with respect to the mean/std-normalised tensor (std ≈ 0.2–0.3 in [0,1] units), the penalty is ~(0.5/std)² ≈ 3–6× *smaller* than in [-1,1] convention. In that case γ = 100 ≈ γ ≈ 16–36 in R3GAN units. The direction and size of this correction depend on which tensor the code differentiates.
- Batch size: per-rank batch does not change the per-sample penalty under a batch mean. StyleGAN's heuristic and docs nonetheless suggest larger γ for smaller total batch.

### Gaps
- No source gives a resolution rule for frozen-feature Ds or for video clips. All the scaling evidence comes from trainable pixel-space Ds trained from scratch.

---

## 8. VGG/LPIPS-feature, texture/statistics, orderless-pooled discriminators: precedent

### Takeaway
There is precedent for frozen-VGG discriminators: the perceptual discriminator (2018), and Vision-aided GAN offers `vgg` as a backbone option. ADD/StyleGAN-T/Projected GAN show that frozen features plus tiny heads work. I found **no published GAN discriminator that uses orderless (Gram/moment) pooled statistics of frozen VGG features as its sole input**. The user's design appears novel. The nearest ideas are Gram-matching losses (Gatys-style) and Gram-based fake detectors.

### Cited Findings
- Perceptual discriminator: frozen VGG-19 inside D with trainable mixing blocks and heads, no Gram pooling, no gradient penalty — [Sungatullina et al., arXiv 1809.01396](https://ar5iv.labs.arxiv.org/html/1809.01396)
- Vision-aided GAN supports `cv_type='vgg'` among frozen backbones — [vision-aided-gan README](https://github.com/nupurkmr9/vision-aided-gan/blob/main/README.md)
- A web search surfaced a NeurIPS 2020 texture-synthesis paper that matches Gram matrices of *discriminator* features, and Gram-Net (Gram-based fake-face *detection*). Neither is a frozen-VGG statistics GAN discriminator — [NeurIPS 2020 paper](https://papers.neurips.cc/paper_files/paper/2020/file/4df5bde009073d3ef60da64d736724d6-Paper.pdf) (search summary only; **[unverified]** details)

### Inferences
- Orderless pooling removes spatial structure, so the D can only see first- and second-order feature statistics at relu1_2/relu2_2. Real and fake clips from a good student may differ very little in those statistics, which makes the small-d regime of the Section 5 toy model even more likely. Pixel-space R1+R2 with large γ compounds this.

### Gaps
- The search for "statistics/moment-matching discriminator on frozen VGG" was narrow (one query). An exhaustive literature check was not done.

---

## 9. Assessment: is γ = 100 too strong for a frozen-feature tiny-head D at 240×416×5?

### Takeaway
Very likely **too strong** in practice, though not wildly out of range on a per-pixel basis. Precedent points to one of two fixes: a decaying schedule (R3GAN-style, 10x down), or a much smaller γ and/or replacing pixel-space R1+R2 with frozen-feature-style regularisation (spectral norm on heads, DiffAugment, or a feature-space penalty à la ADD).

### Cited Findings
- R3GAN's largest setting is FFHQ-256 at 150 → 15 over 20 Mimg, i.e. about 228 → 23 when scaled to 240×416 per frame, and its rationale is "large initial γ … early in training", always decayed 10x — [R3GAN](https://arxiv.org/html/2501.05441v1), [train.py](https://github.com/brownvc/R3GAN/blob/main/train.py)
- StyleGAN3's recommendation scales to ≈ 3 for this pixel count — [stylegan3 configs.md](https://github.com/NVlabs/stylegan3/blob/main/docs/configs.md)
- Frozen-feature Ds use no pixel R1 (Projected GAN, StyleGAN-T, Vision-aided cv-D) or a feature-space R1 with γ = 1e-5 (ADD) — see Sections 3–4.
- APT's approximate R1 corresponds to γ_eff ≈ 0.02 for images and ≈ 2 for video (derived in Section 5) — [APT](https://arxiv.org/html/2501.08316v3)

### Inferences
1. **Per-pixel, γ = 100 is within the published range only if** gradients are taken with respect to [-1,1] or normalised inputs and the penalty is per frame. It then sits between R3GAN's FFHQ-256 end (≈ 23 scaled) and start (≈ 228 scaled). It is about 30x above the StyleGAN3 rule (≈ 3). If gradients are taken with respect to [0,1] pixels, or summed over all 5 frames under one logit, the effective γ is 4–5× higher than this and **exceeds every published setting**.
2. **The precedent behind large γ does not transfer.** R3GAN's large γ comes from trainable from-scratch Ds early in training, where real and fake are far apart (large d). In distillation the student starts close to the data (small d), and a ~0.65M-parameter head on frozen VGG statistics has little capacity to build large-margin features. By the 1/γ toy model, both the logit gap and the G gradient are suppressed. The observed D loss of 0.66–0.69 (gap ≈ 0.006–0.067) and the 0.3–0.9% G-gradient share are consistent with D being regularised to near-constant.
3. **No precedent requires pixel R1+R2 for frozen-feature Ds.** R3GAN's "R1 alone diverges" result was shown for trainable pixel Ds. Projected GAN and StyleGAN-T train stably with frozen backbones, spectral-norm heads, DiffAugment and no penalty.
4. **What precedent suggests trying, as one change at a time:**
   - (a) Keep R1+R2 but use an R3GAN-style **cosine decay of 10x**, starting around the StyleGAN3-scaled value (γ ≈ 3–10 per frame in [-1,1] units). Alternatively, if a large-γ start is wanted, start at about the R3GAN FFHQ-256 scale (≈ 100–200) and decay to ≈ 10–20 quickly. Because the student is already close to the data, a short burn-in is more appropriate than R3GAN's 20 Mimg **[my judgement, no direct precedent]**.
   - (b) Move the penalty to the **head inputs (feature space)** as ADD does, where γ ~ 1e-5 is the precedent value.
   - (c) Replace the penalty with **spectral norm on the head layers** plus DiffAugment, following Projected GAN, StyleGAN-T and Vision-aided GAN.
   - Before any of these, confirm which tensor the gradient is taken with respect to and whether the 5 frames share one logit. These two facts change the effective γ by up to ~20x.
   - Monitor D(real) − D(fake) (mean and sign rate), γ/2·(R1+R2) relative to the adversarial loss, and the G-GAN gradient fraction. The ≈ 4–7% G-gradient share seen at γ ≈ 0 is a reasonable reference point.

### Gaps
- No published experiment pairs RpGAN + R1+R2 with a frozen-feature, orderless-statistics D. Every recommendation above is extrapolated from trainable-D precedent (R3GAN/StyleGAN) and frozen-D designs that use different regularisers.
