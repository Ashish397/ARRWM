# StyleGAN-T and Projected GAN: how the frozen-feature discriminators are trained

**Sources and how they were read (2026-12-13):**
- StyleGAN-T paper: the full arXiv LaTeX source (`https://arxiv.org/e-print/2301.09515`, gzip dated 2023-01-24, so v1), including `sections_main/*.tex`, `sections_supp/appendix.tex`, `all_tables.tex` and `all_figures.tex`. Below it is cited as [SGT-paper](https://arxiv.org/abs/2301.09515) with the .tex file and line. I did not compare it with the ICML camera-ready PDF.
- StyleGAN-T code: [github.com/autonomousvision/stylegan-t](https://github.com/autonomousvision/stylegan-t), shallow clone at commit `36ab80ce76237fefe03e65e9b3161c040ae888e3` (2023-04-07). File and line numbers refer to that commit.
- Projected GAN paper: the full arXiv LaTeX source (`https://arxiv.org/e-print/2111.01007`, gzip dated 2021-11-02), including `sec_*.tex`, `app_imp.tex` and `app_exp.tex`. Cited as [PG-paper](https://arxiv.org/abs/2111.01007).
- Projected GAN code: [github.com/autonomousvision/projected-gan](https://github.com/autonomousvision/projected-gan), shallow clone at commit `e1c246b8bdce4fac3c2bfcb69df309fc27df9b86` (2022-03-31).
- I opened all four primary sources. Tags: **VERIFIED** means I quote the exact text or code. **VERIFIED (computed)** means simple arithmetic on verified code values. **UNVERIFIED** means it is my reading and not stated in a source.

SGT_CODE = https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3
PG_CODE = https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86

---

## Q1. Adversarial loss for D and G

### Takeaway
Both works use the **hinge loss for D** and the **non-saturating "−D(G(z))" generator loss (the hinge-GAN G loss)**. In StyleGAN-T the hinge is applied **per token in every head**. In Projected GAN it is applied per logit-map position, and the losses of all 4 discriminators are combined by concatenating their logits and taking the mean.

### Cited Findings
**StyleGAN-T**
- VERIFIED, paper: "We evaluate a hinge loss~\cite{lim2017geometric} independently for each token in every head." ([SGT-paper](https://arxiv.org/abs/2301.09515), `sections_main/method.tex` l.90)
- VERIFIED, code, D loss on fakes: `loss_gen = (F.relu(torch.ones_like(gen_logits) + gen_logits)).mean() / batch_size` ([SGT_CODE/training/loss.py#L98](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/loss.py#L98))
- VERIFIED, code, D loss on reals: `loss_real = (F.relu(torch.ones_like(real_logits) - real_logits)).mean() / batch_size` ([loss.py#L104](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/loss.py#L104))
- VERIFIED, code, G loss: `loss_gen = (-gen_logits).mean() / batch_size`, then `(loss_gen + self.clip_weight*clip_loss).backward()` ([loss.py#L118](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/loss.py#L118), [#L129](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/loss.py#L129))
- VERIFIED, code, how logits are formed: each head outputs one logit per token. The logits are concatenated: `logits.append(head(features[k], c).view(x.size(0), -1))` / `logits = torch.cat(logits, dim=1)` ([networks/discriminator.py#L170-L171](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/networks/discriminator.py#L170)). So `.mean()` averages over every token of all 5 heads.
- VERIFIED, code: `batch_size = real_img.size(0)` (l.86). This is the per-GPU chunk, so the loss is divided by the chunk size on top of `.mean()`. Gradients are later multiplied by `gain=n_batch_acc` in `sync_grads` (training_loop.py l.392).
- VERIFIED, paper: generator guidance term, "minimize the squared spherical distance ... $\mathcal{L}_\mathrm{CLIP} = \arccos^2(\bc_\mathrm{image}\cdot\bc_\mathrm{text})$ ... we set it to 0.2." At resolutions above 64, "we apply $\mathcal{L}_\mathrm{CLIP}$ to random 64$\times$64 pixel crops." (`method.tex` l.125-140)

**Projected GAN**
- VERIFIED, paper: "Using a hinge loss \cite{Lim2017ARXIV}, we train with a batch size of 64 until 1 million real images..." (`sec_ablations.tex` l.61). Also: "We use the same architecture, learning rate ($0.0002$), batch size ($64$), and hinge loss for all experiments at all resolutions." (`app_imp.tex` l.60)
- VERIFIED, paper: "Following common practice, we sum all logits for computing the overall loss. For the generator pass, we sum the losses of all discriminators. More complex strategies ... did not improve performance in our experiments." (`sec_method.tex` l.51-52)
- VERIFIED, code, G: `loss_Gmain = (-gen_logits).mean()` ([PG_CODE/training/loss.py#L63](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/training/loss.py#L63))
- VERIFIED, code, D on fakes: `loss_Dgen = (F.relu(torch.ones_like(gen_logits) + gen_logits)).mean()` ([loss.py#L79](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/training/loss.py#L79))
- VERIFIED, code, D on reals: `loss_Dreal = (F.relu(torch.ones_like(real_logits) - real_logits)).mean()` ([loss.py#L92](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/training/loss.py#L92))
- VERIFIED, code: logits of the 4 mini-discriminators are concatenated before the loss: `all_logits = torch.cat(all_logits, dim=1)` ([pg_modules/discriminator.py#L146](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/pg_modules/discriminator.py#L146))
- VERIFIED: the paper writes the objective in the log/minimax form (Eq. 2, `sec_method.tex` l.12) but trains with hinge, per the quotes above.

### Inferences
- In the code, the paper's "sum" is really a mean over all concatenated logits (UNVERIFIED wording point; the code is unambiguous). With Adam this differs only by a constant scale.
- Both codebases use the same loss lines. StyleGAN-T's `ProjectedGANLoss` is a pared-down copy of Projected GAN's.

### Gaps
- Neither paper compares hinge with non-saturating logistic or other losses for these discriminators.

---

## Q2. Gradient penalty (R1/R2), spectral norm, other regularisation; "no R1 needed" statements

### Takeaway
**Neither work uses R1 or R2.** Projected GAN says outright that no regularisation beyond **spectral normalization** on the D convolutions is needed. Its loss code returns immediately in the regularisation phases: "no regularization needed for PG". StyleGAN-T's paper never mentions R1 or gradient penalties. Its code has no penalty and no regularisation phase at all, and it keeps spectral norm on every Conv1d in the heads. Both codes also use **Gaussian blur on all D inputs (real and fake)**. In StyleGAN-T this is on by default (σ fades 32→0 over 1000 kimg). In Projected GAN it is off by default (σ=0). The StyleGAN-T paper does not mention the blur.

### Cited Findings
**Projected GAN**
- VERIFIED, code: `if phase in ['Dreg', 'Greg']: return  # no regularization needed for PG` ([PG_CODE/training/loss.py#L52](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/training/loss.py#L52))
- VERIFIED, paper: "projected GANs exhibit lower wall-clock times as we do not need any regularization other than spectral normalization." (`app_imp.tex` l.35)
- VERIFIED, paper: "We also find that Projected GANs increase data efficiency and avoid the need for additional regularization, rendering expensive hyperparameter sweeps unnecessary." (`sec_intro.tex` l.43)
- VERIFIED, paper, motivation: "standard regularization methods like gradient penalties~\cite{Mescheder2018ICML} are susceptible to hyperparameter choices~\cite{Karras2019CVPR} and can lead to a substantial decrease in performance~\cite{Brock2019ICLR}." (`sec_intro.tex` l.25)
- VERIFIED, paper, spectral norm: "Each discriminator $D_l$ uses a simple convolutional architecture with spectral normalization \cite{Miyato2018ICLR} at each convolutional layer." (`sec_method.tex` l.47-48). Also: "We apply spectral normalization on all convolution layers $Conv$." (`app_imp.tex` l.71)
- VERIFIED, code: `def conv2d(*args, **kwargs): return spectral_norm(nn.Conv2d(*args, **kwargs))` ([pg_modules/blocks.py#L11-L12](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/pg_modules/blocks.py#L11)). The CCM 1×1 convs and the CSM `out_conv` are plain `nn.Conv2d` without SN (projector.py l.11-14, blocks.py l.233), but they are frozen (see Q5).
- VERIFIED, paper: for the StyleGAN2-ADA *baseline*, R1 was grid-searched, "$\gamma \in \{1,10,20,50\}$" (`app_imp.tex` l.45-47). "StyleGAN2-ADA [is sensitive] to the learning rate and R1 penalty" (`sec_experiments.tex` l.13). No R1 is used for Projected GAN itself.
- VERIFIED, code: the blur exists in `run_D` (loss.py l.38-45), but the defaults are `blur_init_sigma=0, blur_fade_kimg=0` (loss.py l.24), and `train.py` does not set them (grep for "blur" in train.py finds nothing). So no blur by default.

**StyleGAN-T**
- VERIFIED, absence in the paper: searching all .tex files for "R1", "regulariz", "penalty", "overfit", "spectral" and "blur" finds no hit about discriminator regularisation. The paper says nothing about R1.
- VERIFIED, code: `ProjectedGANLoss.accumulate_gradients` has only the `'D'` and `'G'` branches, with no penalty term ([SGT_CODE/training/loss.py#L94-L136](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/loss.py#L94)). The phase setup is only `for name, module, opt_kwargs in [('D', D, D_opt_kwargs), ('G', G, G_opt_kwargs)]: ... interval=1` ([training/training_loop.py#L329-L331](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/training_loop.py#L329)). There is no Dreg phase.
- VERIFIED, code, spectral norm: `class SpectralConv1d(nn.Conv1d): ... SpectralNorm.apply(self, name='weight', n_power_iterations=1, dim=0, eps=1e-12)` ([networks/discriminator.py#L29-L32](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/networks/discriminator.py#L29)). It is used for every head conv, including the final `cls` (l.66, 92, 94). The text-conditioning `cmapper` is a `FullyConnectedLayer` with equalized-lr scaling (`weight_gain = lr_multiplier / np.sqrt(in_features)`, networks/shared.py l.48) and no SN.
- VERIFIED, code, D-input blur (not in the paper): `train.py` sets `--blur-init ... default=32` and `--blur-fade-kimg ... default=1000` (train.py l.76-77). The loss computes `self.blur_curr_sigma = max(1 - cur_nimg / (self.blur_fade_kimg * 1e3), 0) * self.blur_init_sigma` (loss.py l.63) and applies `img = self.blur(img, self.blur_curr_sigma)` inside `run_D` for both reals and fakes (loss.py l.72-76).

### Inferences
- The only regulariser on the trainable D parameters in both codes is SN (plus BatchNorm / local BatchNorm, see Q5). DiffAugment acts as an input-side regulariser (Q6). (UNVERIFIED as a characterisation, but it follows from the code.)
- StyleGAN-T's D blur (σ=32 at the start, fading to 0 over the first 1M images) is an implementation detail that is easy to miss when copying the recipe. It comes from the StyleGAN3/StyleGAN-XL lineage. (UNVERIFIED as to its origin.)

### Gaps
- Neither paper reports an ablation of SN on versus off, or of adding R1 to a projected discriminator.

---

## Q3. D update frequency, lazy regularisation, EMA

### Takeaway
Both use **1 D step per G step**. StyleGAN-T runs D then G. Projected GAN runs G then D. StyleGAN-T has no lazy-reg phases. **Projected GAN inherits StyleGAN2-ADA's lazy-reg machinery (`D_reg_interval=16`) even though its Dreg phase is a no-op.** As a side effect, D's Adam lr and β2 are rescaled by 16/17. G EMA in both: `ema_kimg = batch*10/32` with ramp-up 0.05, which gives a per-step β≈0.9978. StyleGAN-T's paper table states "EMA 0.9978".

### Cited Findings
**StyleGAN-T**
- VERIFIED, code: phases are D and G, each with `interval=1`, run in that order per iteration (training_loop.py l.329-331, l.374-375).
- VERIFIED, code, EMA: `c.ema_kimg = c.batch_size * 10 / 32` (train.py l.138). The loop default is `ema_rampup = 0.05` (training_loop.py l.253), with `ema_beta = 0.5 ** (batch_size / max(ema_nimg, 1e-8))` (l.404).
- VERIFIED, paper: "EMA & 0.9978 & 0.9978" for the Lightweight and Full configurations (`all_tables.tex` l.107, Table `tab:arch_base`).
- VERIFIED (computed): with batch 2048, ema_kimg = 640, so β = 0.5^(2048/640000) = 0.99778. This matches 0.9978.

**Projected GAN**
- VERIFIED, code: loop defaults are `G_reg_interval = None` and `D_reg_interval = 16` ([PG_CODE/training/training_loop.py#L113-L114](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/training/training_loop.py#L113)). `train.py` does not override them (grep finds no `reg_interval` in train.py).
- VERIFIED, code, lazy-reg rescaling applied to D: `mb_ratio = reg_interval / (reg_interval + 1)` / `opt_kwargs.lr = opt_kwargs.lr * mb_ratio` / `opt_kwargs.betas = [beta ** mb_ratio for beta in opt_kwargs.betas]` (training_loop.py l.211-214). Phases: `Gboth` (interval 1), `Dmain` (interval 1), `Dreg` (interval 16; returns immediately in the loss).
- VERIFIED (computed): the effective D Adam settings in code are lr = 0.0002·16/17 = **1.882e-4**, β1 = 0, β2 = 0.99^(16/17) = **0.99059**. G keeps lr 0.0002 and β2 0.99.
- VERIFIED, code, EMA: `c.ema_kimg = c.batch_size * 10 / 32` (train.py l.203). Loop default `ema_rampup = 0.05` (training_loop.py l.112). VERIFIED (computed): batch 64 gives ema_kimg = 20 and β = 0.99778.
- VERIFIED, paper: "All models employ exponential moving average for the generator weights" (`app_imp.tex` l.39).

### Inferences
- The D/G lr asymmetry in the Projected GAN code (~6% lower D lr, slightly lower β2) is almost certainly an unintended leftover of the StyleGAN2-ADA loop, not a design choice. The paper says the lrs are equal. (UNVERIFIED as to intent.)

### Gaps
- Neither paper ablates the number of D steps per G step.

---

## Q4. Learning rates, optimizer, betas, epsilon, batch size; are D and G lr equal?

### Takeaway
**StyleGAN-T:** Adam with lr **0.002 for both G and D**, betas (0, 0.99), eps 1e-8, batch **2048** in both paper configs. The lr is 3e-6 for G when only the text encoder is trained. **Projected GAN, paper:** Adam lr **0.0002**, betas (0, 0.99), eps 1e-8, batch **64**, described as one setting for both nets. **Projected GAN, code:** fastgan configs set G = D = 0.0002, but D is effectively 1.88e-4 because of the lazy-reg scaling (Q3). The stylegan2 config uses G 0.002 / D 0.002 (default `--dlr`).

### Cited Findings
**StyleGAN-T**
- VERIFIED, code: `c.G_opt_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', betas=[0, 0.99], eps=1e-8, lr=0.002)` and `c.D_opt_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', betas=[0, 0.99], eps=1e-8, lr=0.002)`. Also `if c.G_kwargs.train_mode == 'text_encoder': c.G_opt_kwargs.lr = 3e-6` ([SGT_CODE/train.py#L111-L114](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/train.py#L111))
- VERIFIED, paper, Table `tab:arch_base` (`all_tables.tex` l.100-106), Lightweight / Full: "Number of GPUs & 8 & 64", "Batch size & 2048 & 2048", "Optimizer & Adam & Adam", "Generator learning rate & 0.002 & 0.002", "Generator Adam betas & (0, 0.99) & (0, 0.99)", "Discriminator learning rate & 0.002 & 0.002", "Discriminator Adam betas & (0, 0.99) & (0, 0.99)".
- VERIFIED, paper, schedule (`all_tables.tex` l.127-145): Lightweight "64x64 for 50 A100 days (25 million iterations)". Full primary phase: 16², 32² and 64² at 450 A100-days each (118k / 78k / 57k iterations); a secondary phase of 190 A100-days (20k iterations); then 128² (10k), 256² (6k) and 512² (3k) iterations. "An iteration corresponds to 2048 real and generated examples."
- VERIFIED, code/README: the per-GPU batch matters because of local BatchNorm: "Be aware that ```--batch-gpu``` is also a hyperparameter as the discriminator uses (local) BatchNorm; We generally recommend ```--batch-gpu``` of 4 or 8." ([README.md l.73](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/README.md))
- VERIFIED, paper, CLIP guidance weight: "0.2 (primary phase), 50 (secondary phase)" (`all_tables.tex` l.108).

**Projected GAN**
- VERIFIED, paper: "For optimization, we always use Adam~\cite{Kingma2015ICLR} with $\beta_1=0, \beta_2=0.99$, and $\epsilon=10^{-8}$." (`app_imp.tex` l.39). "We use the same architecture, learning rate ($0.0002$), batch size ($64$), and hinge loss for all experiments at all resolutions." (`app_imp.tex` l.60)
- VERIFIED, code: `c.G_opt_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', betas=[0,0.99], eps=1e-8)` and the same for D (train.py l.167-168). `--dlr ... default=0.002` (l.145). `c.G_opt_kwargs.lr = (0.002 if opts.cfg == 'stylegan2' else 0.0025) if opts.glr is None else opts.glr` (l.185). For `fastgan`/`fastgan_lite`: `c.G_opt_kwargs.lr = c.D_opt_kwargs.lr = 0.0002` (l.212), which overrides the above.
- VERIFIED, code README example: `--cfg=fastgan ... --gpus=8 --batch=64 --mirror=1 ... --batch-gpu=8` (README l.53-54).
- VERIFIED (computed), see Q3: the effective D lr in code for fastgan is 1.882e-4 and β2 is 0.99059.

### Inferences
- Both works intend equal D and G learning rates. StyleGAN-T uses a 10× higher lr than Projected GAN (0.002 vs 0.0002) at a 32× larger batch (2048 vs 64).

### Gaps
- No lr ablation is reported for the projected discriminators in either paper.

---

## Q5. Discriminator architecture

### Takeaway
**StyleGAN-T:** frozen **DINO ViT-S/16** (timm `vit_small_patch16_224_dino`). Five taps: the patch-embedding output plus the outputs of blocks 2, 5, 8 and 11 (0-indexed, i.e., after blocks 3/6/9/12). Input is always resized to **224** (area interpolation), except that with p=0.5 a random 224 crop is taken when the image is larger than 224. The CLS token is **added to every patch token** and then dropped, giving 196 tokens × 384 ch. There are **5 identical heads**: SN-Conv1d k=1 → local-BN (virtual batch 8) → LReLU(0.2), then a residual [SN-Conv1d k=9, circular padding → local-BN → LReLU], scaled by 1/√2, then SN-Conv1d k=1 to 64 ch. Text conditioning is a **projection**: the CLIP ViT-L/14 text embedding is mapped by an FC layer to 64 dims, then a dot product per token, scaled by 1/√64. **Projected GAN:** frozen **EfficientNet-Lite1 (paper) / tf_efficientnet_lite0 (code)**. 4 feature levels, fixed random **CCM** (1×1 conv, Kaiming init, no activation, expanded channels) and **CSM** (top-down U-Net-like fusion with bilinear ×2 upsampling). **4 independent mini-discriminators** of SN-conv DownBlocks (k4 s2, BN, LReLU 0.2) end at 4×4 logits. Images below 224 are bilinearly upsampled to 224. Class conditioning, if used, is by projection.

### Cited Findings
**StyleGAN-T, paper**
- VERIFIED: "We redesign the discriminator from scratch but retain StyleGAN-XL's key ideas of relying on a frozen, pretrained feature network and using multiple discriminator heads." (`method.tex` l.74)
- VERIFIED: "For the feature network, we choose a \mbox{ViT-S}~\cite{dosovitskiy2020image} trained with the self-supervised DINO objective~\cite{caron2021emerging}. The network is lightweight, fast to evaluate, and encodes semantic information at high spatial resolution~\cite{amir2021deep}. An additional benefit of using a self-supervised feature network is that it circumvents the concern of potentially compromising FID~\cite{kynkaanniemi2022role}." (`method.tex` l.77-78)
- VERIFIED: "This isotropy allows us to use the same architecture for all discriminator heads, which we space equally between the transformer layers. Multiple heads are known to be beneficial \cite{sauer2021projected}, and we use five heads in our design." (`method.tex` l.83-84)
- VERIFIED: "The residual convolution's kernel width controls the head's receptive field in the token sequence. We found that 1D convolutions applied on the sequence of tokens performed just as well as 2D convolutions applied on spatially reshaped tokens, indicating that the discrimination task does not benefit from whatever 2D structure remains in the tokens." (`method.tex` l.87-89)
- VERIFIED: "We use a variant that computes batch statistics on small virtual batches \cite{hoffer2017train}. The batch statistics are not synchronized between devices but are calculated per local minibatch. Furthermore, we do not use running statistics..." (`method.tex` l.97-98)
- VERIFIED, figure caption: "Our discriminator ... processes the intermediate tokens of a DINO-trained vision transformer using 5 identical discriminator heads. Text conditioning is done using projection at the end." (`all_figures.tex` l.90)
- VERIFIED, Table `tab:arch_base`: "Discriminator's feature network & DINO ViT-S/16 & DINO ViT-S/16". "Discriminator head's input feature space size & 384 & 384". "Discriminator head's feature space size at text conditioning & 64 & 64" (`all_tables.tex` l.96-98). Text encoder: "we embed the text prompts using a pretrained CLIP \mbox{ViT-L/14} text encoder" (`method.tex` l.18).
- VERIFIED: "Compared to the StyleGAN-XL discriminator, our simplified redesign is $\sim$2.5$\times$ faster, leading to $\sim$1.5$\times$ faster training." (`method.tex` l.106)

**StyleGAN-T, code** ([networks/discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/networks/discriminator.py))
- VERIFIED: `class DINO(torch.nn.Module): def __init__(self, hooks: list[int] = [2,5,8,11], hook_patch: bool = True)` and `timm.create_model('vit_small_patch16_224_dino', pretrained=True)`. Also `self.model = self.model.eval().requires_grad_(False)` (l.107-116).
- VERIFIED: taps are registered as `pretrained.model.blocks[hooks[i]].register_forward_hook(...)` for `'0'..'3'`, and `if hook_patch: pretrained.model.pos_drop.register_forward_hook(get_activation('4'))`, i.e. the tokens after patch-embed + positional embedding ([networks/vit_utils.py#L130-L135](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/networks/vit_utils.py#L130)).
- VERIFIED, CLS handling: `readout = x[:, 0]` / `return x[:, self.start_index:] + readout.unsqueeze(1)`, followed by `Transpose(1, 2)` (vit_utils.py l.45-46, l.138), giving shape (B, C=384, tokens).
- VERIFIED, resize: `x = F.interpolate(x, self.img_resolution, mode='area')`, then `x = self.norm(x)` with ImageNet mean/std (discriminator.py l.124-125). `img_resolution = patch_embed.img_size[0]` is 224.
- VERIFIED, head: `self.main = nn.Sequential(make_block(channels, kernel_size=1), ResidualBlock(make_block(channels, kernel_size=9)))` (l.85-88). `make_block` = `SpectralConv1d(channels, channels, kernel_size, padding=kernel_size//2, padding_mode='circular')`, `BatchNormLocal(channels)`, `nn.LeakyReLU(0.2, True)` (l.64-75). `ResidualBlock.forward: return (self.fn(x) + x) / np.sqrt(2)` (shared.py l.25-26).
- VERIFIED, local BN: `BatchNormLocal(..., affine=True, virtual_bs=8, eps=1e-5)`. Stats are taken over the virtual group and tokens: `mean = x.mean([1, 3], keepdim=True)` (l.36-55).
- VERIFIED, conditioning: `self.cmapper = FullyConnectedLayer(self.c_dim, cmap_dim)`; `self.cls = SpectralConv1d(channels, cmap_dim, kernel_size=1, padding=0)`; `out = (out * cmap).sum(1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))`, with `cmap_dim: int = 64` (l.79-104). The D receives the frozen CLIP text embedding `c_enc` (loss.py l.92, 97). `D = ...construct_class_by_name(c_dim=G.c_dim, ...)` (training_loop.py l.300).
- VERIFIED, number of heads: `for i in range(self.dino.n_hooks): heads += [str(i), DiscHead(self.dino.embed_dim, c_dim)]`, with `n_hooks = len(hooks) + int(hook_patch)` = 5 (l.108-109, 139-142).
- VERIFIED, frozen feature net kept in eval mode: `def train(self, mode=True): self.dino = self.dino.train(False)` (l.144-147), and `phase.module.dino.requires_grad_(False)` in the D phase (training_loop.py l.227-228).
- VERIFIED: before D, images larger than the generator resolution are area-downsampled: `if img.size(-1) > self.G.img_resolution: img = F.interpolate(img, self.G.img_resolution, mode='area')` (loss.py l.73-74).

**Projected GAN, paper**
- VERIFIED: "We obtain features from four layers $L_l$ of a pretrained feature network $F$ at resolutions ($L_1=64^2, L_2=32^2, L_3=16^2, L_4=8^2$). We associate a separate discriminator $D_l$ with the features at layer $L_l$ ... We observe better performance if all discriminators output logits at the same resolution ($4^2$). Accordingly, we use fewer down-sampling blocks for lower resolution inputs." (`sec_method.tex` l.44-50)
- VERIFIED, CCM: "A 1$\times$1 convolution with an equal number of output and input channels is a generalization of a permutation ... we find that more output channels lead to better performance ... We therefore randomly initialize the weights of the convolutional layer via Kaiming initialization ... Note that we do not add any activation functions." "Common to both strategies is that they mix features using differentiable random projections which are fixed, \ie, after random initialization, the parameters of these layers are not trained." (`sec_method.tex` l.58, 70-75)
- VERIFIED, CSM: "CSM extends CCM with random 3$\times$3 convolutions and bilinear upsampling, yielding a U-Net ... we only use a single convolutional layer at each scale." (`sec_method.tex` l.87-88). Appendix: "The lower-resolution feature is passed through a residual 3x3 convolution block; the higher-resolution feature is added, followed by a second residual block and bilinear upsampling, followed by a 1x1 convolution." (`app_imp.tex` l.69)
- VERIFIED: "In the following, we thus use EfficientNet-Lite1 as our feature network." (`sec_ablations.tex` l.99). "For all EfficientNets and ResNets, we use features at spatial resolutions $r=\{64^2, 32^2, 16^2, 8^2\}$, for DeiT and ViT, we use layers $l = \{3, 6, 9, 12\}$." (`app_imp.tex` l.68)
- VERIFIED, D blocks: "A DownBlock consists of a convolution with k size $k=4$ and stride $s=2$, BatchNorm, and LeakyReLU with a slope of 0.2." Table `tab:disc_arch`: D_L1 = DB(c1→64), DB(64→128), DB(128→256), DB(256→512), Conv(512→1, k=4). D_L2 = 3 DBs (c2→128→256→512) + Conv. D_L3 = 2 DBs (c3→256→512) + Conv. D_L4 = DB(c4→512) + Conv (`app_imp.tex` l.71-82).

**Projected GAN, code**
- VERIFIED: `model = timm.create_model('tf_efficientnet_lite0', pretrained=True)` ([pg_modules/projector.py#L63](https://github.com/autonomousvision/projected-gan/blob/e1c246b8bdce4fac3c2bfcb69df309fc27df9b86/pg_modules/projector.py#L63)). **This conflicts with the paper's "EfficientNet-Lite1".**
- VERIFIED: stages are `layer0 = conv_stem, bn1, act1, blocks[0:2]`, `layer1 = blocks[2:3]`, `layer2 = blocks[3:5]`, `layer3 = blocks[5:9]` (projector.py l.35-38).
- VERIFIED: the code comment says "Interestingly, the best results are achieved by fixing this to 256, ie., we use the same number of down blocks per discriminator independent of the dataset resolution", followed by `im_res = 256` (projector.py l.67-70).
- VERIFIED, CCM: `nn.Conv2d(in_channels[i], out_channels[i], kernel_size=1, stride=1, padding=0, bias=True)`, with `out_channels = [cout, cout*2, cout*4, cout*8] if expand` (projector.py l.9-14). Config: `cout = 64`, `expand = True`, `proj_type = 2`, `num_discs = 4` (train.py l.244-247). CCM output channels are therefore 64/128/256/512.
- VERIFIED, CSM in code: `FeatureFusionBlock` = optional add of the skip input, then `nn.functional.interpolate(output, scale_factor=2, mode="bilinear", align_corners=self.align_corners)`, then `self.out_conv` = `nn.Conv2d(features, out_features, kernel_size=1, ...)` (blocks.py l.221-247). **The released code has no 3×3 residual conv blocks in CSM. Only add, upsample and 1×1 conv. This conflicts with the paper's description.** CSM output channels are `[cout, cout, cout*2, cout*4]` = 64/64/128/256 (projector.py l.28).
- VERIFIED, frozen feature net and projections: `if phase.name in ['Dmain', 'Dboth', 'Dreg']: phase.module.feature_network.requires_grad_(False)` (training_loop.py l.298-299). `feature_network` contains both the EfficientNet and the random CCM/CSM `scratch` (projector.py l.108). `self.feature_network = self.feature_network.train(False)` (discriminator.py l.169).
- VERIFIED, resize: `interp224=(c.training_set_kwargs.resolution < 224)` (train.py l.240) and `x = F.interpolate(x, 224, mode='bilinear', align_corners=False)` (discriminator.py l.180-181).
- VERIFIED, mini-D: `channel_dict = {4: 512, 8: 512, 16: 256, 32: 128, 64: 64, 128: 64, 256: 32, ...}`. Down blocks run `while start_sz > end_sz` with `end_sz=8`. Final layer: `conv2d(nfc[end_sz], 1, 4, 1, 0, bias=False)`. `DownBlock` = `conv2d(in, out, 4, 2, 1)`, `NormLayer` (= `nn.BatchNorm2d`), `nn.LeakyReLU(0.2)` (discriminator.py l.15-49; blocks.py l.27-31, 173-181). Separable convs are used only for `--cfg=stylegan2` (`use_separable_discs = True`, train.py l.207); `fastgan` uses `False` (l.213).
- VERIFIED, conditional variant: `SingleDiscCond` uses `nn.Embedding(c_dim, 128)` → Linear → 64, and `out = (out * cmap).sum(dim=1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))` (discriminator.py l.96-109).
- VERIFIED: no `SyncBatchNorm` conversion appears anywhere in `training/`, `train.py` or `pg_modules/` (grep). StyleGAN-T's paper nonetheless says "\citet{sauer2021projected} use synchronous BatchNorm" (`method.tex` l.94).

### Inferences
- In Projected GAN with 224-px input, EfficientNet stage resolutions are 56/28/14/7. After CSM ×2 upsampling they are 112/56/28/14. The number of down blocks is computed from the fixed 256 assumption (128/64/32/16 → 8), i.e. 4/3/2/1 blocks. That yields 7×7 maps and then 4×4 logits after the k=4 valid conv, consistent with the paper's "$4^2$". (UNVERIFIED: my own shape arithmetic from the verified code.)
- StyleGAN-T's per-head logit count is 196 tokens at 224 input (14×14 patches), so 5×196 = 980 hinge terms per image. (UNVERIFIED arithmetic.)
- StyleGAN-T's design never upsamples 64-px images with anything smarter than `area` interpolation. For upsampling, `area` behaves like nearest-neighbour replication. (UNVERIFIED characterisation of PyTorch `area` mode when upsampling.)

### Gaps
- The StyleGAN-T paper does not give the kernel size 9 or the virtual batch size 8. Those come only from the code.
- I did not check the StyleGAN-XL code that both papers reference.

---

## Q6. Augmentations on D inputs (DiffAugment policy, probability, crops/resizing)

### Takeaway
Both apply **DiffAugment `'color,translation,cutout'`** to **every** real and fake image before the feature network. There is no probability gate and no ADA. Each op is applied to every sample with random per-sample parameters. Defaults: brightness ±0.5, saturation ×[0,2], contrast ×[0.5,1.5], translation up to 1/8 of the image size (zero-padded), cutout of a square with 0.2× side length. StyleGAN-T additionally takes **random 224 crops with p=0.5** when the image is larger than 224, and otherwise area-resizes to 224. Projected GAN bilinearly upsamples to 224 when the resolution is below 224. Projected GAN reports that augmentation is **required** for SOTA and that **ADA is unnecessary**.

### Cited Findings
**StyleGAN-T**
- VERIFIED, paper: "We apply differentiable data augmentation \cite{zhao2020differentiable} with default parameters before the feature network in the discriminator. We use random crops when training at a resolution larger than 224$\times$224 pixels (\mbox{ViT-S} training resolution)." (`method.tex` l.101-102)
- VERIFIED, code: `if self.diffaug: x = DiffAugment(x, policy='color,translation,cutout')`. Then `if x.size(-1) > self.dino.img_resolution and np.random.random() < self.p_crop: x = RandomCrop(self.dino.img_resolution)(x)`, with `p_crop: float = 0.5`. The default is `diffaug: bool = True` (discriminator.py l.131, 154-162). The crop decision is one coin flip per forward call, i.e. per batch, not per sample (l.161).
- VERIFIED, code, DiffAugment ops: `AUGMENT_FNS = {'color': [rand_brightness, rand_saturation, rand_contrast], 'translation': [rand_translation], 'resize': [rand_resize], 'cutout': [rand_cutout]}`. `rand_translation(x, ratio=0.125)`, `rand_cutout(x, ratio=0.2)`. Brightness `x + (rand - 0.5)`, saturation factor `rand * 2`, contrast factor `rand + 0.5` ([training/diffaug.py](https://github.com/autonomousvision/stylegan-t/blob/36ab80ce76237fefe03e65e9b3161c040ae888e3/training/diffaug.py) l.48-119). `resize` is defined but not used in the D policy.
- VERIFIED, code: no x-flips: `d_kwargs = dnnlib.EasyDict(path=data, xflip=False, use_labels=True)` (train.py l.44).

**Projected GAN**
- VERIFIED, paper: "We found that discriminator augmentation ... consistently improves the performance of all methods, and is required to reach state-of-the-art performance. We leverage differentiable data-augmentation \cite{Zhao2020NeurIPS} which we found to yield the best results in combination with the FastGAN generator." (`sec_ablations.tex` l.63-64)
- VERIFIED, paper: "We employ differentiable augmentation~\cite{Zhao2020NeurIPS} of color, translation, and cutout." (`app_imp.tex` l.66)
- VERIFIED, code: `if self.diffaug: x = DiffAugment(x, policy='color,translation,cutout')` and `diffaug=True` in train.py (discriminator.py l.177-178; train.py l.239). Same op definitions: `AUGMENT_FNS = {'color': [...], 'translation': [rand_translation], 'cutout': [rand_cutout]}`, `rand_translation(x, ratio=0.125)`, `rand_cutout(x, ratio=0.2)` (pg_modules/diffaug.py l.39, 55, 72-76).
- VERIFIED, paper: "This observation coincides with the finding that adaptive augmentation is unnecessary for Projected GANs as the logits are already stable." (`app_exp.tex` l.84). For baselines: "For each model, we ran two kinds of data augmentation: differentiable data-augmentation and adaptive discriminator augmentation. We select the better performing augmentation strategy per model." (`sec_experiments.tex` l.11)
- VERIFIED, code: dataset x-flips are optional, `--mirror ... default=False` (train.py l.137). The README example uses `--mirror=1`.

### Inferences
- In both codes DiffAugment runs at the generator's native resolution, before resizing to 224. With 64-px images, a cutout covers about 13×13 px, which becomes about 45×45 px after upsampling to 224. (UNVERIFIED arithmetic.)

### Gaps
- Neither paper ablates individual DiffAugment ops for the projected discriminator.

---

## Q7. D overfitting / saturation; why projected D need no R1; feature-network ablations (numbers)

### Takeaway
Projected GAN says a **naive** pretrained-feature D "dominates" and causes vanishing generator gradients. The fix is multi-scale independent heads plus random CCM/CSM projections. The authors then show that the signed real logits **stay constant** (no overfitting). The RGB baseline's signed logits steadily rise. They take this as the reason ADA and extra regularisation are unnecessary. Feature-network study on LSUN-Church 256², 10M images, FID: **EfficientNet-lite0 2.53, lite1 1.65, lite2 1.69, lite3 1.79, lite4 2.35; R18 4.16; R50 4.40; R50-CLIP 3.80; DeiT 2.46; ViT(-Base) 12.38**. "no correlation with ImageNet accuracy". A random F gives a relative FID of 11.03. Training F or the projections hurts. StyleGAN-T reports no overfitting or saturation analysis.

### Cited Findings
**Projected GAN**
- VERIFIED: "we confirm that a na\"ive application of this idea does not lead to state-of-the-art results (\secref{sec:ablation}) as strong pretrained features enable the discriminator to dominate the two-player game, resulting in vanishing gradients for the generator~\cite{Arjovsky2017ICLR}." (`sec_intro.tex` l.34)
- VERIFIED: "We observe that features at deeper layers are significantly harder to cover ... We hypothesize that a discriminator can focus on a subset of the feature space while wholly disregarding other parts. This problem might be especially prominent in the deeper, more semantic layers. Therefore, we propose two different strategies to dilute prominent features, encouraging the discriminator to utilize all available information equally." (`sec_method.tex` l.55-57)
- VERIFIED: "We also observed that the signed real logits of the discriminator remain at the same level throughout training (see Appendix). Stable signed logits indicate that the discriminator does not suffer from overfitting." (`sec_experiments.tex` l.63)
- VERIFIED: "\figref{fig:signed_logits} shows that the logits of the RGB baseline steadily increase throughout training, whereas the logits remain mostly constant for Projected GAN training. This observation coincides with the finding that adaptive augmentation is unnecessary for Projected GANs as the logits are already stable." The figure setup: "we project through $F$ and train with up to four discriminators; we leave the augmentation probability constant." (`app_exp.tex` l.74, 84)
- VERIFIED, Table `tab:frechet` (LSUN-Church 256², 1M images, EfficientNet-Lite1, values relative to a single-RGB-D baseline, so lower is better and >1 is worse than RGB). rel-FID: No projection, D on L1: 0.66; L1,L2: **0.53**; L1–L3: 0.90; L1–L4: 1.15; L2–L4: 1.99; L3,L4: 3.46; L4 only: 5.08; perceptual D: 2.73. CCM: L1 0.59; L1,L2 **0.48**; L1–L3 0.67; L1–L4 0.77; perceptual 4.77. CCM+CSM: L1 0.44; L1,L2 0.31; L1–L3 0.29; L1–L4 **0.24**; perceptual 2.13. (`sec_ablations.tex` l.14-40)
- VERIFIED: "Surprisingly, adding discriminators at deep layers hurts performance. We conclude that these more semantic features do not respond well to direct adversarial losses." (`sec_ablations.tex` l.75-76). "When adding CSM ... the best performance is now obtained by combining all four discriminators." (l.87-88)
- VERIFIED: "We remark that integrating the original image, via an independent discriminator or CCM or CSM always resulted in worse performance. This failure suggests that na\"ively combining non-projected with projected adversarial optimization impairs training dynamics." (`sec_ablations.tex` l.89)
- VERIFIED, Table `tab:pretrained_study` (LSUN-Church, CCM+CSM, 4 Ds, 10M images). Params (M): lite0 2.96, lite1 3.72, lite2 4.36, lite3 6.42, lite4 11.15, R18 11.18, R50 23.51, R50-CLIP 23.53, DeiT 92.36, ViT 317.52. IN top-1: 75.48, 76.64, 77.47, 79.82, 81.54, 69.75, 79.04, N/A, 85.42, 85.16. **FID: 2.53, 1.65, 1.69, 1.79, 2.35, 4.16, 4.40, 3.80, 2.46, 12.38.** (`sec_ablations.tex` l.109-114). The method text names the transformers as "a vision transformer architecture (ViT-Base) ... and its efficient follow-up (DeiT-small distilled)" (`sec_method.tex` l.98). The table's 92.36M parameters for "DeiT" do not obviously match DeiT-small; that is the paper's own inconsistency, not resolved here.
- VERIFIED: "Surprisingly, we find that there is no correlation with ImageNet accuracy. On the contrary, we observe lower FIDs for smaller models (\eg, EfficientNets-lite). This observation indicates that a more \textit{compact} representation is beneficial ... R50-CLIP slightly outperforms its R50 counterpart, indicating that ImageNet features are not required to achieve low FID." (`sec_ablations.tex` l.94-97)
- VERIFIED, Table `tab:add_experiments` (relative FID, 1M images, Lite1). Random F 11.03 vs pretrained F 1.15 (no projection). CCM: Feature Norm 1.27, CCM-rotation 1.27, CCM-Kaiming 0.77. CCM+CSM: Denoising-AE-pretrained projections t0 0.24, t1 0.37, t2 0.44, t3 0.59. "Train F, Train P_rand 3.09; Fixed F, Train P_rand 0.97; Fixed F, Fixed P_rand 0.24". "training any part of the projection results in worse performance." (`app_exp.tex` l.14-32, 66)
- VERIFIED: "Interestingly, the Projected GAN latent space appears to be very volatile ... We hypothesize that this induced volatility might be due to the discriminator providing more \textit{semantic} feedback compared to conventional RGB losses." (`sec_experiments.tex` l.60-61)
- VERIFIED, failure modes linked to the classifier features: "floating heads" on AFHQ. "This hypothesis follows from the fact that we used image classification models for the projection..." On FFHQ: "poor-quality samples with wrong proportions and artifacts, even at state-of-the-art FID" (`sec_discussion.tex`).

**StyleGAN-T**
- VERIFIED, absence: the paper contains no discussion of D overfitting, signed logits, saturation or R1 (grep of all .tex).
- VERIFIED, the only discriminator ablation: Table `tab:ablation` (lightweight config: CC12M, 64×64), zero-shot FID30k / CLIP score. StyleGAN-XL 51.88 / 5.58; New generator 45.10 / 6.02; **New discriminator 26.77 / 9.78**; + L_CLIP 20.52 / 11.72 (`all_tables.tex` l.9-12). Text: "these changes significantly improve FID and CLIP score by further $\sim$40\%. This considerable improvement indicates that a well-designed discriminator is critical when dealing with highly diverse datasets." (`method.tex` l.104-105)

### Inferences
- Projected GAN's argument for "no R1" is empirical. They report stable signed logits and good FID with SN + DiffAugment. There is no theoretical argument for dropping R1. Their Theorem 1 only covers consistency in the projected space. (UNVERIFIED characterisation.)
- On LSUN-Church, plain ViT-Base was by far the worst projected feature network (FID 12.38). This is relevant context for later work such as StyleGAN-T choosing a *self-supervised* ViT-S (DINO), with 1D-conv heads on tokens and no CCM/CSM. StyleGAN-T itself gives no comparison. (UNVERIFIED link.)

### Gaps
- Projected GAN does not report how far the signed logits sit from 0 numerically. They appear only in a figure I did not view, `appendix/signed_logits_cropped.pdf`.
- Neither paper tests DINO features inside Projected GAN.

---

## Q8. Combinations of DINO with other backbones; DINO vs CLIP features

### Takeaway
**StyleGAN-T reports no ablation of DINO versus CLIP (or other) discriminator features, and no multi-backbone combination.** It uses DINO ViT-S/16 alone and replaces StyleGAN-XL's two-backbone D (DeiT-M + EfficientNet). The only reported number is the lump "New discriminator" row (FID 51.88/45.10 → 26.77). Projected GAN's backbone study has no DINO entry. It compares EfficientNet-lite0–4, R18, R50, R50-CLIP, DeiT and ViT, one at a time. It reports that adding a raw-RGB discriminator to the projected ones always hurt.

### Cited Findings
- VERIFIED: StyleGAN-XL, the starting point, used two backbones: "multiple discriminator heads operate on feature projections~\cite{sauer2021projected} from two frozen, pretrained feature extraction networks: \mbox{DeiT-M}~\cite{touvron2021deit} and EfficientNet~\cite{tan2019efficientnet}. Their outputs are fed through randomized cross-channel and cross-scale mixing modules. This results in two feature pyramids with four resolution levels each that are then processed by eight discriminator heads." ([SGT-paper](https://arxiv.org/abs/2301.09515), `background.tex` l.8-10)
- VERIFIED: StyleGAN-T's choice of DINO is justified qualitatively only ("lightweight, fast to evaluate, ... semantic information at high spatial resolution", "circumvents the concern of potentially compromising FID"). `method.tex` l.77-78; see Q5 for the full quote.
- VERIFIED: the CLIP image encoder appears only in the **generator** guidance loss, not in D: `gen_img_features = self.clip.encode_image(gen_img.add(1).div(2))` / `clip_loss = self.spherical_distance(gen_img_features, c_enc).mean()` (SGT loss.py l.126-127). CLIP *text* embeddings condition D via projection (Q5).
- VERIFIED: the StyleGAN-T limitations section says: "In this context, the conditioning mechanism in the discriminator may also be worth revisiting." (`limitations.tex` l.10)
- VERIFIED, Projected GAN: "R50-CLIP slightly outperforms its R50 counterpart" (3.80 vs 4.40 FID). Integrating the raw image alongside projected features "always resulted in worse performance" (`sec_ablations.tex` l.89, 97, 114).

### Inferences
- If a DINO+X combination is being considered, neither of these works supports it directly. StyleGAN-XL combined DeiT-M with EfficientNet; StyleGAN-T moved to a single DINO backbone and got the large "New discriminator" gain. But that row also changed the heads, normalisation and conditioning, so the backbone effect is not isolated. (UNVERIFIED interpretation.)

### Gaps
- No source here gives a DINO-vs-CLIP discriminator-feature comparison. It would have to come from other works, for example later StyleGAN-T follow-ups or ADD/LADD (out of scope for this note).

---

## Q9. Statements relating discriminator strength / overfitting to the generator

### Takeaway
Projected GAN makes the most explicit claims. Strong pretrained features let D dominate and starve G of gradient. Deep, semantic layers "do not respond well to direct adversarial losses". Random projections make D use all features and give better generator feedback. Semantic feedback makes G's latent space volatile but speeds convergence. StyleGAN-T says a well-designed D is "critical" for diverse data. It also says the CLIP guidance strength (generator side) must be limited, but makes no claim about D strength.

### Cited Findings
- VERIFIED, PG: "strong pretrained features enable the discriminator to dominate the two-player game, resulting in vanishing gradients for the generator" (`sec_intro.tex` l.34).
- VERIFIED, PG: "On closer inspection, the discriminator's task is two-fold: First, it projects the real and fake samples into a meaningful space, \ie, it learns a representation of the input space. Second, it discriminates based on this representation. Unfortunately, training the discriminator jointly with the generator is a notoriously hard task." (`sec_intro.tex` l.22-24)
- VERIFIED, PG: "CCM moderately decreases the FDs across all settings, confirming our hypothesis that mixing channels results in better feedback for the generator." (`sec_ablations.tex` l.86)
- VERIFIED, PG: "Such semantic feedback could introduce more stochasticity during training which in turn improves convergence and performance." (`sec_experiments.tex` l.62). "Remarkably, \textit{Projected FastGAN} reaches the previously best FID of StyleGAN2 after experiencing only 1.1 M images as compared to 88 M of StyleGAN2." (l.54)
- VERIFIED, PG: "In terms of generators, StyleGAN is more challenging to tune and does not profit as much from projected training." (`sec_discussion.tex`)
- VERIFIED, SGT: "This considerable improvement indicates that a well-designed discriminator is critical when dealing with highly diverse datasets." (`method.tex` l.105)
- VERIFIED, SGT (generator-side guidance, not D): "overly strong CLIP guidance during training impairs FID, as it limits the distribution diversity and ultimately starts introducing image artifacts." (`method.tex` l.135-136). "guidance is helpful only up to 64$\times$64 pixel resolution" (l.139). Also: "Guidance via CLIP loss is vital for good text alignment, but high guidance strength results in image artifacts." (`limitations.tex` l.8)
- VERIFIED, SGT: deep generators collapse without residual/normalised blocks: "a significant increase in the generator's depth leads to an early mode collapse in training" (`method.tex` l.44). This is a statement about the generator, not D.

### Inferences
- Both recipes control D strength with architecture: frozen features, heads that are shallow (SGT: 2 conv layers; PG: 1–4 DownBlocks), SN on every trainable conv, and BN/local-BN. They also rely on full-strength DiffAugment. Neither uses gradient penalties. (UNVERIFIED synthesis.)

### Gaps
- Neither paper quantifies D accuracy or gradient norms reaching G. The Projected GAN "vanishing gradients" claim is backed by FID tables and a citation to Arjovsky 2017, not by a direct gradient measurement.

---

### Discrepancies between paper and code (summary, all VERIFIED from the quotes above)
1. **PG backbone:** the paper uses "EfficientNet-Lite1" (`sec_ablations.tex` l.99); the code uses `tf_efficientnet_lite0` (projector.py l.63).
2. **PG CSM:** the paper describes "residual 3x3 convolution block[s]" (`app_imp.tex` l.69) and "random 3×3 convolutions" (`sec_method.tex` l.87); the code's `FeatureFusionBlock` is add + bilinear ×2 + 1×1 conv only (blocks.py l.221-247).
3. **PG D lr:** the paper uses one lr of 0.0002 for both; in the code, D is effectively 1.882e-4 with β2 0.99059 because of the leftover lazy-reg rescaling (`D_reg_interval = 16`, training_loop.py l.114, 211-214).
4. **SGT blur:** the code blurs all D inputs with σ fading 32→0 over 1000 kimg by default (train.py l.76-77); the paper does not mention it.
5. **SGT generator residual blocks:** the paper table gives 3 (lightweight) / 4 (full) residual blocks per generator block (`all_tables.tex` l.92); the code's `lite`/`full` presets use `num_res_blocks=2` / `3` (train.py l.103-104). This is about G, not D, and is noted only for completeness.
6. **SGT schedule wording:** the lightweight row says "(25 million iterations)" while the caption defines an iteration as 2048 examples. The code default is `--kimg 25000` (25M images). The paper's wording is likely loose (UNVERIFIED).
