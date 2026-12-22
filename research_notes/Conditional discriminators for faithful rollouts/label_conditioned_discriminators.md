# Label-conditioned GAN discriminators: how the label enters D, mismatched pairs, effects on mode collapse and faithfulness

Method / tagging convention. VERIFIED = I read the wording in the primary paper (arXiv HTML/ar5iv full text, fetched 2026-12-14) or in the official code (raw GitHub, default branch as of 2026-12-14; line numbers refer to that version, not a pinned commit). UNVERIFIED = recalled, inferred, or not located in a primary source. Quotes are exact unless marked as paraphrase. The context (our DMD + unconditional frozen-VGG RpGAN with R1/R2, 7 coarse caption-derived scene labels, park rides drifting toward building panels) is used only in the Inferences subsections.

---

## Q1. Projection discriminator (Miyato & Koyama, ICLR 2018): formula, why it beats concat and AC-GAN, results

### Takeaway
Projection D = unconditional score psi(phi(x)) plus an inner product y^T V phi(x) between a learned label embedding and the pooled D features. It comes from writing the optimal D as log q(x|y)/p(x|y) and assuming the class posterior is log-linear in phi(x). On ImageNet it beat hidden-layer concat (intra-FID 103.1 vs 141.2) and AC-GAN (260.0; AC-GAN collapsed). BigGAN uses the same head (code line 403). StyleGAN2-ADA, StyleGAN-XL and StyleGAN-T use a variant with only the projection term and no separate psi term.

### Cited Findings
- VERIFIED, formula (Sec. 2, Eq. 3): "f(x,y;θ) := f1(x,y;θ) + f2(x;θ) = yᵀVφ(x;θΦ) + ψ(φ(x;θΦ);θΨ), where V is the embedding matrix of y, φ(·,θΦ) is a vector output function of x, and ψ(·,θΨ) is a scalar function". For one-hot y=c this reduces to f(x,y=c) := v_cᵀφ(x) + ψ(φ(x)) (Sec. 3). The derivation splits the optimal D into "the sum of two log likelihood ratios" r(y|x) + r(x) and assumes p(y|x) and q(y|x) are log-linear softmaxes on the same φ(x). The normalisers are folded into ψ. — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, rationale vs concat (Sec. 3): "Most notably, this formulation introduces the label information via an inner product, as opposed to concatenation." Also: "incorporation of the conditional information by concatenation is rather arbitrary and can possibly include into the pool of candidate functions some sets of functions for which it is difficult to find a logical basis." The same form is derived for "unimodal continuous distributions p(y|x)" (Gaussian with shared precision), so it is not limited to one-hot labels. — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, rationale vs AC-GAN (Sec. 4): "these ways of using auxiliary classifier may unwittingly encourage the generator to produce images that are particularly easy for the auxiliary classifier to classify, and deviate the final p(x|y) from the true q(x|y)." — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, experimental controls (Sec. 5.1): concat baseline = same network with the projection layer removed and "the spatially replicated embedded conditional vector y [concatenated] to the output of third ResBlock". Footnote: "hidden concatenation is better than input concatenation in terms of the inception scores" (Appendix Table 3). The AC-GAN baseline put the softmax classifier on the same shared trunk. — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, results (Table 1, ImageNet 128px, 450K iterations): AC-GANs IS 28.5±.20, intra-FID 260.0; concat IS 21.1±.35, intra-FID 141.2; projection IS 29.7±.61, intra-FID 103.1; projection at 850K iterations IS 36.8±.44, intra-FID 92.4. "AC-GANs collapsed prematurely before the completion of 450K iterations, so we reported the result from the peak of its performance (80K iterations)." — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, diversity and collapse (Sec. 5.1): "AC-GANs can generate easily recognizable (i.e classifiable) images, but at the cost of losing diversity". "The GANs with the concat discriminator also suffered from mode-collapse for some classes (see Figure 8)." Where concat beats projection on a class "it only wins by a slight margin". Intra-FID is FID computed per class. "When the set of generated examples have collapsed modes, the trace of C_py becomes small and the trace term itself becomes large." — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, super-resolution (Sec. 5.2 / Intro): projection-cGAN SR outputs were "more discriminative in terms of the accuracy of the label classifier than the cGANs based on concatenation, as well as the bilinear and the bicubic method". This is a per-class faithfulness result, measured by classifier accuracy on outputs. — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, official code `dis_models/snresnet.py`:
  - L22: `self.l_y = SNEmbedID(n_classes, ch * 16)`, a spectrally normalised embedding.
  - L33–37: global sum-pool, then `output = self.l7(h)` (the ψ term), then `output += F.sum(w_y * h, axis=1, keepdims=True)`.
  - The concat baseline `SNResNetConcatDiscriminator` (L40–74) broadcasts a 128-d embedding spatially and concatenates it after block3 (L60–67).
  - [sngan_projection/snresnet.py](https://github.com/pfnet-research/sngan_projection/blob/master/dis_models/snresnet.py#L22-L67)
- VERIFIED, BigGAN: D gets class info "with projection (Miyato & Koyama, 2018)" (Sec. 3). Code `BigGAN.py`: L352–353 `self.embed = self.which_embedding(self.n_classes, self.arch['out_channels'][-1])`; L401–403 `out = self.linear(h)` then `out = out + torch.sum(self.embed(y) * h, 1, keepdim=True)`. — [Brock et al. 2019](https://arxiv.org/abs/1809.11096); [BigGAN-PyTorch BigGAN.py](https://github.com/ajbrock/BigGAN-PyTorch/blob/master/BigGAN.py#L352-L403)
- VERIFIED, a known failure of projection D:
  - ContraGAN (intro): "GANs with the projection discriminator have overfitting issues, which lead to the collapse of adversarial training". — [Kang & Park 2020](https://arxiv.org/abs/2006.12681)
  - BigGAN Sec. 4.2: D "is indeed memorizing the training set". Training accuracy is "consistently above 98%" while validation accuracy is "in the range of 50-55%". — [Brock et al. 2019](https://arxiv.org/abs/1809.11096)

### Inferences
- Under the optimal-D view, the label term y^T V phi(x) estimates log q(y|x) − log p(y|x): how much more "class-y-like" real x is than generated x. A green ride whose rollout grows building panels would get a lower green-logit than real green frames. The generator gradient then pushes those features back toward green-typical features, which is the per-class pull our unconditional D lacks. This is an inference from the derivation, not something reported for video.
- With a frozen VGG trunk this is a cheap change: one learned 7×C embedding table dotted with the pooled features, added to the existing logit. Our existing RpGAN logit can stay as the psi term.

### Gaps
- Miyato & Koyama only test about 1000 fine classes (ImageNet) and CIFAR. I found no projection-D study with a few coarse, heterogeneous classes.

---

## Q2. AC-GAN: auxiliary classifier, documented failure (easily classifiable samples, low intra-class diversity), fixes (TAC-GAN, ContraGAN, ReACGAN, ADC-GAN)

### Takeaway
AC-GAN adds a class-prediction head to D and trains G to maximise the class log-likelihood. TAC-GAN proves that this objective drops the −H_Q(Y|X) term. With it gone, when classes overlap in support, G converges to a degenerate solution where each class sits inside the classifier's decision region. The result is stereotyped, low-diversity samples. The fixes are:
- add a twin classifier (TAC-GAN);
- make the classifier generator-aware (ADC-GAN);
- replace data-to-class with data-to-data contrastive terms (ContraGAN, ReACGAN), plus feature normalisation to stop early collapse.

### Cited Findings
- VERIFIED, AC-GAN objective (Sec. 3): "The objective function has two parts: the log-likelihood of the correct source, L_S, and the log-likelihood of the correct class, L_C." "D is trained to maximize L_S + L_C while G is trained to maximize L_C − L_S." ImageNet results used "an ensemble of 100 AC-GANs, each trained on a 10-class split". Sec. 4.6 studies class splits; the paper says "a high number of classes is what makes ImageNet synthesis difficult for GANs". Diversity was measured by within-class MS-SSIM: "847 [of 1000 classes] have mean sample MS-SSIM scores below that of the maximum MS-SSIM for the training data" (Sec. 4.3). — [Odena et al. 2017](https://arxiv.org/abs/1610.09585)
- VERIFIED, failure (TAC-GAN abstract and Sec. 2.2): "the diversity of the generated samples by AC-GAN tends to decrease as the number of classes increases". "the auxiliary classifier in AC-GAN imposes perfect separability, which is disadvantageous when the supports of the class distributions have significant overlap." "AC-GAN ignores −H_Q(Y|X) and only minimizes (c) when updating G". Theorem 1: even with P_X = Q_X, AC-GAN "tends to generate data in which Y is deterministically related to X … the generated images for each class are confined by the regions induced by the decision boundaries of the auxiliary classifier C … and reduces the distributional support of each class." — [Gong et al. 2019, TAC-GAN](https://arxiv.org/abs/1907.02690)
- VERIFIED, TAC-GAN fix (Sec. 2.3): a twin classifier C^mi is trained on fake pairs only, and G plays adversarially against it. This estimates the missing conditional-entropy term. Minimising −H_Q(Y|X) "is equivalent to minimizing (1) the mutual information between Y and X and (2) the JSD between the conditional distributions". The theory assumes a uniform label prior; footnote: "If the dataset is imbalanced, we can apply biased batch sampling to enforce this condition." — [Gong et al. 2019](https://arxiv.org/abs/1907.02690)
- VERIFIED, ContraGAN: the 2C (conditional contrastive) loss adds data-to-data relations to the data-to-class relations used by AC-GAN and ProjGAN. Reported to improve "state-of-the-art-models by 7.3% and 7.7% on Tiny ImageNet and ImageNet" (FID) and to "relieve the overfitting of the discriminator". It also notes "The ACGAN is known to be unstable when the number of classes increases". — [Kang & Park 2020, ContraGAN](https://arxiv.org/abs/2006.12681)
- VERIFIED, ReACGAN:
  - Problem (abstract): ACGAN "tends to generate easily classifiable samples with a lack of diversity", and "gradient exploding in the classifier can cause an undesirable collapse in early training, and projecting input vectors onto a unit hypersphere can resolve the problem" (Sec. 3.1).
  - Mechanism: "Once the early-training collapse occurs, ACGAN training concentrates on classifying categories of images instead of discriminating the authenticity".
  - D2D-CE loss (Sec. 3.2): it replaces the other-class proxies in the softmax denominator with in-batch negatives, uses a false-negative mask for same-label samples, and adds margins m_p (easy positive) and m_n (easy negative).
  - Reported FID gains: 2.5%, 15.8%, 5.1% and 14.5% on CIFAR10, Tiny-ImageNet, CUB200 and ImageNet.
  - [Kang et al. 2021, ReACGAN (NeurIPS)](https://arxiv.org/abs/2111.01118)
- VERIFIED, ADC-GAN: AC-GAN "suffers from the problem of low intra-class diversity of the generated samples". The fix is a classifier that is "trained to distinguish between the real and generated data while recognizing their class-labels", which makes it "generator-aware". — [Hou et al. 2022, ADC-GAN (ICML)](https://arxiv.org/abs/2107.10060)
- VERIFIED: label-noise papers also cite AC-GAN's "tends to lose diversity through a side effect of generating recognizable (i.e., classifiable) images" when motivating classifier-free variants. — [Kaneko et al. 2019](https://arxiv.org/abs/1811.11165)
- UNVERIFIED (not opened): in ADC-GAN the classifier is described as having 2K outputs (K real-class plus K fake-class labels). I saw only the abstract-level description quoted above.

### Inferences
- Our 7 scene labels overlap heavily: street vs urban_other vs plaza vs campus, and many rides cross categories. That is exactly the "significant overlap" regime in which TAC-GAN's Theorem 1 predicts AC-GAN collapses each class onto its most separable stereotype. An AC-GAN-style "classify the scene" loss on the generator would likely push park rides toward "maximally green" and city rides toward "maximally urban" clichés, a new non-faithfulness. Projection does not have this term, so on this evidence projection is preferable to an auxiliary classifier.

### Gaps
- I did not open TAC-GAN's or ReACGAN's full result tables. Quantitative intra-class diversity gains beyond the abstracts are not recorded here.

---

## Q3. Input/feature concat conditional D (Mirza & Osindero 2014; pix2pix-style), and the claim that concat D can ignore the label

### Takeaway
Concat (input or hidden) is the original cGAN design. Several primary sources argue it lets D ignore the condition:
- Reed et al. and GigaGAN describe D relying on realism and ignoring the condition early in training.
- Boulahbal et al. directly measure a trained cGAN D: it scores real images with shuffled conditions as real 99.9% of the time, for every fusion variant they tried.
- Miyato & Koyama show concat underperforms projection and mode-collapses on some classes.

### Cited Findings
- VERIFIED, Mirza & Osindero (Sec. 3.2): "x and y are presented as inputs and to a discriminative function"; "x and y are combined in joint hidden representation". MNIST D (Sec. 4.1): "The discriminator maps x to a maxout layer with 240 units and 5 pieces, and y to a maxout layer with 50 units and 5 pieces. Both of the hidden layers mapped to a joint maxout layer with 240 units and 4 pieces". — [Mirza & Osindero 2014](https://arxiv.org/abs/1411.1784)
- VERIFIED, Reed et al. (Sec. 4.2), quoting Gauthier 2015: "In the beginning of training, the discriminator ignores the conditioning information and easily rejects samples from G because they do not look plausible." Naive conditioning is "naive in the sense that the discriminator has no explicit notion of whether real training images match the text embedding context." — [Reed et al. 2016](https://arxiv.org/abs/1605.05396)
- VERIFIED, Boulahbal, Voicila & Comport, "Are conditional GANs explicitly conditional?" (BMVC 2021):
  - Thesis: "the discriminator and subsequently the cGAN does not automatically learn the conditionality between inputs."
  - Sec. 3.1 (Cityscapes label-to-image): with G fixed and D trained to optimum, "The real a contrario pairing is wrongly classified 99.9% of the time indicating that the discriminator has not learnt conditionality."
  - With their a contrario loss (shuffled condition pairs, real and generated, as fakes), real a contrario pairs are classified correctly 91.9% of the time.
  - Architecture independence: "Similar conditionality tests were performed for various alternative architectures including using a separate/shared network for x and y and early/late/at-each-layer fusion. In all cases conditionality was not learnt."
  - They argue the observed conditionality in practice comes largely from non-adversarial terms (L1, perceptual), not from D.
  - [Boulahbal et al. 2021](https://arxiv.org/abs/2106.15011)
- VERIFIED, concat vs projection (Table 1 above): concat has intra-FID 141.2 vs projection 103.1, and concat "also suffered from mode-collapse for some classes". — [Miyato & Koyama 2018](https://arxiv.org/abs/1802.05637)
- VERIFIED, concat in later T2I discriminators:
  - StackGAN: text embedding "compressed to N_d dimensions … and then spatially replicated to form a M_d×M_d×N_d tensor" and concatenated (Sec. 3.2). — [Zhang et al. 2017](https://arxiv.org/abs/1612.03242)
  - DF-GAN `NetC`: sentence vector `y.repeat(1,1,4,4)` then `torch.cat((out, y), 1)`. — [DF-GAN models/GAN.py L57–71](https://github.com/tobran/DF-GAN/blob/master/code/models/GAN.py#L57-L71)
  - These concat discriminators are all paired with mismatched negatives (Q5). Concat alone is not what they rely on.
- UNVERIFIED (not opened in this pass): pix2pix (Isola et al. 2017) concatenates the condition image channel-wise with the real or fake image at D's input (PatchGAN on [x, y]). This is from memory of the paper and code, not checked here.

### Inferences
- The Boulahbal result is the most relevant warning for us. Simply feeding a label or context into D, by concat or anything else, without negatives that differ only in the condition does not guarantee D uses it. A real ride frame is realistic whatever label is attached, so the cheapest solution for D is to ignore the label. That is precisely why the unconditional "dataset scene mix" pull would survive.

### Gaps
- Boulahbal et al. did not test a projection-head D in their architecture sweep (as far as the text says). Whether projection alone escapes the "ignores condition" trap is not directly measured there. Miyato's per-class intra-FID is indirect evidence that it does better.

---

## Q4. BigGAN, StyleGAN2-ADA, StyleGAN-XL, StyleGAN-T: how class or text info enters D (code-level)

### Takeaway
All of these use projection at the very end of D: a label or text embedding is dotted with the final D feature vector or per-token features. BigGAN keeps Miyato's separate unconditional linear term. StyleGAN2-ADA, StyleGAN-XL and StyleGAN-T do not: the D's final layer outputs a cmap_dim vector that is dotted with a mapped label, and there is no separate psi term. StyleGAN-XL found that with learned embeddings the class embeddings collapsed (recall 0.004) and fixed this with pretrained class embeddings.

### Cited Findings
- VERIFIED, StyleGAN2-ADA `training/networks.py`:
  - `DiscriminatorEpilogue` (L615) has arg `cmap_dim # Dimensionality of mapped conditioning label, 0 = no label.` (L618).
  - Final layer `self.out = FullyConnectedLayer(in_channels, 1 if cmap_dim == 0 else cmap_dim)` (L640).
  - Conditioning (L663–665): `x = (x * cmap).sum(dim=1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))`.
  - In `Discriminator`: `cmap_dim = channels_dict[4]` by default (L697–698).
  - `self.mapping = MappingNetwork(z_dim=0, c_dim=c_dim, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, ...)` (L713–714): the label goes through an MLP mapping network with no z.
  - `cmap = self.mapping(None, c)`, then `x = self.b4(x, img, cmap)` (L723–726).
  - In MappingNetwork, the label is embedded with `self.embed = FullyConnectedLayer(c_dim, embed_features)` (L204) and `normalize_2nd_moment` (L223).
  - [stylegan2-ada-pytorch networks.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/networks.py#L615-L726)
- VERIFIED, StyleGAN2-ADA fake labels: `loss.py` scores fakes with `self.run_D(gen_img, gen_c, ...)` (L68, L99) and reals with `real_c` (L112). `training_loop.py` L265 draws `gen_c` from `training_set.get_label(np.random.randint(len(training_set)))`, so fake labels follow the empirical label distribution. No mismatched-label negatives. — [stylegan2-ada-pytorch loss.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/loss.py#L60-L115); [training_loop.py](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/training_loop.py#L265)
- VERIFIED, independent confirmation that StyleGAN2's conditional D has no unconditional branch (Shahbazi et al., Sec. 3.3): "In the discriminator of StyleGAN2, conditioning is performed by matching the features of the input images with the target class embedding … calculating the dot-product". They add "two prediction branches, separately dedicated to conditional and unconditional cases" and note: "the projection discriminator aggregates the unconditional and conditional scores inside the discriminator before the loss function." — [Shahbazi et al. 2022](https://arxiv.org/abs/2201.06578)
- VERIFIED, StyleGAN-XL:
  - Paper (Sec. 3.2): "For the discriminator, class information is projected onto the last discriminator layer (Miyato and Koyama, 2018). We observe that Config-B tends to generate similar samples per class … Config-B achieves a low recall of 0.004. We hypothesize that the class embeddings collapse when training with Projected GAN."
  - Fix: embeddings initialised from per-class mean EfficientNet-lite0 features, which raised recall to 0.15 (Config-C). It also adds classifier guidance (Sec. 3.4).
  - Code `pg_modules/discriminator.py` `SingleDiscCond` (L58–116): pretrained embedding loaded from `in_embeddings/tf_efficientnet_lite0.pkl` (L101–103); `self.embed_proj = FullyConnectedLayer(..., self.cmap_dim, activation='lrelu')` (L109); `out = (out * cmap).sum(dim=1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))` (L115–116).
  - [Sauer et al. 2022](https://arxiv.org/abs/2202.00273); [stylegan-xl discriminator.py](https://github.com/autonomousvision/stylegan-xl/blob/main/pg_modules/discriminator.py#L58-L116)
- VERIFIED, StyleGAN-T:
  - Paper Fig. 3c: "Our discriminator … processes the intermediate tokens of a DINO-trained vision transformer using 5 identical discriminator heads. Text conditioning is done using projection at the end."
  - Baseline: they "embed the text prompts using a pretrained CLIP ViT-L/14 text encoder … and use them in place of the class embedding."
  - Hinge loss "independently for each token in every head".
  - Code `networks/discriminator.py` `DiscHead` (L78–104): `self.cmapper = FullyConnectedLayer(self.c_dim, cmap_dim)` with cmap_dim=64 (L79, L91); `self.cls = SpectralConv1d(channels, cmap_dim, kernel_size=1)` (L92); `out = (out * cmap).sum(1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))` (L100–102). This is per-token projection with no unconditional term.
  - `training/loss.py` L89–111: `c_enc = self.clip.encode_text(c_raw)`; D sees `(gen_img, c_enc)` and `(real_img, c_enc)` only, with no mismatched-text term. Text faithfulness is added on the G side by a CLIP spherical-distance loss (L120–127).
  - [Sauer et al. 2023, StyleGAN-T](https://arxiv.org/abs/2301.09515); [stylegan-t discriminator.py](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py#L78-L104); [stylegan-t loss.py](https://github.com/autonomousvision/stylegan-t/blob/main/training/loss.py#L89-L136)

### Inferences
- For a frozen-feature discriminator (VGG for us, DINO for StyleGAN-T), the established pattern is a small trainable head per feature layer, with the condition entering by a 1×1 projection to cmap_dim and a dot product with a mapped condition vector. This can be applied per spatial location or per token, which gives a per-patch conditional realism score.
- StyleGAN-XL's recall collapse (0.004) is a warning that learned class embeddings in a projected/frozen-feature D can collapse. Two options:
  - initialise the 7 scene embeddings from mean frozen-feature vectors of each scene class, as StyleGAN-XL did;
  - keep an explicit unconditional branch, as Miyato/BigGAN, GigaGAN and Shahbazi do, so the label term cannot take over the realism signal.

### Gaps
- I did not verify where BigGAN-PyTorch's D `which_embedding` applies spectral norm (it is SN-embedding by default per its `D_param` setting) beyond the lines quoted.

---

## Q5. Matching-aware discriminator (Reed 2016 GAN-CLS): mismatched-condition negatives; StackGAN, AttnGAN, DF-GAN MA-GP, GigaGAN; do mismatched negatives help faithfulness?

### Takeaway
GAN-CLS adds a third D input: a real image with the wrong condition, scored as fake. StackGAN and AttnGAN (in code) build it by pairing image i with condition i+1 in the batch. DF-GAN does the same and adds a zero-centred gradient penalty on (real image, matching text) with respect to both image and text (MA-GP). GigaGAN applies the mismatch loss to generated images too. Evidence that mismatched negatives improve faithfulness:
- DF-GAN ablation: MA-GP plus one-way output raised human semantic-consistency from 1.79 (with DAMSM) to 4.61.
- GigaGAN ablation: CLIP score 0.235 → 0.250 → 0.254.
- Boulahbal a contrario study: D's detection of wrong pairs went from 0.1% to 91.9%.

A cost is that real-only mismatch in D worsened FID in GigaGAN (23.87 → 27.29); adding the fake-side mismatch recovered it (21.66).

### Cited Findings
- VERIFIED, Reed et al. GAN-CLS (Sec. 4.2): "In addition to the real / fake inputs to the discriminator during training, we add a third type of input consisting of real images with mismatched text, which the discriminator must learn to score as fake."
  - Rationale: a naive D "must implicitly separate two sources of error: unrealistic images (for any text), and realistic images of the wrong class that mismatch the conditioning information."
  - Algorithm 1: s_r ← D(x,h) {real image, right text}; s_w ← D(x,ĥ) {real image, wrong text}; L_D ← log(s_r) + (log(1−s_w) + log(1−s_f))/2.
  - Architecture (Sec. 4.1): "When the spatial dimension of the discriminator is 4×4, we replicate the description embedding spatially and perform a depth concatenation". The 1024-d text embedding is "projected to 128 dimensions".
  - [Reed et al. 2016](https://arxiv.org/abs/1605.05396)
- VERIFIED, Reed official code `main_cls.lua`:
  - L333–341: the wrong pair `netD:forward{input_img2, input_txt_emb1}` is labelled fake and weighted `opt.cls_weight`.
  - L363–364: the fake term is weighted `fake_weight = 1 - opt.cls_weight`.
  - `scripts/train_cub.sh` sets `CLS=0.5`, which matches the paper's /2 split.
  - Caveat: the script launches `main_cls_int.lua`. I read `main_cls.lua`; the same weighting in `_int` is UNVERIFIED.
  - [icml2016 main_cls.lua](https://github.com/reedscot/icml2016/blob/master/main_cls.lua#L325-L368); [train_cub.sh](https://github.com/reedscot/icml2016/blob/master/scripts/train_cub.sh)
- VERIFIED, StackGAN paper (Sec. 3): "negative sample pairs consist of two groups. The first is real images with mismatched text embeddings, while the second is synthetic images with their corresponding text embeddings." Code `miscc/utils.py` `compute_discriminator_loss`: `inputs = (real_features[:(batch_size-1)], cond[1:])` labelled fake. When an unconditional head exists, `errD = ((errD_real + uncond_errD_real) / 2. + (errD_fake + errD_wrong + uncond_errD_fake) / 3.)`. — [Zhang et al. 2017](https://arxiv.org/abs/1612.03242); [StackGAN-Pytorch utils.py](https://github.com/hanzhanggit/StackGAN-Pytorch/blob/master/code/miscc/utils.py)
- VERIFIED, AttnGAN:
  - Paper Eq. for D_i has an "unconditional loss" plus a "conditional loss" that "determines whether the image and the sentence match or not". As printed it contains no mismatched-pair term.
  - Official code does include one: `cond_wrong_logits = netD.COND_DNET(real_features[:(batch_size - 1)], conditions[1:batch_size])`, labelled fake, and `errD = ((real_errD + cond_real_errD) / 2. + (fake_errD + cond_fake_errD + cond_wrong_errD) / 3.)`.
  - Discrepancy: paper and code differ.
  - [Xu et al. 2018](https://arxiv.org/abs/1711.10485); [AttnGAN miscc/losses.py L137–161](https://github.com/taoxugit/AttnGAN/blob/master/code/miscc/losses.py#L137-L161)
- VERIFIED, DF-GAN (Sec. 3.3.1):
  - Hinge D loss: L_D = −E_{x~P_r}[min(0,−1+D(x,e))] − (1/2)E_{G(z)~P_g}[min(0,−1−D(G(z),e))] − (1/2)E_{x~P_mis}[min(0,−1−D(x,e))] + k·E_{x~P_r}[(‖∇_x D(x,e)‖ + ‖∇_e D(x,e)‖)^p].
  - "the gradient penalty should be applied on real images with matching text."
  - One-Way Output (Sec. 3.3.2): a single conditional output replaces a separate unconditional + conditional pair. Reason: the two-way gradient sum "does not point to the real and matching data points".
  - Code `code/lib/modules.py`: L53 `mis_features = torch.cat((real_features[1:], real_features[0:1]), dim=0)` (roll by one); L63 `errD = errD_real + (errD_fake + errD_mis)/2.0 + errD_MAGP`; MA_GP (L351–363) takes grads w.r.t. `(img, sent)`, concatenates them and returns `2.0 * torch.mean((grad_l2norm) ** 6)`, i.e. code k=2, p=6.
  - [Tao et al. 2022, DF-GAN](https://arxiv.org/abs/2008.05865); [DF-GAN modules.py](https://github.com/tobran/DF-GAN/blob/master/code/lib/modules.py#L45-L63)
- VERIFIED, DF-GAN ablation (Table 2, CUB; IS↑ / FID↓ / SC↑, where SC = human semantic-consistency score 1–5):

  | Configuration | IS | FID | SC |
  |---|---|---|---|
  | Baseline (stacked, naive concat, two-way) | 3.96 | 51.34 | – |
  | One-stage backbone | 4.11 | 43.45 | 1.46 |
  | + DAMSM | 4.28 | 36.72 | 1.79 |
  | + MA-GP | 4.46 | 32.52 | 3.55 |
  | + MA-GP + One-Way | 4.57 | 23.16 | 4.61 |

  — [Tao et al. 2022](https://arxiv.org/abs/2008.05865)
- VERIFIED, GigaGAN (Sec. 3.2):
  - Motivation: "during early training, when artifacts are obvious, the discriminator heavily relies on making a decision independent of conditioning and hesitates to account for the conditioning."
  - Eq. 8: V_match = E[log(1+exp(D(x, ĉ))) + log(1+exp(D(G(c), ĉ)))], with ĉ an independently sampled condition. Both the real image and the generated image paired with a random wrong condition are fakes.
  - "we find that enforcing the Matching-aware loss on generated images from G, as well real images x, leads to clear gains".
  - Ablation (Table 1, 64px T2I, FID-10k↓ / CLIP↑):

    | Configuration | FID-10k | CLIP |
    |---|---|---|
    | + Attention | 23.87 | 0.235 |
    | + Matching-aware D | 27.29 | 0.250 |
    | + Matching-aware G and D | 21.66 | 0.254 |

  - [Kang et al. 2023, GigaGAN](https://arxiv.org/abs/2303.05511)
- VERIFIED, a contrario cGAN (general mismatched negatives for any condition):
  - "random sampling of a contrario pairs is carried out without replacement and attention is paid to not include any conditional variables into a same batch".
  - Pair types are "real-a contrario" and "generated-a-contrario".
  - Reported to make D learn conditionality (0.1% → 91.9% detection of real wrong pairs) and to improve label-to-image mIoU on SPADE and CC-FPSE backbones (Table 1).
  - Claim: "the proposed discriminator imposes conditionality and therefore the different condition inputs cannot be collapsed into a single mode".
  - [Boulahbal et al. 2021](https://arxiv.org/abs/2106.15011)

### Inferences
- Mismatched negatives are the most direct, well-evidenced lever for making D enforce "this frame belongs to this scene/context". For us that means (real frame of ride A, label or context of ride B) is fake, and optionally (generated frame from context A, label or context of B) is fake, as GigaGAN does. Without them, the Boulahbal and Gauthier results suggest D may ignore the scene label.
- Caution for coarse overlapping labels: rolling the batch by one (DF-GAN/StackGAN style) will often pair a street frame with an urban_other or plaza label. Those "wrong" pairs are visually plausible for the given label, so they act as false negatives. Options:
  - sample ĉ only from a different label, which is required anyway since same-label "mismatch" is not a mismatch;
  - restrict mismatches to clearly separated label groups (e.g. green/indoor vs built-up);
  - use per-ride context as the condition (Q6), where a mismatch is unambiguous.

  This is inference by analogy with ReACGAN's false-negative mask and TAC-GAN's overlap theory. Not tested.
- GigaGAN's FID hit from D-only mismatch (23.87 → 27.29) suggests real-only mismatch can hurt realism. Including generated-with-wrong-condition pairs restored it.

### Gaps
- No paper I found ablates mismatched negatives with few (≤10) coarse classes. All evidence is text conditioning (CUB, COCO, LAION) or dense label maps.
- DF-GAN's paper does not state k and p numerically in the text I extracted. The k=2, p=6 values are from code only.

---

## Q6. Text/CLIP/image-conditioned discriminators in diffusion distillation and T2I GANs (ADD/SDXL-Turbo, StyleGAN-T, GigaGAN, LADD): exact mechanism

### Takeaway
- **ADD (SDXL-Turbo):** frozen DINOv2 features, with trainable heads conditioned via projection on two vectors. c_text is a CLIP-ViT-g-14 text embedding. c_img is the DINOv2 ViT-L CLS embedding of the clean input image x0 that the student was given (noised). In ADD's ablation, image conditioning beat text conditioning and both together were best (FID 21.2 → 20.6, CLIP score 0.302 → 0.319). ADD adds no mismatched pairs.
- **StyleGAN-T:** per-token projection of the CLIP text embedding.
- **GigaGAN:** text modulates a 4-layer 1×1 modulated-conv predictor plus an explicit unconditional skip, with matching-aware fakes.
- **LADD:** heads on teacher-diffusion features, "conditioned on the noise level and pooled CLIP embeddings". The mechanism is not specified in the paper.

### Cited Findings
- VERIFIED, ADD (Sec. 3.2):
  - "To improve performance, the discriminator can be conditioned on additional information via projection [46]." Reference [46] is Miyato & Koyama.
  - "Commonly, a text embedding c_text is used in the text-to-image setting. But, in contrast to standard GAN training, our training configuration also allows to condition on a given image. For τ<1000, the ADD-student receives some signal from the input image x0. Therefore, for a given generated sample x̂_θ(x_s,s), we can condition the discriminator on information from x0. This encourages the ADD-student to utilize the input effectively. In practice, we use an additional feature network to extract an image embedding c_img."
  - Hinge loss with R1 "on the input of each discriminator head"; γ = 10⁻⁵ (Sec. 4).
  - Embeddings (Sec. 4): "a pretrained CLIP-ViT-g-14 text encoder … to compute text embeddings c_text and the CLS embedding of a DINOv2 ViT-L encoder … for image embeddings c_img."
  - [Sauer et al. 2023, ADD](https://arxiv.org/abs/2311.17042)
- VERIFIED, ADD ablation (Table 1, discriminator-conditioning sub-table; COCO zero-shot FID5k↓ / CLIP score↑; 4000 iterations, batch 128; DINOv2 ViT-S features):

  | c_text | c_img | FID5k | CLIP score |
  |---|---|---|---|
  | ✗ | ✗ | 21.2 | 0.302 |
  | ✓ | ✗ | 21.2 | 0.307 |
  | ✗ | ✓ | 21.1 | 0.316 |
  | ✓ | ✓ | 20.6 | 0.319 |

  Text: "image conditioning outperforms text conditioning, and the combination of both c_text and c_img yields the best results." The sub-table letter is (b) by its position in the HTML; that letter is UNVERIFIED. — [Sauer et al. 2023](https://arxiv.org/abs/2311.17042)
- UNVERIFIED: ADD's projection implementation details (cmap dim, whether c_text and c_img are concatenated or projected separately, whether an unconditional term is kept). There is no official ADD training code. The paper says only "via projection [46]". By lineage (same first author) it is likely StyleGAN-T's DiscHead pattern, but this is unconfirmed.
- VERIFIED, ADD has no mismatched-condition negatives: the D objective in Sec. 3.2 has only real (x0) and fake (x̂_θ) hinge terms plus R1. — [Sauer et al. 2023](https://arxiv.org/abs/2311.17042)
- VERIFIED, StyleGAN-T: see Q4 for the per-token projection in `DiscHead` L100–102 and the loss with no mismatch term. — [stylegan-t](https://github.com/autonomousvision/stylegan-t/blob/main/networks/discriminator.py#L78-L104)
- VERIFIED, GigaGAN D (Sec. 3.2, Eq. 7): "D_ij(x,c) = ψ_j(φ_{i→j}(x_i), t_D) + Conv_1×1(φ_{i→j}(x_i)), where ψ_j is implemented as a 4-layer 1×1 modulated convolution, and Conv_1×1 is added as a skip connection to explicitly maintain an unconditional prediction branch [62]."
  - t_D is a global CLIP text descriptor passed through "a few learnable attention layers".
  - The D is multi-scale input, multi-scale output.
  - An extra CLIP-backbone vision-aided D also "incorporate[s] conditioning through modulation".
  - Table A2 lists the class-conditional ImageNet conditioning loss as "PD" (projection discriminator), and text-to-image as "MS-I/O".
  - [Kang et al. 2023](https://arxiv.org/abs/2303.05511)
- VERIFIED, LADD (Sec. 3): "We then apply the teacher model to the noised latents, extracting the full token sequence after each attention block. On each token sequence, we apply independent discriminator heads. Additionally, each discriminator is conditioned on the noise level and pooled CLIP embeddings." The mechanism (projection vs modulation) is not given in the main text. For editing models, the generator is conditioned on the input image "via channel-wise concatenation". — [Sauer et al. 2024, LADD](https://arxiv.org/abs/2403.12015)

### Inferences
- ADD's c_img is the closest published analogue to our "condition D on context images". Both condition D on the real source content that the generator's output should stay consistent with, and both report better faithfulness: CLIP score 0.302 → 0.316 for c_img alone vs 0.307 for text alone.
- For us, a pooled frozen-feature embedding of the context frames (e.g. VGG/DINO CLS of the last context frame) projected into each D head is the ADD recipe. The scene label would be a coarse c_text-like extra.
- ADD shows image conditioning works without mismatched negatives in a distillation setting. But its effect sizes are small and measured at 4k iterations, and it never tests whether D ignores c_img. With the Boulahbal result in mind, a cheap check is to score (real frame, shuffled context) pairs under the trained D. This is a measurement idea, not a run request.

### Gaps
- ADD's discriminator code and LADD's conditioning mechanism are not public in the sources I checked.
- No source measures whether ADD's c_img conditioning reduces drift or hallucination specifically. Only aggregate FID and CLIP score are reported.

---

## Q7. Coarse or noisy labels in cGANs (rcGAN / label-noise robust GAN; coarse classes; overlap)

### Takeaway
With noisy labels, a standard cGAN or projection D learns the noisy conditional p(x|ỹ). It "generates samples X from classes other than what it is conditioned on" (Thekumparampil's "Biased GAN"). Both papers fix this by passing the generator's clean label through a known or estimated noise transition matrix before D sees it. For coarse labels the analogue is that D can only enforce p(x | coarse class), which is itself a heterogeneous mixture. Finer conditioning, such as instance/neighbourhood features (IC-GAN) or self-discovered clusters (self-conditioned GAN), is the published route to sharper per-mode faithfulness.

### Cited Findings
- VERIFIED, Thekumparampil et al. (NeurIPS 2018), RCGAN:
  - "the optimal conditional generator learns to generate samples from P̃_{X|Ỹ}, the corrupted conditional distribution. In other words, it generates samples X from classes other than what it is conditioned on. As the learned distribution exhibits such a bias, we call this naive approach the Biased GAN."
  - RCGAN's robustness guarantee holds "when used with a carefully chosen discriminator architecture, known as projection discriminator."
  - RCGAN-U handles an unknown confusion matrix.
  - [Thekumparampil et al. 2018](https://arxiv.org/abs/1811.03205)
- VERIFIED, Kaneko, Ushiku & Harada (CVPR 2019), rGAN:
  - rcGAN (Sec. 5.2): "we insert a noise transition model … before ŷ^g is given to D. In particular, we sample ỹ^g from ỹ^g ∼ p(ỹ|ŷ^g)" (Eq. 10). Real pairs keep their noisy labels.
  - Motivation: with "half labels … randomly flipped", conventional cGAN "performance is significantly degraded"; real datasets are noisy ("in Clothing1M … the overall annotation accuracy is only 61.54%").
  - Evaluated over "402 conditions in total". Also proposes a stabiliser for 90% label corruption.
  - [Kaneko et al. 2019](https://arxiv.org/abs/1811.11165)
- VERIFIED, overlap of class supports is the regime where an AC-GAN-type classifier is harmful (TAC-GAN Theorem 1, Q2). — [Gong et al. 2019](https://arxiv.org/abs/1907.02690)
- VERIFIED, self-conditioned GAN:
  - Uses k-means clusters in D's feature space as pseudo-labels for a class-conditional GAN, re-clustered periodically, so that it "automatically discovers modes the generator is currently missing, and explicitly requires the generator to cover them."
  - Defaults: "k=100 clusters"; recluster "every 75,000 iterations for ImageNet and Places365"; R1 with "small regularization weight γ=0.1".
  - Shows improved FID / FSD / IS on Places365 (a scene dataset) over unsupervised baselines.
  - [Liu et al. 2020, Diverse Image Generation via Self-Conditioned GANs](https://arxiv.org/abs/2006.10728)
- VERIFIED, IC-GAN:
  - D is conditioned on an instance feature h_i, a 2048-d self-supervised embedding mapped by an FC layer in place of BigGAN's class embedding. Real samples for D are drawn from h_i's k nearest neighbours: "Generated samples and real samples (neighbors of h_i) are fed to the discriminator, which is conditioned on the same h_i."
  - Neighbourhood size "acts as a bandwidth parameter"; "k=50 offers a good compromise" on ImageNet; k=5 for COCO-Stuff.
  - The StyleGAN2 variant feeds instance features to D's mapping network.
  - [Casanova et al. 2021](https://arxiv.org/abs/2109.05070)
- UNVERIFIED: I found no paper that studies specifically "too few, too coarse classes" in a projection cGAN (e.g. 5–10 heterogeneous super-classes). The closest evidence is AC-GAN's class-split study (Sec. 4.6, 10-class splits) and the self-conditioned GAN's k ablation (k = 10/25/100/250; table present in the paper, numbers not extracted).

### Inferences
- Caption-derived scene labels are both coarse and noisy: a ride labelled "green" may pass through streets. A label-conditioned D therefore enforces "looks like the mixture of all frames ever labelled green". That should reduce the pull toward the global scene mix, but it will still allow building panels in a green ride to the extent that green-labelled data contains buildings. Per-ride or per-window labels reduce the noise. Context-image conditioning (ADD c_img, IC-GAN-style neighbourhood) is finer than any 7-way label.
- If labels are per-ride but scenes change within a ride, the rcGAN view says the D learns p(x|ride-label) and the bias persists. A per-clip or per-frame label is the "clean label" analogue.

### Gaps
- No primary source quantifies how much a coarse-label projection D reduces drift toward the dataset-majority scene in sequential or video generation.

---

## Q8. Does label conditioning reduce collapse to the dataset-majority mode? Class imbalance, tail-class collapse, limited data

### Takeaway
Conditioning removes the unconditional GAN's freedom to drop or under-produce minority classes, because the class ratio is fixed by the sampled labels. Unconditional GANs on long-tailed data are "biased towards majority classes" and may "completely ignore" minority classes. But conditional GANs have their own failures:
- Tail classes suffer class-specific mode collapse (low intra-class diversity, linked to spectral explosion of class-conditional BN parameters; latent collapse in conditional StyleGAN).
- With little data (<~5k images in Shahbazi's sweep) class-conditioning itself causes mode collapse that the unconditional model avoids.
- A cGAN can produce class-confused samples (NoisyTwins).

### Cited Findings
- VERIFIED, CBGAN (Rangwani et al., NeurIPS 2021):
  - Fig. 1 (long-tailed CIFAR-10): "SNDCGAN and ACGAN tend to produce arbitrary distributions which are biased towards majority classes, whereas cGAN samples suffer in quality with high FID."
  - "Conditional GANs on the other hand, do not suffer from this issue since the class labels Y are supplied … we observe that, although conditional GANs work well in balanced case, they suffer performance degradation in the imbalanced case (Table-1)."
  - Unconditional GANs on long-tailed data: "the GAN might completely ignore learning some (minority) classes".
  - The fix is a classifier-in-the-loop regulariser for unconditional GANs: iNaturalist-2019 FID 13.03 → 9.01.
  - [Rangwani et al. 2021](https://arxiv.org/abs/2106.09402)
- VERIFIED, gSR (Rangwani et al., ECCV 2022): "state-of-the-art methods for image generation also suffer from performance degradation on tail classes. The performance degradation is mainly due to class-specific mode collapse for tail classes, which we observe to be correlated with the spectral explosion of the conditioning parameter matrix." Even "BigGAN with LeCam and augmentation" shows it. The fix is a group spectral regulariser on the generator's cBN parameters. — [Rangwani et al. 2022](https://arxiv.org/abs/2208.09932)
- VERIFIED, NoisyTwins (CVPR 2023): conditional StyleGAN2-ADA on long-tailed data shows "collapse of latents for each class in the W latent space": "w … hinge on the conditioning variable c and become invariant to random conditioning vector z". Other conditioning/regularisation methods "either lead to a poor recall for minority classes or lead to class confusion". They propose intra-class FID on CLIP features as the metric. — [Rangwani et al. 2023](https://arxiv.org/abs/2304.05866)
- VERIFIED, Collapse by Conditioning (Shahbazi et al., ICLR 2022):
  - "we observe that class-conditioning causes mode collapse in limited data settings, where unconditional learning leads to satisfactory generative ability."
  - On ImageNet Carnivores the conditional model has better FID for datasets "above 5k images". Below that, "the unconditional model achieves consistently better FID, while the conditional model degrades rapidly" (Fig. 2).
  - Fix: start unconditional and ramp in conditioning: L^D = L^D_uc + λ_t·L^D_c, with separate unconditional and conditional D output branches (Eq. 3).
  - [Shahbazi et al. 2022](https://arxiv.org/abs/2201.06578)
- VERIFIED, StyleGAN-XL: a projection-conditioned D on ImageNet had per-class sample sameness, recall 0.004, attributed to class-embedding collapse (Q4). — [Sauer et al. 2022](https://arxiv.org/abs/2202.00273)
- VERIFIED, self-conditioned GAN: "Class-conditional GANs alleviate this issue by enforcing labels that require the generator to cover all semantic categories". Unconditional GANs omit "object classes such as people and cars within synthesized scenes". — [Liu et al. 2020](https://arxiv.org/abs/2006.10728)
- VERIFIED, IC-GAN improves over BigGAN on ImageNet-LT (abstract). — [Casanova et al. 2021](https://arxiv.org/abs/2109.05070)

### Inferences
- Our failure ("park rides grow building panels") is the sequential analogue of unconditional collapse toward the majority mode. The unconditional D's real distribution is the dataset scene mix, so every rollout is pulled toward it. In the literature, conditioning on the class (or instance) is the standard remedy for the across-class part of this.
- In our setup only D would be conditioned (G is already conditioned on context frames), and fake labels would be the ride's own label. That matches StyleGAN2-ADA's gen_c pattern and makes D's real target p(frame | scene) rather than p(frame).
- Tail-class risks: if some labels are rare (e.g. indoor, green, depending on counts), expect gSR/NoisyTwins-style class-specific collapse and Shahbazi-style small-data collapse.
  - Shahbazi's fix maps directly: keep the unconditional RpGAN term always on, add the conditional (projection) term, optionally ramped.
  - StyleGAN-XL's fix is pretrained class embeddings.
- Biased batch sampling (TAC-GAN footnote; CBGAN's motivation) is an option if label frequencies are very skewed. Note that this changes the training distribution.

### Gaps
- None of these papers concern video, autoregressive rollouts, or distillation with a frozen feature D. Transfer is by analogy.
- I did not extract per-class numbers from gSR or NoisyTwins tables.
- Our per-label clip counts are not known here, so whether we are in Shahbazi's "limited data" regime cannot be judged from these notes.
