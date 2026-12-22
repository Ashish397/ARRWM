# Vision-aided GAN (Kumari et al., CVPR 2022), GigaGAN, and other frozen-DINO/CLIP discriminators: exact training practice

Primary sources I opened and read in full (checked 2026-12-13):
- Paper: arXiv 2112.09130, latest version (v3, with the BigGAN/CIFAR appendix). PDF fetched from https://arxiv.org/pdf/2112.09130, read through pdftotext: main text, Appendix A–F, Tables 1–16.
- Official code: https://github.com/nupurkmr9/vision-aided-gan, shallow clone at HEAD `95fc55beefad3e868783beab421108c5baf583aa` (commit dated 2022-09-08). File paths below are relative to the repo root.
- PyPI `vision-aided-loss`: only one release, 0.1.0, uploaded 2022-06-07 (https://pypi.org/project/vision-aided-loss/). I downloaded its sdist and diffed it against the repo. `cv_losses.py`, `cv_discriminator.py` and `DiffAugment_pytorch.py` are byte-identical. `cvmodel.py` differs only in how CLIP is imported and in the Swin pooled path, which is used for model selection only.
- GigaGAN: arXiv 2303.05511, PDF incl. Appendix Table A2. There is no official training code, so for GigaGAN I am working from the paper only.
- StyleGAN-T: arXiv 2301.09515 and official code https://github.com/autonomousvision/stylegan-t (cloned HEAD).
- ADD (Adversarial Diffusion Distillation): arXiv 2311.17042.
- The project page cs.cmu.edu/~vision-aided-gan was not opened. Everything on it is covered by the paper and README.

Tag legend: **VERIFIED** = I quote the exact text or code line. **UNVERIFIED** = my own inference or something I did not find in a primary source.

**Important caveat: there are two code paths with different heads.**
- (a) The StyleGAN2 integration (`stylegan2/vision_module/*`, `stylegan2/training/*`) reproduces the paper's StyleGAN2 results. Its heads use StyleGAN2 `Conv2dLayer`/`FullyConnectedLayer`, which means equalized-lr layers and **no spectral norm**.
- (b) The pip package (`vision_aided_loss/*`), also used by BigGAN, uses **spectral_norm + BlurPool** heads.

Losses are identical in both paths (`diff stylegan2/vision_module/cv_losses.py vision_aided_loss/cv_losses.py` gives no output).

---

## Q1. Model bank, which models get selected, in what order, whether DINO and VGG are ever combined, single vs ensemble FIDs

### Takeaway
The bank has 8 models: CLIP ViT-B/32, DINO ViT-B/16 (v1), VGG-16 (anti-aliased, ImageNet), Swin-T MoBY, Swin-T ADE20K segmentation, Swin-T COCO detection, a face-parsing U-Net, and a face-normals U-Net.

Linear-probe selection almost always picks the two ViTs (DINO and CLIP) first, in either order, and then a Swin-T. VGG-16 is never chosen by the "best" selection in any reported case. VGG shows up only in the random and worst-selection ablations, and none of those runs pairs it with DINO.

Moving from one vision-aided discriminator to three gives most of the gain at "+1st D". The 2nd and 3rd add small and sometimes negative changes.

### Cited Findings
- VERIFIED. The bank is described as "We include eight large-scale self-supervised and supervised networks. Specifically, we perform experiments with CLIP [70], VGG-16 [83] trained for ImageNet [20] classification, and self-supervised models, DINO [11] and MoBY [95]. We also include face parsing [51] and face normals prediction networks [2]. Finally, we have Swin-Transformer [54] based segmentation model trained on ADE-20K [112] and object detection model trained on MS-COCO [52]." (§4, "Off-the-shelf models") — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Table 16 lists, as network / params / extracted feature size:
  - VGG-16: 138M, 512×7×7
  - MoBY tiny Swin-T: 29M, 768×7×7
  - Face parsing U-Net: 1.9M, 256×8×8
  - Face normals U-Net+ResNet: 35M, 512×8×8
  - Segmentation tiny Swin-T: 29M, 768×8×8
  - Object detection tiny Swin-T: 29M, 768×8×8
  - CLIP ViT-B32: 86M, 768×7×7 (×2) plus 512
  - DINO ViT-B16: 85M, 768×14×14 (×2) plus 768

  (Table 16, Appendix D) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED (code). The exact checkpoints are:
  - DINO: `torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')`, i.e. DINO **v1** ViT-B/16 (`vision_aided_loss/cvmodel.py` L150)
  - CLIP: `clip.load("ViT-B/32", jit=False, device='cpu')` (L97)
  - VGG: `antialiased_cnns.vgg16(pretrained=True, filter_size=4).features` (L18)
  - Swin: `timm.create_model('swin_tiny_patch4_window7_224')`, loaded with `moby_swin_t_300ep_pretrained.pth` (L45–55)

  — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cvmodel.py)
- VERIFIED. Inception is excluded on purpose: "We exclude the Inception model [86] trained on ImageNet since Inception features have already been used to calculate the FID metric." (§4) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Selection order on FFHQ 1k: "For the StyleGAN2-ADA, ViT (DINO) model has the highest accuracy and is selected first, then ViT (CLIP) and then Swin-T (MoBY)." (Fig. 6 caption) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. FFHQ 1k and LSUN Cat 1k, from Appendix D, "Details of our model selection vs random selection experiment":
  - FFHQ 1k: "our method selects DINO, CLIP, and Swin-T (MoBY) during training. Random selection consists of VGG-16, Swin-T (MoBY), and U-Net (Face Parsing) networks and worst selection consists of VGG-16, U-Net (Face Parsing), and U-Net (Face Normals) networks."
  - LSUN Cat 1k: "CLIP, DINO, and Swin-T (Segmentation) networks are selected by our method during training. In random selection VGG-16, CLIP, and Swin-T (Segmentation) networks are selected and worst selection consists of VGG-16, Swin-T (Segmentation), and Swin-T (Detection) networks."

  — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. BigGAN on CIFAR: "The three off-the-shelf models selected by model selection are CLIP, DINO, and MoBY (Swin-T), respectively, in all settings." (Table 7 caption). The official BigGAN script trains `--cv input-clip-output-conv`, then `input-clip+dino-output-conv+conv`, then `input-clip+dino+swin-output-conv+conv+conv` (`biggan/scripts/vision-aided-biggan-cifar10-0.1.sh`). — [paper](https://arxiv.org/abs/2112.09130), [repo](https://github.com/nupurkmr9/vision-aided-gan/tree/main/biggan/scripts)
- VERIFIED. Pairing tendency: "the first two models selected through the progressive strategy are usually a pair of self-supervised and supervised models." (§3.2) Note that in practice the "supervised" model in this pair is CLIP. — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Table 1 FIDs (Ours w/ ADA, fine-tuned from StyleGAN2-ADA), listed as baselines then +1st D / +2nd D / +3rd D:
  - FFHQ 1k: StyleGAN2 62.16, DiffAugment 27.20, ADA 19.57 → 11.43 / 10.39 / 10.58
  - FFHQ 2k: 42.62, 16.63, 16.06 → 10.17 / 8.73 / 8.18
  - FFHQ 10k: 16.07, 8.15, 8.38 → 6.90 / 6.39 / 5.90
  - LSUN Cat 1k: 185.75, 43.32, 41.14 → 15.49 / 12.90 / 12.19
  - LSUN Cat 2k: 68.03, 25.70, 23.32 → 13.44 / 13.35 / 11.51
  - LSUN Cat 10k: 18.59, 12.56, 13.25 → 8.37 / 7.13 / 6.86
  - LSUN Church 1k: –, 19.38, 19.66 → 11.39 / 9.78 / 9.56
  - LSUN Church 2k: –, 13.46, 11.17 → 5.25 / 5.06 / 5.26
  - LSUN Church 10k: –, 6.69, 6.12 → 4.80 / 4.82 / 4.47

  Ours w/ DiffAugment (+1/+2/+3): FFHQ 1k 12.33 / 13.39 / 12.76; FFHQ 10k 6.94 / 6.26 / 6.43; LSUN Cat 1k 13.52 / 12.52 / 11.01; Church 10k 3.42 / 3.41 / 3.25. The DiffAugment runs are not monotone in the number of discriminators. (Table 1) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Table 5, FID by selection rule, as +1/+2/+3:

  | Rule | FFHQ 1k | LSUN Cat 1k |
  |---|---|---|
  | Best | 11.43 / 10.39 / 10.58 | 15.49 / 12.90 / 12.19 |
  | Random | 15.48 / 12.54 / 11.92 | 19.02 / 15.12 / 14.28 |
  | Worst | 15.48 / 15.45 / 13.88 | 19.02 / 17.53 / 17.66 |

  — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Full data, 3 vision-aided discriminators, StyleGAN2 (F) → Ours: FFHQ-1024 2.98 → 3.01; LSUN Cat 6.86 → 3.98; LSUN Church 4.28 → 1.72; LSUN Horse 4.09 → 2.11. PPL on FFHQ goes 144.62 → 127.58. (Table 2) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Low-shot (Table 4), FID with KID×10³ in brackets, as +1/+2/+3:
  - Bridge: 44.18 (9.27) / 33.89 (2.35) / 34.35 (2.96)
  - AnimalFace Cat: 30.62 (1.15) / 28.01 (0.37) / 27.35 (0.34)
  - AnimalFace Dog: 34.23 (2.01) / 33.03 (1.37) / 32.56 (1.67)
  - Baselines: DiffAugment Bridge 54.50, Cat 43.87, Dog 60.50; ADA Cat 38.01, Dog 52.59.

  — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. BigGAN on CIFAR-10, 10% data, conditional: DiffAugment 27.81, DiffAugment+CR 22.89, Ours +1/+2/+3 = 17.03 / 14.28 / 13.11. Repo README values: CIFAR-10 100% cond 8.75 (vs DiffAugment 10.09); CIFAR-100 10% cond 15.71 (vs 39.59). (Table 7; `biggan/README.md`) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Adding more models has diminishing returns: "we observe minimal benefit with the progressive addition of next model if the linear probe accuracy is low and worse than the models already in the selected set." (§3.3) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Single-model training from scratch beats the baseline. Fig. 9 legends read "Ours:DINO" for FFHQ 1k and "Ours:CLIP" for the LSUN Cat 1k and full-data runs, with "~2.5×"/"~3× speedup". (Fig. 9) — [paper](https://arxiv.org/abs/2112.09130)

### Inferences
- UNVERIFIED. DINO+VGG is never combined in any experiment reported in the main text, Appendix D or Table 7. Figures 25–29, the per-experiment linear-probe plots, are graphics, so I could not read them as text. A combination could in principle appear there for AFHQ or MetFaces, but the "best-model" text never names VGG as selected.
- UNVERIFIED. For a DINO-based discriminator, the paper's evidence is: DINO alone (+1st D on FFHQ 1k) already reaches 11.43 vs 19.57 for ADA, and adding CLIP gives 10.39.

### Gaps
- I could not read the per-dataset selection order for AFHQ, MetFaces, LSUN Church or full-data runs, because it lives in the Figures 25–29 graphics.

---

## Q2. Head architecture on frozen features: layers tapped, resize, normalisation

### Takeaway
All backbones receive the image resized to 224×224 with `F.interpolate(..., mode='area')`, after mapping [-1,1] to [0,1] and normalising.

For CLIP and DINO there is a 3-branch "multi-level" head:
- two spatial branches on intermediate ViT tokens, each Conv3×3 → LeakyReLU(0.2) → Conv to 1 channel, giving a patch-logit map;
- one global MLP on the CLS feature.

For VGG and Swin there is one head: Conv3×3 with 2× downsampling → LeakyReLU → Linear(256) → LeakyReLU → Linear(1).

The DINO head is narrow (128 channels). The CLIP head uses 256 channels.

### Cited Findings
- VERIFIED. Paper description (Appendix D): "For extracting features, we resize both real and fake images to the resolution that the pretrained network was trained on. For the trainable discriminator head, we use a Conv-LeakyReLU-Linear-LeakyReLU-Linear architecture over the spatial features after 2× downsampling for all pretrained models except CLIP and DINO. In the case of CLIP and DINO with ViT-B architecture, we observed that a multi-scale architecture leads to marginally better results (as shown in Table 8). We extract the spatial features at 4 and 8 layers and the final classifier token feature. For each spatial feature, we use a Conv-LeakyReLU-Conv with downsampling to predict a 3 × 3 real vs fake logits similar to PatchGAN [38], and the loss is averaged over the 3 × 3 spatial grid. On the classifier token, we use Linear-LeakyReLU-Linear discriminator head for a global real vs. fake prediction. The final loss is the sum of losses at the three scales." — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Table 8, single-scale MLP head on CLS vs multi-scale head for ViT (CLIP): LSUN Cat 1k 17.21 → 15.49; FFHQ 1k 13.31 → 11.63. — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED (code). Resize and normalisation for every backbone: `x = F.interpolate(x*0.5+0.5, size=(224, 224), mode='area')`, followed by mean/std normalisation (`vision_aided_loss/cvmodel.py` L26, L78, L128, L158). Per-model constants:
  - VGG: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
  - CLIP: mean `[0.48145466, 0.4578275, 0.40821073]`, std `[0.26862954, 0.26130258, 0.27577711]`
  - **DINO: mean `[0.48145466, 0.4578275, 0.40821073]` (the CLIP mean) with std `[0.229, 0.224, 0.225]` (the ImageNet std)**, at L154–155. Swin uses the same mix (L60–61).

  The DINO and Swin mean is the CLIP constant, not the ImageNet mean `[0.485, 0.456, 0.406]` that DINO was trained with. This is a small quirk in the official code. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cvmodel.py)
- VERIFIED (code). DINO layer taps (`cvmodel.py` L162–167):
  ```python
  x = self.model.get_intermediate_layers(x, n=8)
  x = [x[i] for i in [0, 4, -1]]
  x[0] = x[0][:, 1:, :].permute(0, 2, 1).reshape(-1, 768, 14, 14)
  x[1] = x[1][:, 1:, :].permute(0, 2, 1).reshape(-1, 768, 14, 14)
  x[2] = x[2][:, 0, :]
  ```
  DINO's own `get_intermediate_layers` returns `self.norm(x)` for "the `n` last blocks" (facebookresearch/dino `vision_transformer.py` L225–233). With n=8 on 12 blocks, indices [0, 4, -1] are the outputs of blocks 5, 9 and 12 (1-indexed), each passed through the final LayerNorm. Element [2] is the CLS token of the last block. For DINO, the actual taps are therefore after blocks 5 and 9 with the final norm applied. The paper's wording, "at 4 and 8 layers", describes the CLIP code exactly but not DINO's. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cvmodel.py), [DINO code](https://github.com/facebookresearch/dino/blob/main/vision_transformer.py)
- VERIFIED (code). CLIP taps: `feat_points = [0, 4, 8, len(self.model.transformer.resblocks)]`. The outputs after blocks 4 and 8 have their patch tokens reshaped to 768×7×7. The global feature is `ln_post(CLS) @ proj`, which is 512-d (`cvmodel.py` L116–124, L134–136). — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cvmodel.py)
- VERIFIED (code). Pip/BigGAN heads (`vision_aided_loss/cv_discriminator.py`):
  - DINO: `MultiLevelDViT(level=3, in_ch1=768, in_ch2=768, out_ch=128, down=2, ...)` (L119).
  - CLIP: `MultiLevelDViT(level=3, in_ch1=768, in_ch2=512, out_ch=256, ...)` (L110).
  - Spatial branch (L18–23): `BlurPool(in_ch1, pad_type='zero', stride=1, pad_off=1) if down > 1 else nn.Identity()`, then `spectral_norm(nn.Conv2d(in_ch1, out_ch, kernel_size=3, stride=2 if down > 1 else 1, padding=1 if down == 1 else 0))`, then activation, then `BlurPool(out_ch, pad_type='zero', stride=1)`, then `spectral_norm(nn.Conv2d(out_ch, 1, kernel_size=1, stride=2))`.
  - CLS branch (L25–26): `spectral_norm(nn.Linear(in_ch2, out_ch)), activation` and `self.out = spectral_norm(nn.Linear(out_ch, 1))`.
  - Default activation is `nn.LeakyReLU(0.2, inplace=True)`.
  - VGG: `SimpleD(in_ch=512, out_ch=256)`. Swin: `SimpleD(in_ch=768, out_ch=256)`. SimpleD is BlurPool → SN Conv3×3 stride 2 → LReLU → Flatten → SN Linear(256·3·3 → 256) → LReLU → SN Linear(256 → 1) (L48–60).

  — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cv_discriminator.py)
- VERIFIED (code). StyleGAN2-integration heads used for the paper's StyleGAN2 numbers (`stylegan2/vision_module/cv_discriminator.py` L15–18): `Conv2dLayer(in_ch1, out_ch, kernel_size=3, down=down, activation='lrelu')`, then `Conv2dLayer(out_ch, 1, kernel_size=1, down=2)`, plus `FullyConnectedLayer(in_ch2, out_ch, activation='lrelu'), FullyConnectedLayer(out_ch, 1)`. These are StyleGAN2 equalized-lr layers, with no spectral norm. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/vision_module/cv_discriminator.py)
- VERIFIED. Paper and code disagree on the last spatial conv. Table 16 lists "Conv3x3: 256 → 1" for CLIP and "Conv3x3: 128 → 1" for DINO, but both code paths use `kernel_size=1` for that conv. Table 16 also lists "2 × avg. downsample" where the code uses BlurPool or StyleGAN2 `down=2` filtering. — [paper](https://arxiv.org/abs/2112.09130), [repo](https://github.com/nupurkmr9/vision-aided-gan)
- VERIFIED (code). The backbone is frozen and kept in eval mode: `self.cv_ensemble = self.cv_ensemble.train(False)` in `train()`. Only `self.decoder` gets an optimizer (`cv_discriminator.py` L149–154). — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cv_discriminator.py)
- VERIFIED (code). Gradient routing in StyleGAN2 training:
  - For D updates, backbone features are computed under `torch.no_grad()` (`detach = True` in Dmain/Dreal, `stylegan2/training/loss.py` L139–168, with `Discriminator.forward` `if detach: with torch.no_grad(): cv_feat = self.cv_ensemble(images)`).
  - For the G update, `run_D(gen_img, gen_c, sync=False)` is called with the default `detach=False`, so the generator gradient flows through the frozen backbone (L104).

  — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/loss.py)
- VERIFIED. Conditional training: "In case of conditional training for CIFAR-10 and CIFAR-100 we use an additional embedding layer for number of classes and employ projection discriminator [59]." (Table 16 caption). Code: `out += torch.sum(self.embed(c) * h, 1, keepdim=True)`. — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. The BigGAN CIFAR scripts use `--cv input-clip-output-conv`. Because only `'conv_multi_level'` triggers the multi-level head, this gives CLIP and DINO the `MLPD` head on the global embedding (`cv_discriminator.py` L109–121) rather than the multi-level head. — [repo](https://github.com/nupurkmr9/vision-aided-gan)

### Inferences
- UNVERIFIED. I did not compute the exact spatial size of the DINO patch-logit map from the code (14×14 → BlurPool/stride-2 conv with padding 0 → 1×1 stride 2). The paper states 3×3, and I have not checked it.

### Gaps
- The paper does not say whether the stray CLIP mean in the DINO normalisation was intentional.

---

## Q3. Adversarial losses: vision-aided D and original D, label smoothing, loss code

### Takeaway
In the StyleGAN2 integration:
- The original D keeps StyleGAN2's non-saturating logistic loss (softplus).
- The vision-aided Ds use BCE-with-logits. For CLIP and DINO this is summed over the 3 levels, with spatial maps averaged first (`multilevel_sigmoid`). For the other models it is single-level `sigmoid`.
- One-sided label smoothing is the `_s` suffix: real target 0.8. Because the generator also uses `for_real=True`, **the generator's vision-aided target becomes 0.8 as well**.

In BigGAN, both D and the vision-aided D use hinge loss.

### Cited Findings
- VERIFIED (code). Full loss module, `vision_aided_loss/cv_losses.py` L7–48 (identical in `stylegan2/vision_module/cv_losses.py`):
  ```python
  class multilevel_loss(torch.nn.Module):
      def __init__(self, alpha=1.):
          ...
          self.lossfn = nn.BCEWithLogitsLoss(reduction='none')
      def forward(self, input, for_real=True, for_G=False):
          if for_G:
              for_real = True
          if for_real:
              target = self.alpha*torch.tensor(1.)
          else:
              target = torch.tensor(0.)
          loss = 0
          for _, each in enumerate(input):
              target_ = target.expand_as(each).to(each.device)
              loss_ = self.lossfn(each, target_)
              if len(loss_.size()) > 2:
                  loss_ = loss_.mean([1, 2]).reshape(-1, 1)
              loss += loss_
          return loss
  ...
  loss_dict = {
      'sigmoid': sigmoid_loss,
      'sigmoid_s': functools.partial(sigmoid_loss, alpha=0.8),
      'multilevel_sigmoid': multilevel_loss,
      'multilevel_sigmoid_s': functools.partial(multilevel_loss, alpha=0.8),
      'hinge': hinge_loss,
      'multilevel_hinge': multilevel_hinge_loss,
  }
  ```
  `losses_list` splits `loss_type` on '+' and **sums** the per-model losses (L83–95). The hinge variants: D gets `torch.mean(F.relu(1. - input))` on real and `torch.mean(F.relu(1. + input))` on fake; G gets `-torch.mean(input)`. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/vision_aided_loss/cv_losses.py)
- VERIFIED. README: "`loss_type`: should be one of `[sigmoid, multilevel_sigmoid, sigmoid_s, multilevl_sigmoid_s, hinge, multilevel_hinge]`. Appeding `_s` enables label smoothing." Its usage example is `vision_aided_loss.Discriminator(cv_type='clip', loss_type='multilevel_sigmoid_s', device=device)` with `lossD = discr(real, for_real=True) + discr(fake, for_real=False)` and `lossG = discr(fake, for_G=True)`. — [README](https://github.com/nupurkmr9/vision-aided-gan/blob/main/README.md)
- VERIFIED (code). Defaults per model in progressive training (`stylegan2/vision-aided-gan.py` L10–29): `'clip': 'multilevel_sigmoid', 'dino': 'multilevel_sigmoid', 'swin': 'sigmoid', 'vgg': 'sigmoid', ...` and `'clip': 'conv_multi_level', 'dino': 'conv_multi_level', 'swin': 'conv', 'vgg': 'conv'`. Smoothing is switched on by a rule (L89–90): `if acc > 0.9 or 'diffaugment' in args.augcv: args.cv_loss += '_s'`. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/vision-aided-gan.py)
- VERIFIED. The paper states the same rule: "if the linear probe accuracy of the selected model is above 90% one-sided label smoothing [76] is used as a regularization" and "In case of training with DiffAugment, we always use one-sided label smoothing and all three augmentations color, translation, and cutout." (Appendix D) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED (code). Original D loss in the StyleGAN2 integration (`stylegan2/training/loss.py`):
  - G: `loss_Gmain = torch.nn.functional.softplus(-gen_logits)` (L111)
  - D fake: `loss_Dgen = torch.nn.functional.softplus(gen_logits)` (L152)
  - D real: `loss_Dreal = torch.nn.functional.softplus(-real_logits)` (L186)
  - The vision-aided term is added unweighted apart from `lambda_`: `(loss_Gmain+vision_aided_loss).mean().mul(gain).backward()` (L115), with `vision_aided_loss = self.vision_aided_loss(logits_cv, for_G=True)*lambda_` (L105).

  — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/loss.py)
- VERIFIED. The paper's objective is plain addition: "min_G max_{D,{Ĉk}} V(D, G) + Σ_k V(D̂k, G)" (Eq. 3), where V is the standard GAN value function (Eq. 1). — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED (code). BigGAN uses hinge for both (`biggan/losses.py` L50–53): `generator_loss = loss_hinge_gen`, `discriminator_loss = loss_hinge_dis`, `cvgenerator_loss = loss_hinge_cvgen`, `cvdiscriminator_loss = loss_hinge_cvdis`. The cv versions sum hinge over the list of outputs. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/biggan/losses.py)
- VERIFIED. Label-smoothing ablation: "Label smoothing has a reasonable effect in case of LSUN CAT 1k and is marginally helpful for FFHQ 1k." (Fig. 11) and "The role of label smoothing is more prominent in limited data setting e.g. LSUN CAT 1k." (§4.4) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Freezing is essential. In Table 6, "Ours w/ fine-tune ViT (CLIP)" is marked ✗ on FFHQ 1k, LSUN Cat 1k and LSUN Cat 1.6M, where "✗ means FID increased to twice the baseline, and therefore, we stop the training run." Other rows (FFHQ 1k / Cat 1k / Cat 1.6M):
  - Ours w/ ViT (CLIP): 11.63 / 15.49 / 4.61
  - random-weight ViT: 19.10 / 33.77 / 6.35
  - a second StyleGAN2-architecture D: 17.59 / 37.01 / ✗
  - StyleGAN2-ADA trained longer: 19.07 / 39.36 / 6.52
  - StyleGAN2-ADA: 19.57 / 41.14 / 6.86

  — [paper](https://arxiv.org/abs/2112.09130)

### Inferences
- UNVERIFIED. With `_s`, G minimises BCE toward 0.8 on the vision-aided logits. This is not the textbook one-sided smoothing of Salimans et al., which applies to D's real targets only. As implemented, G's push saturates once D outputs sigmoid ≈ 0.8.
- UNVERIFIED. With 3 levels per ViT and up to 3 models, the vision-aided term can be several times larger than the single original-D term, even though `lambda_`=1.

### Gaps
- None for this question.

---

## Q4. Gradient penalty

### Takeaway
R1 is applied **only to the original StyleGAN2 discriminator**, on its real logits with respect to pixels. The vision-aided heads get no gradient penalty in any code path. In the pip/BigGAN path they are instead regularised by spectral norm.

### Cited Findings
- VERIFIED (code). `stylegan2/training/loss.py` L193–198: `r1_grads = torch.autograd.grad(outputs=[real_logits.sum()], inputs=[real_img_tmp], create_graph=True, only_inputs=True)[0]`, `r1_penalty = r1_grads.square().sum([1, 2, 3])`, `loss_Dr1 = r1_penalty * (self.r1_gamma / 2)`. Only `real_logits` comes from the original D. The vision-aided logits enter the backward pass with a ×0 mask in the regularisation pass (L204–210). — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/loss.py)
- VERIFIED. Paper gamma values: "For 256 resolution datasets, the weight of R1 regularization (γ) in the original discriminator is 1, learning rate is 0.002 and path length regularization is 2. For datasets with 512 resolution, γ is 0.5 and learning rate is 0.0025." and "In the case of LSUN HORSE, we fine-tuned StyleGAN2 (config F) model with a batch size of 64 and use γ value of 100 following [44]." (Appendix D) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED (code). `stylegan2/train.py` L183–187 config table:
  - `'paper256': ... lrate=0.002, gamma=1`
  - `'paper512': ... lrate=0.0025, gamma=0.5`
  - `'paper1024': ... lrate=0.002, gamma=2`
  - `'paper256_2fmap': ... lrate=0.002, gamma=1`

  `D_reg_interval = 16` (lazy R1, `training_loop.py` L107). — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/train.py)

### Inferences
- UNVERIFIED. The only regulariser on the vision-aided heads is: frozen backbone + a small head + augmentation + label smoothing, plus spectral norm in the pip version.

### Gaps
- None for this question.

---

## Q5. D update frequency, learning rates, betas, warm-up / switch-on, loss weight

### Takeaway
StyleGAN2 integration:
- The vision-aided heads use the **same Adam settings as D and G**: lr = cfg lrate (0.002 for 256px, 0.0025 for 512px), betas (0, 0.99), eps 1e-8.
- They get the same lazy-regularisation rescaling as D: lr × 16/17, betas^(16/17).
- They take one optimizer step every time D steps.
- The loss weight is fixed at 1 after warm-up.
- From scratch, the vision-aided loss is switched on after 0.5M real images (`--warmup 5e5`, which is images not iterations). Otherwise training fine-tunes a converged StyleGAN2-ADA model.

BigGAN: 4 D steps per G step, D_lr = G_lr = 2e-4 in the scripts, vision-aided Adam betas (0, 0.999), warm-up 2000 iterations.

### Cited Findings
- VERIFIED (code). `stylegan2/train.py` L215–216 and L345:
  - `args.G_opt_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', lr=spec.lrate, betas=[0,0.99], eps=1e-8)`
  - `args.D_opt_kwargs = ...` (identical)
  - `args.cvD_opt_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', lr=spec.lrate, betas=[0,0.99], eps=1e-8)`

  — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/train.py)
- VERIFIED (code). `stylegan2/training/training_loop.py` L265–280: `phase_list+=[('cvD', cvD, cvD_opt_kwargs, D_reg_interval)]`, then `mb_ratio = reg_interval / (reg_interval + 1)`, `opt_kwargs.lr = opt_kwargs.lr * mb_ratio`, `opt_kwargs.betas = [beta ** mb_ratio for beta in opt_kwargs.betas]`. Each head gets its own param group: `params.append({'params':cvD.decoder[i].parameters(),**opt_kwargs})`. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/training_loop.py)
- VERIFIED (code). Update frequency (L383–415): `if 'D' in phase.name and cvD is not None: phasecvD.opt.zero_grad(...)`, then accumulate, then `phase.opt.step()`, then `#update cvD weights ... phasecvD.opt.step()`. The heads step together with every D phase. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/training/training_loop.py)
- VERIFIED (code). Warm-up and loss weight (L393–396): `if cur_nimg < warmup: lambda_= 0. else: lambda_= 1.` `train.py` L529: `parser.add_argument('--warmup', help='if training from scratch, train with standard adversarial loss for 500k images and then introduce vision-aided-loss', type=float, default=0.)`. — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/train.py)
- VERIFIED. README training details:
  - "`--warmup=0` should be number of iterations after which vision-aided loss is added (~5e5) when training from scratch."
  - Example command: `--cv input-clip-output-conv_multi_level --cv-loss multilevel_sigmoid_s --augcv ada --mirror 1 --aug ada --warmup 5e5`.
  - Package README: "We recommend adding vision-aided adversarial loss after training GAN with standard loss till few warmup_iter."

  — [stylegan2/README](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/README.md)
- VERIFIED. Paper: "During training from scratch, we train with the standard adversarial loss for the first 0.5M images and then introduce the discriminator selected by the model selection strategy." (§4.4) and "In all our experiments, we fine-tuned a well-trained StyleGAN2 model (both generator and discriminator) with our additional loss." (§4.4) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Progressive schedule: "The number of training iterations after which we add the second model is 1 million (1M) in low-shot generation settings, 4M for 1k training sample setting, and 8M for the rest. With the second and third pretrained model, we train for 1M training iterations on < 1k training sample setting and 2M otherwise." (Appendix D). README: "For dataset with training samples 1k, we initialize `--kimgs-list` to '4000,1000,1000', and for training samples >1k '8000,2000,2000'." Script: `args.kimg = 500` for the baseline before selection when not resuming (`vision-aided-gan.py` L64). — [paper](https://arxiv.org/abs/2112.09130), [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/vision-aided-gan.py)
- VERIFIED. Each new discriminator starts from the best snapshot: "The new vision-aided discriminator is added to the snapshot with the best training set FID in the previous stage." (§3.3). Code: `resumefile = ... 'network-snapshot-best.pkl'`. — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Batch size and hardware: "All experiments are done with a batch size of 16 (mini-batch std 4) on a single RTX 3090 GPU for 256 resolution, and 4 GPUs for 512, 1024 resolution datasets." (Appendix D) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED (code). BigGAN script `biggan/scripts/vision-aided-biggan-cifar10-0.1.sh`: `--batch_size 50 ... --warmup 2000 --num_D_steps 4 --G_lr 2e-4 --D_lr 2e-4 ... --G_init N02 --D_init N02 --toggle_grads --ema --use_ema --ema_start 1000`. The vision-aided D optimizer is `torch.optim.Adam(params=self.decoder.parameters(), lr=kwargs['D_lr'], betas=(kwargs['D_B1'], kwargs['D_B2']), weight_decay=0, eps=kwargs['adam_eps'])` (`vision_aided_loss/cv_discriminator.py` L149–150), with defaults `--D_B1 0.0`, `--D_B2 0.999`, `--adam_eps 1e-8` (`biggan/utils_biggan.py` L184–197, L329). Warm-up: `if itr > config['warmup']: lambda_ = 1. else: lambda_ = 0.`. Combined D loss: `(D_loss+lambda_*D_loss2).backward()`, then `D.optim.step()` and `cvD.optim.step()` inside the `num_D_steps` loop (`biggan/train_fns.py` L122–175). — [repo](https://github.com/nupurkmr9/vision-aided-gan/tree/main/biggan)
- VERIFIED. Memory cost: "The GPU memory requirement of our method is maximum when using VGG16 model at ∼ 2.5GB. Next, CLIP and DINO model with ViT-B architecture have a memory requirement of ∼ 2GB." Selecting CLIP+DINO+Swin-T gives "∼ 4.5GB of additional memory" at batch 16 on 256px. (Appendix D) — [paper](https://arxiv.org/abs/2112.09130)

### Inferences
- UNVERIFIED. The heads also call `opt.step()` during the Dreg phase, but their gradient there is a ×0 mask, and with β1=0 Adam makes an exact zero update. In effect they take one step per Dmain.

### Gaps
- No experiment varies the vision-aided loss weight. λ is binary (0 then 1) everywhere.

---

## Q6. Augmentation for vision-aided D inputs; statements on overfitting

### Takeaway
Augmentation on the vision-aided D inputs is mandatory.
- StyleGAN2 path: a separate ADA pipeline ("bgc") with its own adaptive p per vision model and target 0.3, with cutout always added after. Alternatively DiffAugment.
- Pip/BigGAN path: DiffAugment `color,translation,cutout` (translation ratio 0.125, cutout ratio 0.5), always applied inside `CVBackbone`.

Without augmentation, limited-data training collapses early.

### Cited Findings
- VERIFIED (code). Pip package (`vision_aided_loss/cvmodel.py` L194–195, L213): `if diffaug: self.policy = 'color,translation,cutout'` and `image_features.append(each(DiffAugment(images, policy=self.policy)))`. DiffAugment defaults are `rand_translation(x, ratio=0.125)` and `rand_cutout(x, ratio=0.5)` (`DiffAugment_pytorch.py` L39, L55). README: "`diffaug`: if True performs DiffAugment on vision-aided discriminator with poilcy `color,translation,cutout`. Recommended to keep this as True." BigGAN constructs it with `diffaug=True` (`biggan/train.py` L63). — [repo](https://github.com/nupurkmr9/vision-aided-gan)
- VERIFIED (code). StyleGAN2 path (`stylegan2/training/loss.py` L71–76): `img_cv = [DiffAugment(self.augment_pipe_cv(img, prob=self.augment_pipe_cv.p[i]), policy='cutout') for i in range(self.num_cv_models)]`, i.e. a separate ADA p per vision model plus cutout. The DiffAugment alternative is used when `'diffaug' in self.augment_pipe_cv`. The ADA p update per model (`training_loop.py` L440–445) runs only `if (augment_pipe_cv is not None) and (cur_nimg > warmup)`, with heuristic `adjust = np.sign(stat['Loss/signs/real' + str(i)] - ada_target_cv) * (batch_size * ada_interval) / (ada_kimg * 1000)`. Defaults: `--augpipecv bgc`, `--ada-target-cv 0.3` (`train.py` L532–533), `ada_kimg = 500` (`training_loop.py` L111). README: "`--augpipecv=bgc` ADA augmentation strategy. Note: cutout is always enabled." — [repo](https://github.com/nupurkmr9/vision-aided-gan/tree/main/stylegan2)
- VERIFIED. Paper: "When using ADA in our vision-aided adversarial loss, we employ cutout + bgc [41] policy for augmentation ... The ADA target value for the original discriminator in StyleGAN2-ADA is kept the same at 0.6. For vision-aided discriminators, we use 0.3 as the target probability for ADA in all limited data experiments. In case of finetuning from the StyleGAN2 model in the full-dataset setting on FFHQ and LSUN categories, the original discriminator has non-augmented real and fake images as input and ADA target for additional discriminators is 0.1." (Appendix D) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Low-shot choice: "For differentiable augmentation, we use ADA except for the 100-shot dataset where we find that the DiffAugment [109] works better than ADA [41], and therefore employ that." (§4.3) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Ablation (Fig. 11 caption): "Without differentiable augmentation, model training quickly collapses in limited sample setting. Even for full-dataset, using differentiable augmentation for vision-aided discriminator results in better FID. ... We also change the augmentation technique to DiffAugment [109] for both original and vision-aided discriminator and observe that it performs comparable to ADA [41]." §4.4: "differentiable augmentation ... which is one of the important factors that enable the effective use of pretrained features ... in the limited sample setting, without data augmentation, model collapses very early in training, and FID diverges." — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Overfitting statements:
  - "Naïvely using such strong, pretrained networks as a discriminator leads to the overfitting and overwhelming the generator, especially in limited data settings. We show that freezing the pretrained network (with a small, lightweight learned classifier on top, as shown in Figure 1) provides stable training when used with the original, learned discriminator." (§1)
  - "even when we adopt the latest differentiable data augmentation [41] to reduce overfitting, the discriminator still tends to overfit ... training a shallow classifier over pretrained features is a common way to adapt deep networks to a small-scale dataset, while reducing overfitting ... our method reduces the discriminator overfitting significantly." (§3.1, Fig. 3, FFHQ 1k, DINO-based D vs StyleGAN2-ADA D train/val accuracy)

  — [paper](https://arxiv.org/abs/2112.09130)

### Inferences
- UNVERIFIED. Practical recipe from the paper: (1) start from a converged GAN, or warm up 0.5M images; (2) add a frozen DINO/CLIP with a small head; (3) apply strong augmentation on its input, either ADA with target 0.3 plus cutout, or DiffAugment color+translation+cutout; (4) use label smoothing 0.8 when the linear probe is above 90%; (5) keep the original D in the loop.

### Gaps
- None for this question.

---

## Q7. Instability, divergence, and the linear-probe selection criterion

### Takeaway
The paper reports three failure modes:
- Using only the off-the-shelf D causes divergence.
- Fine-tuning the backbone doubles FID, so those runs were stopped.
- Removing augmentation collapses limited-data training.

Model selection uses a logistic-regression probe (sklearn, C=0.2, max_iter 5000) on pooled features. It is trained on half of up to ~10k real and ~10k fake samples, scored by validation accuracy on the other half, and averaged over 3 runs.

### Cited Findings
- VERIFIED. "We also observe that only using off-the-shelf models as the discriminator leads to divergence. Thus, the benefit is brought by ensembling the original discriminator and the newly added off-the-shelf models." (§3.3) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. The criterion (§3.2): "Here Fn is frozen, and C'n is a linear trainable head over the pretrained features ... For each pretrained model Fn, we train a logistic linear discriminator head to classify whether a sample comes from PX or Pθ and measure V(D'n, G) on the validation split." In the code the returned score is the mean validation **accuracy**: `linear_probe_acc = [metrics[x]['linear']['val'] ...]`, `cv_models_list[np.argmax(linear_probe_acc)]` (`stylegan2/model_selection.py` L154–160). — [paper](https://arxiv.org/abs/2112.09130), [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/model_selection.py)
- VERIFIED (code). Probe details (`stylegan2/model_selection.py`):
  - `for _ in range(3):` repeats
  - real features collected until `len(feats)*batch > 10000`, then `feats.chunk(2)` for the train/val split
  - fake features come from `G_ema(z, None)` with the same cap
  - classifier: `clf = LogisticRegression(random_state=0, max_iter=max_iter, C=0.2)` with `max_iter = 5000`
  - backbones use output type `pool`, built with `diffaug = False`
  - the generator is the best-FID snapshot when given a run directory

  — [repo](https://github.com/nupurkmr9/vision-aided-gan/blob/main/stylegan2/model_selection.py)
- VERIFIED. Paper (Appendix D): "We calculate linear probe accuracy on the average of 3 runs (variance is always less than 1.% except in 100-400 low-sample setting where it increases to ∼ 5 − 8%). For the limited sample setting, we use the complete set of real training samples and the same amount of generated samples. For the full-dataset setting, we randomly sample a subset of 10k real and generated samples ... always in the order of 5 − 10 minutes". — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Limitation: "our model selection strategy is not ideal in the low-shot settings when only a dozen samples are available. We observe increased variance in the linear probe accuracy with sample size ∼ 100 which can lead to ineffective model selection." (§5) — [paper](https://arxiv.org/abs/2112.09130)
- VERIFIED. Probe dynamics: "As we train with vision-aided discriminators, linear probe accuracy decreases for most of the pretrained models." (Fig. 6) — [paper](https://arxiv.org/abs/2112.09130)

### Inferences
- UNVERIFIED. A linear probe accuracy above 0.9 is used as a signal that D will win too easily, which is why label smoothing is switched on. This is consistent with the code rule `acc > 0.9`.

### Gaps
- The README text "--augcv=diffaugment-<policy>" does not match `train.py`, which checks the substring `'diffaug'`. The smoothing rule in `vision-aided-gan.py` checks `'diffaugment' in args.augcv`. So whether `_s` gets auto-enabled with DiffAugment depends on which spelling is passed. This is a minor code inconsistency.

---

## Q8. GigaGAN: does its discriminator use frozen DINO or CLIP? Loss, R1, lr, D steps

### Takeaway
GigaGAN's main discriminator is trained from scratch. Its only frozen pieces are:
- a CLIP text encoder for conditioning;
- an **additional Vision-Aided discriminator on a frozen CLIP ViT-B/32 image encoder**, with intermediate layers, 3×3 conv heads, modulation conditioning, and a fixed random projection taken from Projected GAN.

It does **not** use DINO. The loss is logistic (non-saturating). R1 strength is 0.2048, or "0.2048 ∼ 2.048" for the T2I base, applied lazily every 16 steps. Optimizer is AdamW with lr 0.0025 for both G and D, betas (0, 0.99), and 1 D update per G update. The vision-aided D is used only in the 64px text-to-image base model, not in the upsamplers or the ImageNet runs.

### Cited Findings
- VERIFIED. "Vision-aided adversarial loss. Lastly, we build an additional discriminator that uses the CLIP model as a backbone, known as Vision-Aided GAN [44]. We freeze the CLIP image encoder, extract features from the intermediate layers, and process them through a simple network with 3 × 3 conv layers to make real/fake predictions. We also incorporate conditioning through modulation, as in Equation 7. To stabilize training, we also add a fixed random projection layer, as proposed by Projected GAN [84]. We refer to this as LVision(G) ... Our final objective is V(G, D) = VMS-I/O(G, D) + LCLIP(G) + LVision(G), with weighting between the terms specified in Table A2." (§3.3) — [GigaGAN](https://arxiv.org/abs/2303.05511)
- VERIFIED. "where VGAN is the standard, non-saturating GAN loss [21]." (§3.3, Eq. 6) and "Finally, we use additional CLIP and Vision-Aided GAN losses [44] to improve stability." (§3.3) — [GigaGAN](https://arxiv.org/abs/2303.05511)
- VERIFIED. "Vision-aided GAN is not used for the upsampler." (§3.4) — [GigaGAN](https://arxiv.org/abs/2303.05511)
- VERIFIED. Table A2 column values (ImageNet 64 / ImageNet 64→256 / LAION&COYO 64 / LAION&COYO 64→512 / SR ImageNet 64→256):
  - "Adversarial loss type": Logistic in all columns
  - "R1 strength": 0.2048 / 0.2048 / 0.2048 ∼ 2.048 / 0.2048 / 0.2048
  - "R1 interval": 16 in all
  - "Optimizer": AdamW
  - "G learning rate" and "D learning rate": 0.0025 in all
  - "β1 for AdamW": 0.0; "β2 for AdamW": 0.99
  - "Weight decay strength": 0.00001; "Weight decay strength on attention": 0.01 for the T2I columns
  - "# D updates per G update": 1
  - "Batch size": 1024 / 256 / 512∼1024 / 192∼320 / 256
  - "CLIP loss strength": – / – / 0.2 ∼ 1.0 / 1.0 / –
  - "Vision-aided discriminator backbone": – / – / CLIP-ViT-B/32-V / – / –
  - "Iterations" for the T2I 64 model: 1350k
  - "Precision": TF32

  The caption defines "the pretrained VIT-B/32 visual encoder [71] as CLIP-ViT-B/32-V". — [GigaGAN](https://arxiv.org/abs/2303.05511)
- VERIFIED. Ablation (Table 1, 64px T2I, FID-10k / CLIP score): "+ Multi-scale training 14.92 / 0.300" → "+ Vision-aided GAN 13.67 / 0.287" → "+ Scale-up (GigaGAN) 9.18 / 0.307". — [GigaGAN](https://arxiv.org/abs/2303.05511)
- VERIFIED. The CLIP text encoder is frozen for conditioning: "take the features from the penultimate layer [80] of a frozen CLIP feature extractor [71]" (§3.2). The discriminator text branch uses "a pretrained text encoder, such as CLIP [71], followed by a few learnable attention layers." — [GigaGAN](https://arxiv.org/abs/2303.05511)

### Inferences
- UNVERIFIED. Table A2 has no explicit row for the weight on LVision, and the paper does not say whether R1 applies to the vision-aided head.

### Gaps
- There is no official GigaGAN code. Not stated in the paper: the LVision weight, which CLIP layers are tapped, augmentation on the vision-aided D input, and R1 on the vision-aided D.

---

## Q9. Other GANs or distillation methods that use a frozen DINO discriminator

### Takeaway
The best-documented frozen-DINO discriminators come from the Sauer et al. line of work:
- **StyleGAN-T** uses a frozen DINO **ViT-S/16** (v1). It has 5 heads (4 block hooks plus the patch embedding) built from spectral-norm 1D convs with local BatchNorm, a per-token hinge loss, DiffAugment color+translation+cutout, random 224 crops, and **no R1 in code**.
- **ADD** uses a frozen DINOv2 ViT-S, hinge loss, and R1 with γ=1e-5 computed on the inputs of each head rather than on pixels.

In ADD's ablation, small DINO models beat a ViT-L CLIP as the discriminator feature network. Tokenizer work (GSQ, XQ-GAN) also offers DINOv2 discriminators. I only saw those via search snippets and did not read them in full.

### Cited Findings
- VERIFIED. StyleGAN-T paper: "For the feature network, we choose a ViT-S (Dosovitskiy et al., 2021) trained with the self-supervised DINO objective ... we use five heads in our design ... We found that 1D convolutions applied on the sequence of tokens performed just as well as 2D convolutions ... We evaluate a hinge loss (Lim & Ye, 2017) independently for each token in every head." Also: "We apply differentiable data augmentation (Zhao et al., 2020) with default parameters before the feature network in the discriminator. We use random crops when training at a resolution larger than 224×224 pixels (ViT-S training resolution)." Hyperparameter table: "Discriminator's feature network DINO ViT-S/16", G and D lr 0.002 with Adam betas (0, 0.99), batch 2048. (§3.2, App. table) — [StyleGAN-T](https://arxiv.org/abs/2301.09515)
- VERIFIED (code). StyleGAN-T `networks/discriminator.py`:
  - `DINO(hooks=[2,5,8,11], hook_patch=True)` with `timm.create_model('vit_small_patch16_224_dino', pretrained=True)`, frozen with `.eval().requires_grad_(False)`
  - input `F.interpolate(x, self.img_resolution, mode='area')` then ImageNet mean/std normalisation
  - `DiffAugment(x, policy='color,translation,cutout')`
  - `RandomCrop(224)` with `p_crop=0.5`
  - head: `make_block(channels, kernel_size=1)` + `ResidualBlock(make_block(channels, kernel_size=9))`, where each block is `SpectralConv1d` → `BatchNormLocal` → `LeakyReLU(0.2)`, followed by a `SpectralConv1d(channels, 1, 1)` classifier or projection with `cmap_dim=64`

  Loss in `training/loss.py` L98–104: `F.relu(torch.ones_like(gen_logits) + gen_logits)).mean()` and `F.relu(torch.ones_like(real_logits) - real_logits)).mean()`, with `real_img.detach().requires_grad_(False)`. No R1 term appears; `grep r1|gamma` in `training/*.py` and `train.py` returns nothing. — [StyleGAN-T code](https://github.com/autonomousvision/stylegan-t)
- VERIFIED. ADD: "We use a frozen pretrained feature network F and a set of trainable lightweight discriminator heads Dϕ,k ... Following [57, 59], we use the hinge loss [32]". The D loss is "max(0, 1 − Dϕ,k(Fk(x0))) + γR1(ϕ) ... + max(0, 1 + Dϕ,k(Fk(x̂θ)))". Also: "Rather than computing the gradient penalty with respect to the pixel values, we compute it on the input of each discriminator head Dϕ,k. We find that the R1 penalty is particularly beneficial when training at output resolutions larger than 128² px." and "the R1 penalty strength γ is set to 10−5." Default: "DINOv2 ViT-S as the feature network". Ablation Table 1a (FID / CLIP score): ViT-S DINOv1 21.5 / 0.312; ViT-S DINOv2 20.6 / 0.319; ViT-L DINOv2 24.0 / 0.302; ViT-L CLIP 23.3 / 0.308, with the note "Small, modern DINO networks perform best." Distillation weight is λ = 2.5. — [ADD](https://arxiv.org/abs/2311.17042)
- UNVERIFIED (search snippet only, not read). Grouped Spherical Quantization uses a "DINO discriminator built on a DinoV2 ViT-S/14 backbone with features taken from several layers" — [GSQ arXiv 2412.02632](https://arxiv.org/pdf/2412.02632). XQ-GAN offers DINO as a selectable discriminator alongside PatchGAN and StyleGAN — [XQ-GAN arXiv 2412.01762](https://arxiv.org/pdf/2412.01762). A 2026 pixel-diffusion paper compares frozen-feature discriminators (DINOv2, DINOv2-L, DINOv3, SigLIP, DINOv2-text) — [arXiv 2609.38170](https://arxiv.org/pdf/2609.38170).

### Inferences
- UNVERIFIED. The two families differ in their defaults:
  - Kumari et al.: a frozen ViT-B **alongside** an original D trained from scratch, BCE loss with 0.8 smoothing, no penalty on the heads, ADA or DiffAugment.
  - Sauer et al. (StyleGAN-T/ADD): a frozen ViT-S as the **only** discriminator, with spectral-norm heads, hinge loss, DiffAugment and multi-hook token heads, plus R1 on head inputs in ADD.

  Kumari et al. report that using only off-the-shelf discriminators diverges in their StyleGAN2 setting. StyleGAN-T and ADD make it work with their head and loss design.

### Gaps
- I did not read the GSQ, XQ-GAN or 2609.38170 papers in full. Their exact DINO discriminator hyperparameters are unverified.
- No DINOv3 discriminator details were checked.
