# Regression loss on intermediate passes vs. final pass of an iterative-refinement generator

Method note. Every item tagged **VERIFIED** was quoted from the primary PDF (arXiv / Nature supplement) or official repository file that I downloaded and text-searched on 2026-12-18; quotes are verbatim apart from line-break joins. **UNVERIFIED** / "not stated" marks anything I could not find in the primary source. Nothing below is reported from memory. Section/table/equation identifiers are given only where I saw them in the text.

Two corrections to the premises in the brief (both VERIFIED below):
1. AlphaFold2 recycling is **not** "loss on the final recycle only". The loss is on the last *executed* recycle, whose index is sampled uniformly from 1..N_cycle, as an unbiased estimate of the *average loss over all recycles*; the supplement calls this an auxiliary loss on mid-way outputs.
2. Neither the RAFT paper nor the DETR paper contains an ablation that removes the intermediate losses. RAFT and DETR are evidence of *practice*, not of a measured final-only comparison.

---

## Q1. Diffusion theory: what does an MSE / x0-regression loss learn at high noise vs. low noise?

### Takeaway
The MSE-optimal x0 prediction at noise level t is the posterior mean, which is a blurry average at high noise and approaches the dataset mean at the highest noise; primary sources say this explicitly and treat it as the reason regression-trained few-step students are blurry. Sharp high-noise predictions are obtained only when the regression *target is made deterministic given the input* (teacher ODE output) or when the loss is distributional (GAN / score distillation).

### Cited Findings

**Karras et al. 2022 (EDM)** — [arXiv 2206.00364](https://arxiv.org/abs/2206.00364)
- VERIFIED, Fig. 1 caption: "(b) Optimal denoising result from minimizing Eq. 2 analytically (see Appendix B.3). With increasing noise level, the result approaches dataset mean."
- VERIFIED, App. B.3 Eq. 57: closed-form ideal denoiser D(x;σ) = Σ_i N(x; y_i, σ²I) y_i / Σ_i N(x; y_i, σ²I), i.e. a likelihood-weighted average of training images.
- VERIFIED, stochastic-sampler discussion: "a tendency to remove slightly too much noise — most likely due to regression toward the mean that can be expected to happen with any L2-trained denoiser [30]."
- VERIFIED, training section (choice of p_train(σ)): "at high levels the training targets are always dissimilar from the correct answer that approaches dataset average."

**Ho et al. 2020 (DDPM)** — [arXiv 2006.11239](https://arxiv.org/abs/2006.11239)
- VERIFIED: "(There is also the possibility of predicting x0, but we found this to lead to worse sample quality early in our experiments.)"
- VERIFIED: L_simple "down-weight[s] loss terms corresponding to small t ... so that the network can focus on more difficult denoising tasks at larger t terms."
- VERIFIED (progressive generation): "Large scale image features appear first and details appear last."

**Salimans & Ho 2022 (Progressive Distillation)** — [arXiv 2202.00512](https://arxiv.org/abs/2202.00512)
- VERIFIED, progressive-distillation method section: "the original data point x is not fully determined given z_t, since multiple different data points x can produce the same noisy data z_t: this means that the original denoising model is predicting a weighted average of possible x values, which produces a blurry prediction. By making sharper predictions, the student model can make faster progress during sampling." The teacher-derived target "is fully determined given the teacher model and starting point z_t, which allows the student model to make a sharp prediction".
- VERIFIED, parameterization / loss-weighting section: x-space weights for distillation are 'truncated SNR' max(SNR,1)·||x−x̂||² and 'SNR+1' (v-loss); plain SNR weighting "implicitly gives a weight of zero to data with zero SNR, and is therefore not a suitable choice for distillation." (So PD keeps weight ≥1 on x-error at high noise — but against a *deterministic teacher* target, not real data.)

**Song et al. 2023 (Consistency Models)** — [arXiv 2303.01469](https://arxiv.org/abs/2303.01469)
- VERIFIED, Sec. 6.1 / Fig. 3a: "the optimal metric for CD is LPIPS, which outperforms both ℓ1 and ℓ2 by a large margin over all training iterations. This is expected as the outputs of consistency models are images". Sec. 6: "using the LPIPS metric uniformly improves PD compared to the squared ℓ2 distance".

**Song & Dhariwal 2023 (Improved CT)** — [arXiv 2310.14189](https://arxiv.org/abs/2310.14189)
- VERIFIED: replaces LPIPS with Pseudo-Huber; weighting "reduces as noise levels increase. The rationale is that errors from minimizing consistency losses in smaller noise levels can influence larger ones and therefore should be weighted more heavily", λ(σ_i)=1/(σ_{i+1}−σ_i), "assigning smaller weights to higher noise levels."

**Liu et al. 2022 (Rectified Flow) / Liu et al. 2023 (InstaFlow)** — [2209.03003](https://arxiv.org/abs/2209.03003), [2309.06380](https://arxiv.org/abs/2309.06380)
- VERIFIED (RF): "for k = 1, we replace the L2 loss function with the LPIPS similarity [96] since it empirically brings better performance"; Fig. 16 caption: "1-rectified flow can generate blurry images using only 1,2,3 steps."
- VERIFIED (InstaFlow): "the LPIPS loss had an immediate impact on enhancing the visual quality of the distilled one-step model."

**Lin, Wang, Yang 2024 (SDXL-Lightning)** — [arXiv 2402.13929](https://arxiv.org/abs/2402.13929)
- VERIFIED: "progressive distillation with mean squared error (MSE) loss produces blurry results under 8 inference steps"; Sec. 3.1: "This explains why distillation with MSE loss produces blurry results. The student model simply does not have the capacity to match the teacher." "other distance metrics, e.g. L1 and perceptual loss [27, 77], also produce undesirable results." Sec. 3.6: "we perform distillation from 128 steps directly to 32 steps with MSE loss. We find MSE is sufficient for the early stage." (MSE used where student/target are close; adversarial below that.)

**Lin et al. 2025 (APT)** — [arXiv 2501.08316](https://arxiv.org/abs/2501.08316)
- VERIFIED: "Deterministic methods are easy to train using simple regression loss, but the results of few-step generation are very blurry"; the consistency-distilled init: "Although the generated sample x̂ is very blurry, Ĝ provides an effective initialization for the subsequent adversarial training."

**Xiao et al. 2021 (Denoising Diffusion GAN)** — [arXiv 2112.07804](https://arxiv.org/abs/2112.07804)
- VERIFIED: "When the reverse process uses larger step sizes (i.e., it has fewer denoising steps), we need a non-Gaussian multimodal distribution for modeling the denoising distribution ... multiple plausible clean images may correspond to the same noisy image." Table 2 (CIFAR-10; IS / FID / recall): main model T=4 9.63 / 3.75 / 0.57; "No latent variable" (unimodal, deterministic x0 predictor under the same adversarial training) 8.37 / 20.6 / 0.42 — "sample quality is significantly worse, suggesting the importance of multimodal denoising distributions."

**Lin & Yang 2024 (Diffusion Model with Perceptual Loss)** — [arXiv 2401.00110](https://arxiv.org/abs/2401.00110)
- VERIFIED, Sec. 3.2: "MSE leads the model to learn a distribution of pixel-wise blending. This is why diffusion models with MSE loss produce out-of-distribution samples." Self-perceptual loss is applied to the x̂0-derived x̂_t' at *every* training timestep t (t' ~ U(1,T)); Table 2 (unconditional): L_mse FID 62.32 / IS 11.18 vs L_sp 59.12 / 12.04; Table 1: SP "improves FID and IS metrics over MSE objective but has not surpassed classifier-free guidance". Sec. 6.6 reports grid artifacts from the perceptual network. Not stated: any per-noise-level breakdown of where the perceptual loss helps.

**Isola et al. 2017 (pix2pix)** — [arXiv 1611.07004](https://arxiv.org/abs/1611.07004)
- VERIFIED: "Euclidean distance is minimized by averaging all plausible outputs, which causes blurring." "L1 alone leads to reasonable but blurry results. The cGAN alone ... gives much sharper results but introduces visual artifacts ... Adding both terms together (with λ = 100) reduces these artifacts."

### Inferences
- A pointwise regression-to-real target at a high-noise pass has the posterior mean as its minimiser; the less the pass input determines the target, the blurrier the optimum. This is a statement about pointwise losses (L2/L1/LPIPS to a specific real sample), not about statistics-matching terms.
- Regression is reported to be benign where prediction and target are already close (SDXL-Lightning 128→32, Hyper-SD k=8,4; see Q3), i.e. at low noise / final pass.

### Gaps
- No source quantifies blur of x0-regression as a function of noise level for a *few-step student* specifically (EDM's Fig. 1 is for the ideal denoiser on CIFAR-10).

---

## Q2. Perception–distortion trade-off and where distortion vs. adversarial losses go

### Takeaway
Blau & Michaeli prove distortion and distribution-match cannot both be optimal and that the conflict worsens with noise; the constructive answer in later work (PMRF) is *staged*: an MMSE (blurry) estimate first, then a distribution-level transport to sharp outputs — not a distortion loss on the stage that is supposed to be sharp.

### Cited Findings

**Blau & Michaeli 2018** — [arXiv 1711.06077](https://arxiv.org/abs/1711.06077)
- VERIFIED: "The MMSE estimate is an average over all possible explanations to the measured data ... the MMSE estimate frequently 'falls off' the natural image manifold [3]. This leads to unnatural blurry reconstructions".
- VERIFIED, Theorem 2: P(D) is "1) monotonically non-increasing; 2) convex"; denoising example (Fig. 5): "the tradeoff is convex and becomes more severe at higher noise levels σ_N."
- VERIFIED: "any small improvement in distortion for an algorithm whose distortion is already low, must be accompanied by a large" loss of perceptual quality (convexity discussion).
- VERIFIED, Theorem 3 gloss: "one would never need to sacrifice more than 3dB in PSNR to obtain perfect perceptual quality. This can be achieved by drawing x̂ from the posterior distribution p_{X|Y}."
- VERIFIED, Fig. 7: generator loss "l_gen = l_MSE + λ l_adv ... λ controls the trade-off between the two" — one combined loss on the single output; the paper does not discuss multi-stage placement (not stated).

**Ohayon et al. 2024 (PMRF)** — [arXiv 2410.00418](https://arxiv.org/abs/2410.00418)
- VERIFIED, abstract: the MSE-optimal estimator under a perfect-perceptual-index constraint "can be constructed by optimally transporting the posterior mean prediction (MMSE estimate) to the distribution of the ground-truth images ... PMRF first predicts the posterior mean, and then transports the result to a high-quality image using a rectified flow model". (Only the abstract was read; numbers not extracted.)

### Inferences
- The theory supports regression on a stage whose job is to be an (acknowledged blurry) estimate, followed by a distribution-level stage; it does not support adding more distortion weight to a stage that also has to look like a sample.

### Gaps
- I found no paper that derives a perception–distortion statement for *intermediate* passes of a few-step sampler.

---

## Q3. Few-step diffusion students: reconstruction / perceptual losses on intermediate x0 predictions — what was done and what happened

### Takeaway
Published few-step students almost always apply the *same* loss to the x0 output of every student step (one step sampled per iteration), and that loss is distributional (DMD/GAN) or a teacher-target reconstruction, not regression to real data. Where a regression-to-real term was added at all student timesteps (UFOGen, Adaptive Video Distillation), it helped stability/colour but the naive version measurably damaged a few-step video student until high-deviation samples were down-weighted. One 2025–26 paper reports that supervising each intermediate pass "as if final" lowers diversity/motion.

### Cited Findings

**ADD (Sauer et al. 2023)** — [arXiv 2311.17042](https://arxiv.org/abs/2311.17042)
- VERIFIED, Sec. 3.1: student "generates samples x̂θ(x_s, s) from noisy data x_s ... sample s uniformly from a set T_student = {τ1, ..., τn} of N chosen student timesteps. In practice, we choose N = 4." Both L_adv and λ·L_distill (λ = 2.5) act on x̂θ(x_s, s) at whichever s is drawn — all four steps, same losses.
- VERIFIED, Sec. 3.3: d(x,y)=||x−y||²; "exponential weighting, where c(t) = α_t (higher noise levels contribute less)" (t here is the teacher re-noising level, not the student step).
- VERIFIED, Table 1d (FID / CLIP score, 1 student step): L_adv 20.8 / 0.315; L_distill alone 315.6 / 0.076; L_adv+λL_distill,exp 20.6 / 0.319; +sds 22.3 / 0.325; +nfsd 21.8 / 0.327. "The distillation loss on its own is not effective".
- VERIFIED, intro: prior few-step samples "often look blurry and exhibit noticeable artifacts."

**DMD (Yin et al. 2023)** — [arXiv 2311.18828](https://arxiv.org/abs/2311.18828) (one-step)
- VERIFIED, Sec. 3.3: LPIPS regression to precomputed teacher noise→image pairs (not real data) used "to ensure all modes" are kept; λ_reg = 0.25 (App.).
- VERIFIED, Table 2 (FID, CIFAR / ImageNet-64): w/o Dist. Matching 3.82 / 9.21; w/o Regress. Loss 5.58 / 5.61; DMD 2.66 / 2.62. "omitting the regression loss leads to training instability and a propensity for mode collapse"; without DM loss images "lack realism and structural integrity".

**DMD2 (Yin et al. 2024)** — [arXiv 2405.14867](https://arxiv.org/abs/2405.14867), code [sd_unified_model.py](https://github.com/tianweiy/DMD2/blob/main/main/sd_unified_model.py)
- VERIFIED, Sec. 4.1: the regression loss "is at odds with the distribution matching idea, thus inherently limiting the performance of the distilled generator to that of the teacher model. Our first improvement is to remove this loss."
- VERIFIED, Table 3 (ImageNet FID): DMD 2.62; no regression 3.48; + TTUR 2.61; + GAN 1.51.
- VERIFIED, Sec. 4.4–4.5: 4-step schedule 999/749/499/249; backward simulation: "Our generator then denoises these simulated images and the outputs are supervised with the proposed loss functions." Code: `selected_step = torch.randint(low=0, high=self.num_denoising_step, ...)` inside `@torch.no_grad() def sample_backward` — one random step per iteration gets the DMD+GAN loss; earlier steps are run without gradient.
- VERIFIED, Table 4 (SDXL 4-step; FID / patch-FID / CLIP): w/o GAN 26.90 / 27.66 / 0.328; w/o DM 13.77 / 27.96 / 0.307; w/o backward simulation 20.66 / 24.21 / 0.332; full 19.32 / 20.86 / 0.332. "Omitting the GAN loss results in oversaturated and overly smoothed images."

**Self Forcing (Huang et al. 2025)** — [arXiv 2506.08009](https://arxiv.org/abs/2506.08009), code [self_forcing_training.py](https://github.com/guandeh17/Self-Forcing/blob/main/pipeline/self_forcing_training.py)
- VERIFIED, Sec. 3.2: "a gradient truncation strategy that limits the backpropagation to only the final denoising step of each frame. Moreover ... we randomly sample a denoising step s from [1, T] ... and use the denoised output of the s-th step as the final output. This stochastic sampling approach ensures all intermediate denoising steps receive supervision signals." Code comment: "Only backprop at the randomly selected timestep"; non-selected steps run under `torch.no_grad()`.
- Not stated: an ablation of final-step-only supervision (the repo has a `last_step_only` flag; no result for it found in the paper).

**Phased DMD (Fan et al. 2025, arXiv v3 Mar 2026)** — [arXiv 2510.27684](https://arxiv.org/abs/2510.27684)
- VERIFIED, intro: vanilla multi-step DMD — "the absence of explicit constraints on intermediate generator steps compromises training stability and results in suboptimal performance". DMD2/Self-Forcing's stochastic gradient truncation (SGTS) "improves training convergence and stability by supervising all intermediate steps ... However, SGTS can terminate backward simulation after only one step during training, essentially distilling a one-step generator for that iteration. As a result, the generative diversity and motion dynamics ... are reduced to levels comparable to those of their one-step generators."
- VERIFIED, Table 2 (T2V column, 4-step 2-phase configuration; optical flow / dynamic degree): base 10.26 / 79.55%; DMD2 3.23 / 65.45%; Phased DMD 9.30 / 82.27%. The exact base model for this column was not pinned down (the setup lists Wan2.2-T2V-A14B for T2V). Table 3 (T2I diversity on Wan2.1-T2V-14B; DINOv3 cos ↓ / LPIPS ↑): base 0.708 / 0.607; vanilla DMD 0.825 / 0.522; DMD2 0.826 / 0.521; Phased 0.782 / 0.544. On Qwen-Image the two metrics disagree (DMD2 0.941 / 0.309 vs Phased 0.958 / 0.322). Caveat: authors' own comparison; Phased DMD distils one expert per SNR phase, so the gain is not attributable to supervision placement alone.

**TDM (Luo et al. 2025)** — [arXiv 2503.06674](https://arxiv.org/abs/2503.06674)
- VERIFIED: "DMD2 always aims to predict clean samples at each step which ignores the intermediate stage of diffusion ODE trajectory"; in TDM "each step only requires partial denoising and does not always need to predict a clean image, which reduces the difficulty of learning." (Authors' claim; reported training cost "1.25% and 0.57%" of DMD2 / YOSO on SDXL / PixArt-α.)

**Imagine Flash (Kohler et al. 2024)** — [arXiv 2405.05224](https://arxiv.org/abs/2405.05224) (1–3 steps)
- VERIFIED, Sec. 4.2: a reconstruction loss (squared error to a teacher-generated x̂0 target, Eq. 8) is applied at *every* student step, with a step-dependent target: "for higher values of t, the target ... displays global content similarity with the student output but with improved semantic text alignment; and for lower values of t, the target image features enhanced fine-grained details ... encourages the student to prioritize distilling structural knowledge during the early backward steps and focus on generating more refined details towards the final backward steps."
- VERIFIED, Table 3 (FID / CLIP): w/o backward distillation 44.2 / 28.2 (full: FID 35.5 per text; "characterized by increased blurriness"); w/o SRL (discriminator only) 45.9 / 25.7 ("increase in artifacts ... worse prompt alignment").

**Hyper-SD (Ren et al. 2024)** — [arXiv 2404.13686](https://arxiv.org/abs/2404.13686)
- VERIFIED: "MSE Loss is more effective when the predictions and target values are proximate (e.g., for k = 8, 4), whereas adversarial loss proves more precise as the divergence between predictions and targets increases (e.g., for k = 2, 1). Accordingly, we dynamically increase the weight of the adversarial loss and diminish that of the MSE loss across the training stages."

**UFOGen (Xu et al. 2023)** — [arXiv 2311.09257](https://arxiv.org/abs/2311.09257)
- VERIFIED, Sec. 4.1 / Eq. 6 / Alg. 1: generator loss = adversarial on x'_{t−1} + λ_KL·γ_t·||x0 − x'0||² with x'0 = Gθ(x_t, t), x_t noised *real* data, t ~ U(1..1000) — i.e. regression-to-real on the x0 prediction at every noise level. "This introduction of a reconstruction objective plays a pivotal role in enhancing the stability of the training dynamics." "the reconstruction term is essentially the training objective of diffusion models". λ_KL = 1.0, "results insensitive to slight variations". γ_t ("a time-dependent coefficient"): form not stated in the passages read.

**Adaptive Video Distillation (You et al., arXiv v1 23 Mar 2026)** — [arXiv 2603.21864](https://arxiv.org/abs/2603.21864) — closest match to the question (4-step DMD video student; teachers "Wan2.1-T2V-1.3B and Wan2.1-T2V-14B", ablation "based on the 1.3B DMD baseline")
- VERIFIED, Alg. / Sec. 3.2: in addition to DMD on the from-noise output, a regression loss on noised real video at the student's own timesteps: `y_t ← ForwardDiffusion((c_y, y) ∼ D, t ∼ T); ŷ ← G(y_t, c_y); L_reg ← RegressionLoss(ŷ, y)`, T = the few-step schedule (all passes, including high-noise ones).
- VERIFIED, Sec. 3.2: "when the student model simultaneously fits the teacher distribution and is influenced by real samples that deviate significantly from it, the optimization may converge to a suboptimal intermediate distribution ... visual artifacts such as tearing, unnatural object blending, duplication, or disappearance." Fix: weight ω_{t,s} = 1 − σ(k·(L_s − L̄_{t,s−1})) with a per-timestep EMA loss cache (k = 3.0, α = 0.95, w_reg = 2.0).
- VERIFIED, Table 2 (Instance Preservation / Dynamic Degree): teacher 92.39 / 85.56; DMD 88.88 / 72.22; +TR 85.38 / 100.00; +TR+RegLoss (naive) 83.04 / 78.61; +TR+AdaLoss 92.39 / 99.72.
- VERIFIED, App. 9.2: "for low-noise steps, the absolute value of the regression loss L_s is typically very small (often below 0.01). At this stage, the guidance from the regression loss is inherently limited, as the input already contains significant information from the real image ... our analysis primarily focuses on the impact of k during the high-noise denoising stages."
- Caveats: single preprint, authors' own metrics; the regression is on teacher-forced (noised-real) inputs, not on the student's own backward-simulated passes; no per-pass ablation (regression on last pass only vs all) is reported — not stated.

**CausVid (Yin et al. 2024)** — [arXiv 2412.07772](https://arxiv.org/abs/2412.07772)
- VERIFIED, Sec. 4.3 / Eq. 6: ODE-init regression ||Gφ({x_t^i},{t^i}) − {x_0^i}||² to teacher ODE endpoints at the student's timesteps ("we select a subset of t values that match those used in our student generator") — a regression stage at all passes used only as initialisation.
- VERIFIED, Table 4 (temporal quality / frame quality / text alignment, 4-step): ODE init with teacher "None" (regression only) 92.9 / 48.1 / 25.3; ODE init + bidirectional-teacher DMD 94.7 / 64.4 / 30.1; DMD without ODE init 93.4 / 60.6 / 29.4.

**DCM (Lv et al. 2025)** — [arXiv 2506.03123](https://arxiv.org/abs/2506.03123) (4-step video consistency student)
- VERIFIED, abstract/intro: "a significant discrepancy in the optimization gradients and loss contributions across different timesteps ... the student model may learn different patterns with distinct training dynamics when distilled with high-noise and low-noise samples." Remedy: separate semantic (high-noise) and detail (low-noise) experts with *different extra losses* — Temporal Coherence loss on the semantic expert, GAN + Feature Matching on the detail expert only.
- VERIFIED, Table 3 (VBench total): (1) baseline 80.30; (2) + optimisation decoupling 83.08; (4) + TC 83.42; (5) + GAN/FM 83.71; (6) all 83.80.

**Diffusion2GAN (Kang et al. 2024)** — [arXiv 2405.05967](https://arxiv.org/abs/2405.05967) (one-step; metric choice only)
- VERIFIED: "direct regression produces blurry outputs"; Table 1 (FID, SD1.5 ODE distillation): MSE 110.55; Pseudo-Huber 87.60; LatentLPIPS 67.17; LPIPS (pixel) 25.94; E-LatentLPIPS 22.95.

**P2 weighting (Choi et al. 2022)** — [arXiv 2204.00227](https://arxiv.org/abs/2204.00227); **Min-SNR (Hang et al. 2023)** — [arXiv 2303.09556](https://arxiv.org/abs/2303.09556)
- VERIFIED (P2, Sec. 3.1–3.2): "diffusion models learn coarse features (e.g., global color structure) at steps of small SNRs (0–10⁻²), perceptually rich contents at medium SNRs (10⁻²–10⁰), and remove remaining noise at large SNRs"; weighting "assign[s] minimal weights to the unnecessary clean-up stage".
- VERIFIED (Min-SNR, Sec. 3.4, 4.2): for x0-prediction w_t = min{SNR(t), γ}, γ = 5; with constant x0 weight the model "is effective for high noise intensities, it performs poorly at low noise intensities. Conversely, the SNR weighting strategy exhibits the opposite behavior." (Under SNR-type weights the x0-MSE at high noise carries weight ≈ SNR ≪ 1.)
- Both concern many-step diffusion training, not few-step students.

**Heek et al. 2024 (Multistep Consistency Models)** — [arXiv 2403.06807](https://arxiv.org/abs/2403.06807)
- VERIFIED: with deterministic x-prediction steps "this integration error causes samples to become blurry"; aDDIM "inflates the noise prediction to correct for" it. (Shows the blur of mean-type intermediate predictions propagates to the final sample unless corrected.)

### Inferences
- Practice is "same loss on every pass's x0 output" (ADD, DMD2, Self Forcing, UFOGen, AVD) or "pass-specific target/loss" (Imagine Flash, DCM, Hyper-SD, TDM, Phased DMD). I found no published student that uses *pointwise regression to real data on high-noise passes only as an add-on to DM* and reports it as beneficial without down-weighting.
- The one direct measurement (AVD Table 2) says a naive regression-to-real at all student timesteps hurt (83.04 vs 85.38 instance preservation; 78.61 vs 100.00 dynamic degree), and the authors locate the sensitivity at the high-noise timesteps.

### Gaps
- No paper found that ablates "regression on final pass only" vs "regression on all passes" inside a single few-step student with everything else fixed.
- Lin & Yang 2024, P2, Min-SNR give no few-step results. LADD, SiD, Moment-Matching distillation, APT2/Seaweed were not opened.
- γ_t in UFOGen and the exact RegressionLoss space (ε vs x0) weighting in AVD beyond Eq. 5–7 were not fully pinned down.

---

## Q4. Deep supervision in iterative refinement outside diffusion (analogies with measured ablations)

### Takeaway
Outside diffusion the dominant recipe is: loss on every iteration, later iterations weighted more (RAFT γ^{N−i}), and the carried estimate detached between iterations. Measured ablations support intermediate supervision as an optimisation/stability aid (stacked hourglass, DEQ-Flow, AlphaFold2) — in all of these the intermediate target is the *same deterministic ground truth*, so there is no blur penalty for supervising early.

### Cited Findings

**RAFT (Teed & Deng 2020)** — [arXiv 2003.12039](https://arxiv.org/abs/2003.12039), code [train.py](https://github.com/princeton-vl/RAFT/blob/master/train.py), [core/raft.py](https://github.com/princeton-vl/RAFT/blob/master/core/raft.py)
- VERIFIED, Sec. 3.4 Eq. 7: L = Σ_{i=1..N} γ^{N−i} ||f_gt − f_i||₁, "exponentially increasing weights ... γ = 0.8". Code: `i_weight = gamma**(n_predictions - i - 1)`.
- VERIFIED: "For every update, ∆f + f_k, we only backpropgate the gradient through the ∆f branch, and zero the gradient through the f_k branch as suggested by [20]." Code: `coords1 = coords1.detach()` at the top of each iteration.
- Not stated: Table 2 ablations contain no "final-iteration-only loss" or γ sweep (searched the paper text; none found). A web search for such an ablation in follow-ups returned none.

**Hofinger et al. 2020 (ref. [20] of RAFT)** — [arXiv 1912.10739](https://arxiv.org/abs/1912.10739)
- VERIFIED, abstract: "The typical operations performed at each pyramid level can lead to noisy, or even contradicting gradients across levels. We show and discuss how properly blocking some of these gradient components leads to improved convergence and ultimately better performance."
- VERIFIED, Table 2 (pre-trained models, EPE as printed under the column heads Flying Things / Sintel final / Sintel clean): HD3 baseline re-trained 12.52 / 13.38 / 3.06 → + gradient stopping only 7.98 / 4.06 / 1.86. "Gradient stopping is often responsible for a large gap w.r.t. to both baseline HD3 models".

**DEQ-Flow (Bai et al. 2022)** — [arXiv 2204.08442](https://arxiv.org/abs/2204.08442)
- VERIFIED, Sec. 3.3 Eq. 7: L_total = ||f* − f_gt||² (main, final fixed point) + γ||f^[i] − f_gt||² (one randomly chosen intermediate solver state), "γ < 1 ... inspired by the dense step-wise deep supervision used by ... RAFT ... we apply this in a sparse manner, with our primary goal being correcting instability."
- VERIFIED, Fig. 4 text: "fixed-point correction significantly outperforms the standard IFT training protocol by about 9%, and reduces the fixed-point error by ... over 60%. Moreover, we find that the significant improvement in stability quickly diminishes as we apply more corrections, which suggests a sparse correction scheme." Gradients are 1-step (no BPTT through earlier iterations).

**DETR (Carion et al. 2020)** — [arXiv 2005.12872](https://arxiv.org/abs/2005.12872), code [main.py](https://github.com/facebookresearch/detr/blob/main/main.py)
- VERIFIED, "Auxiliary decoding losses": "We found helpful to use auxiliary losses [1] in decoder during training, especially to help the model output the correct number of objects of each class. We add prediction FFNs and Hungarian loss after each decoder layer. All predictions FFNs share their parameters."
- VERIFIED, "Number of decoder layers": "Both AP and AP50 improve after every layer, totalling into a very significant +8.2/9.5 AP improvement between the first and the last layer."
- Not stated: no ablation removing the auxiliary losses in the paper (the repo exposes `--no_aux_loss`, "Disables auxiliary decoding losses (loss at each layer)", without a reported number). Weighting: equal (not stated otherwise). Detach: none described.

**Deformable DETR (Zhu et al. 2020) / DINO (Zhang et al. 2022)** — [2010.04159](https://arxiv.org/abs/2010.04159), [2203.03605](https://arxiv.org/abs/2203.03605)
- VERIFIED (Def-DETR App. A.4): "To stabilize training, similar to Teed & Deng (2020), the gradients only back propagate through ∆b^d ..., and are blocked at σ⁻¹(b̂^{d−1})." Table: Deformable DETR 43.8 AP → + iterative bounding box refinement 45.4 AP.
- VERIFIED (DINO Sec. 3.5): with detach ("look forward once") "the parameters of layer i are updated based on the auxiliary loss of boxes b_i only"; "look forward twice" lets layer-(i+1)'s loss also reach layer i. Table 4: row 4 47.0 AP → row 5 (+LFT) 47.4 AP. (Letting one extra stage of gradient through gave +0.4 AP; full detach was already stable.)

**Stacked Hourglass (Newell et al. 2016)** — [arXiv 1603.06937](https://arxiv.org/abs/1603.06937)
- VERIFIED: "a loss is applied to the predictions of all hourglasses using the same ground truth" (MSE on heatmaps; equal weights; weights not shared; no detach described).
- VERIFIED, ablation text: intermediate supervision in a single hourglass "does offer an improvement to performance, but not enough to surpass the improvement when stacking is included (HG-Stacked-Int)"; 2-/4-/8-stack final accuracy "87.4% to 87.8% to 88.1%", mid-network predictions "84.6%, 86.5%, and 87.1%". Conclusion: "Intermediate supervision is critical for training the network". Exact with/without numbers: only in Fig. 8 curves (not stated numerically).

**Deeply-Supervised Nets (Lee et al. 2015)** — [arXiv 1409.5185](https://arxiv.org/abs/1409.5185)
- VERIFIED, Eq. 3 and text: companion hinge losses at hidden layers, weight α_m, thresholded at γ so the term "vanishes and no longer plays role in the learning process"; optional decay "α_m × 0.1 × (1 − t/N) → α_m to enforce the second term to vanish after certain number of iterations"; "the overall goal of producing good classification of the output layer is not altered and the companion objective just acts as a proxy or regularization."
- VERIFIED, Table 1: MNIST error 0.39% (DSN) vs 0.53% (CNN [13]); CIFAR-10 9.78% (no augmentation).

**Cascade R-CNN (Cai & Vasconcelos 2018)** — [arXiv 1712.00726](https://arxiv.org/abs/1712.00726)
- VERIFIED, Eq. 8: each stage t has its own loss with its own IoU threshold u_t > u_{t−1}; "each regressor f_t in the cascade is optimized w.r.t. the sample distribution {b^t} arriving at the corresponding stage".
- VERIFIED, Table 1 (AP): FPN+ baseline 34.9; Iterative BBox (single-stage-trained head reapplied at inference) 35.4; Cascade R-CNN (every stage trained on its own inputs) 38.9. Detach between stages: not stated in the paper.

**AlphaFold2 (Jumper et al. 2021, Supplementary Methods)** — [Nature supplement PDF](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03819-2/MediaObjects/41586_2021_3819_MOESM1_ESM.pdf)
- VERIFIED, Sec. 1.10 Alg. 31: `N' = uniform(1, N_cycle)`; per iteration `outputs ← stopgrad(outputs)  # no gradients between iterations`; `return loss(outputs)  # only the final iteration's outputs are used`. N_cycle = 4.
- VERIFIED, Eq. 48 and text: objective is "the average loss of the model over all iterations"; sampling N' is "an unbiased Monte Carlo estimate of this objective". "Importantly, it also acts as auxiliary loss for the model, requiring to provide plausible outputs mid-way through the inference." "While stopping the gradients between iterations leads to a bias in the gradients, we find that does not hamper training."
- VERIFIED, Sec. 1.8 / Alg. 20: Structure module (8 layers) has "Auxiliary losses in every iteration" (L_aux = mean over layers; total loss 0.5·L_FAPE + 0.5·L_aux + ...), and "No rotation gradients between iterations to stabilize training": "this improves the stability of training, presumably by removing the lever effects".
- VERIFIED, Sec. 1.13: "careful handling of the structure and intermediate losses (using both end-to-end structure gradients and providing intermediate loss gradients in recycling) is important to achieving full accuracy." Numeric ablation deltas are in the main-paper figure (not extracted).

**Analog Bits self-conditioning (Chen et al. 2022) / RIN (Jabri et al. 2022)** — [2208.04202](https://arxiv.org/abs/2208.04202), [2212.11972](https://arxiv.org/abs/2212.11972)
- VERIFIED (Analog Bits): "With some probability (e.g., 50%), we set x̃0 = 0 which falls back to modeling without Self-Conditioning. At other times, we first estimate x̃0 = f(x_t, 0, t) and then use it for Self-Conditioning. Note that we do not backpropagate through the estimated x̃0". Alg. 1: `x_pred = stop_gradient(x_pred)`. So the first-pass estimate is trained directly by the same loss on the 50% of iterations where it is the output; on the other 50% only the second pass gets loss.
- VERIFIED: Fig. 5 / text: "Self-Conditioning greatly improves the performance across different binary encodings ... also leads to improved FIDs for continuous diffusion"; App. figure: ImageNet 64×64 UINT8(RAND) "W/o Self-Conditioning, FID=90.7" vs "W/ previous estimate ..., FID=12.3".
- VERIFIED (RIN Sec. 2.3): latent self-conditioning avoids "unrolling iterations and learning with backpropagation through time"; `latents = stop_gradient(latents)`.

**IRCNN / RecycleNet** — not researched: "IRCNN" is ambiguous (several unrelated papers) and no specific primary source was identified. UNVERIFIED / gap.

### Inferences
- Wherever the per-iteration target is a single deterministic ground truth, intermediate supervision is at worst neutral and often needed for convergence; the benefit saturates quickly (DEQ-Flow: one sparse correction suffices; RAFT: early iterations get weight 0.8^{N−i}).
- These analogies do not transfer the *sign* of the effect to a generative pass whose regression target is under-determined by its input (Q1): there the intermediate target itself is the wrong thing to hit sharply.

### Gaps
- No final-only ablation in RAFT or DETR papers. Hourglass with/without numbers are only graphical.

---

## Q5. Stop-gradient between stages: is last-stage supervision from a detached input enough when earlier stages are trained by a different loss?

### Takeaway
Detaching between stages is standard and reported harmless or stabilising — but in every verified case the earlier stages still receive their *own* direct loss (same loss, sampled or summed). I found no primary evidence about earlier stages trained by a *different* loss while the regression acts only on the last stage; the nearest evidence (DCM, Imagine Flash, Hyper-SD, Phased DMD) favours giving high-noise and low-noise passes different objectives rather than the same regression.

### Cited Findings
- AlphaFold2: stopgrad between recycles "does not hamper training", and every recycle is supervised in expectation (VERIFIED, Sec. 1.10; see Q4) — [supplement](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03819-2/MediaObjects/41586_2021_3819_MOESM1_ESM.pdf).
- RAFT / Deformable DETR: detach the carried estimate each iteration "to stabilize training", with a loss on every iteration (VERIFIED) — [RAFT](https://arxiv.org/abs/2003.12039), [Def-DETR](https://arxiv.org/abs/2010.04159). DINO: relaxing the detach by one stage gave +0.4 AP (VERIFIED, Table 4) — [DINO](https://arxiv.org/abs/2203.03605). Hofinger: stopping cross-level gradients improved EPE 13.38 → 4.06 (VERIFIED) — [1912.10739](https://arxiv.org/abs/1912.10739).
- Self-conditioning: stop-gradient on the previous estimate; first pass trained directly half the time (VERIFIED) — [Analog Bits](https://arxiv.org/abs/2208.04202).
- DMD2 / Self Forcing: earlier passes run under no-grad; one random pass per iteration gets the loss, so each pass is trained only by its own output's loss (VERIFIED, code) — [DMD2 code](https://github.com/tianweiy/DMD2/blob/main/main/sd_unified_model.py), [Self-Forcing code](https://github.com/guandeh17/Self-Forcing/blob/main/pipeline/self_forcing_training.py).
- Phased DMD: without constraints on intermediate steps, vanilla multi-step DMD is unstable/suboptimal; constraining each as a clean-image generator costs diversity/motion (VERIFIED quotes; see Q3) — [2510.27684](https://arxiv.org/abs/2510.27684).
- Different objectives per noise range in one student system: DCM (TC loss on high-noise expert, GAN+FM on low-noise expert; VBench 80.30 → 83.80), Imagine Flash (structure targets at high t, detail targets at low t), Hyper-SD (MSE where targets are near, adversarial where far) (all VERIFIED; see Q3) — [DCM](https://arxiv.org/abs/2506.03123), [Imagine Flash](https://arxiv.org/abs/2405.05224), [Hyper-SD](https://arxiv.org/abs/2404.13686).

### Inferences
- With detached inputs, a loss on the last pass cannot shape earlier passes at all; earlier passes are exactly as good as their own loss makes them. The literature's requirement is therefore "every pass has *some* direct loss", which a distribution-matching loss on the intermediate passes satisfies; it is not "every pass has the *regression* loss".

### Gaps
- No controlled experiment found on mixed objectives (DM on early passes, regression on last) vs uniform objectives within one shared-weight student.

---

## Q6. Explicit negative / positive results

### Takeaway
Negative: naive regression-to-real at all student timesteps degraded a 4-step DMD video student (AVD); regression-type objectives cap or fight distribution matching (DMD2) and give blurry few-step outputs (PD, SDXL-Lightning, APT, CausVid ODE-only row); treating each intermediate pass as a clean-sample generator lowered diversity/motion (Phased DMD). Positive: some reconstruction term improves stability / mode coverage / colour (DMD, UFOGen, Imagine Flash SRL, AVD adaptive), and intermediate supervision is needed for convergence in deterministic-target refinement (hourglass, DEQ-Flow, AlphaFold2).

### Cited Findings
- Negative, measured: AVD Table 2 naive RegLoss 83.04 / 78.61 vs without 85.38 / 100.00 (instance preservation / dynamic degree) — [2603.21864](https://arxiv.org/abs/2603.21864). VERIFIED.
- Negative, measured: CausVid Table 4 regression-only 4-step student frame quality 48.1 vs 64.4 with DMD — [2412.07772](https://arxiv.org/abs/2412.07772). VERIFIED.
- Negative, measured: Phased DMD Table 2 optical flow 3.23 (DMD2/SGTS) vs 9.30 (phased) vs 10.26 (base) — [2510.27684](https://arxiv.org/abs/2510.27684). VERIFIED (confounded by added expert).
- Negative, stated: DMD2 "at odds with the distribution matching idea" — [2405.14867](https://arxiv.org/abs/2405.14867). VERIFIED. Note DMD2 without regression and without TTUR was worse (3.48 vs 2.62), i.e. removal needed a replacement stabiliser.
- Positive, measured: DMD Table 2 w/o regression 5.58 / 5.61 vs 2.66 / 2.62 — [2311.18828](https://arxiv.org/abs/2311.18828); Imagine Flash Table 3 w/o SRL FID 45.9 vs 35.5 — [2405.05224](https://arxiv.org/abs/2405.05224); AVD adaptive regression 92.39 / 99.72 — [2603.21864](https://arxiv.org/abs/2603.21864); UFOGen reconstruction "pivotal ... stability" (qualitative) — [2311.09257](https://arxiv.org/abs/2311.09257). VERIFIED.
- Positive, measured (non-generative): DEQ-Flow fixed-point correction ≈9% better AEPE, >60% lower residual — [2204.08442](https://arxiv.org/abs/2204.08442); hourglass "critical for training" — [1603.06937](https://arxiv.org/abs/1603.06937); AlphaFold2 intermediate losses "important to achieving full accuracy" — [supplement](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03819-2/MediaObjects/41586_2021_3819_MOESM1_ESM.pdf). VERIFIED.

### Inferences
- The positive generative results are for reconstruction terms whose target is consistent with what that pass can determine (teacher ODE pair, step-shifted teacher target, down-weighted real target); the negative ones are for targets the pass cannot determine.

### Gaps
- No diversity measurement isolating an intermediate *regression* loss (as opposed to intermediate DM supervision) was found.

---

## Synthesis table and implication

### Takeaway
Across 20+ primary sources, "supervise every pass" is the norm, but with the pass's own appropriate objective; "the same pointwise regression on every pass" is supported only where the target is deterministic given the pass input.

### Cited Findings

| Work | Iterations | Loss on all iterations or last | Weighting | Detach between iterations? | Ablation result |
|---|---|---|---|---|---|
| RAFT [2003.12039](https://arxiv.org/abs/2003.12039) | 12 in training (repo default `--iters 12`); 32 (Sintel) / 24 (KITTI) at test | all (L1 to GT) | γ^{N−i}, γ = 0.8 | yes (f_k branch) | none for final-only (not stated) |
| Hofinger [1912.10739](https://arxiv.org/abs/1912.10739) | pyramid levels | all levels | not extracted | yes (the contribution) | Table 2 "Sintel final" EPE 13.38 → 4.06 with gradient stopping (pre-trained models) |
| DEQ-Flow [2204.08442](https://arxiv.org/abs/2204.08442) | solver steps to fixed point | final + 1 sparse intermediate | γ < 1 on intermediate | yes (1-step gradient) | ≈9% AEPE gain, >60% lower residual; more corrections give little |
| DETR [2005.12872](https://arxiv.org/abs/2005.12872) | 6 decoder layers | all (Hungarian) | equal (not stated otherwise) | no (not described) | none for removal; +8.2 AP first→last layer |
| Deformable DETR / DINO [2010.04159](https://arxiv.org/abs/2010.04159), [2203.03605](https://arxiv.org/abs/2203.03605) | 6 decoder layers, box refinement | all | not stated | yes ("to stabilize training"); DINO relaxes by one layer | refinement 43.8 → 45.4 AP; look-forward-twice 47.0 → 47.4 AP |
| Stacked Hourglass [1603.06937](https://arxiv.org/abs/1603.06937) | 2–8 stacks | all (MSE, same GT) | equal | no | "critical for training"; 87.4 / 87.8 / 88.1% for 2/4/8 stacks |
| DSN [1409.5185](https://arxiv.org/abs/1409.5185) | hidden layers | all (companion hinge) | α_m, thresholded, optionally decayed to 0 | no | MNIST 0.53 → 0.39% error |
| Cascade R-CNN [1712.00726](https://arxiv.org/abs/1712.00726) | 3 stages | all, stage-specific IoU target | λ = 1 per stage | not stated | 35.4 (iterative, single-stage-trained) → 38.9 AP |
| AlphaFold2 recycling [supplement 1.10](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03819-2/MediaObjects/41586_2021_3819_MOESM1_ESM.pdf) | 4 recycles | one uniformly sampled recycle per step = average over all in expectation | uniform | yes | stopgrad "does not hamper training"; intermediate losses "important to achieving full accuracy" |
| AlphaFold2 structure module [supplement 1.8](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03819-2/MediaObjects/41586_2021_3819_MOESM1_ESM.pdf) | 8 layers | all (aux FAPE + torsion) + final FAPE | 0.5 final, 0.5 mean of aux | rotations only | "improves the stability of training" |
| Analog Bits self-cond. [2208.04202](https://arxiv.org/abs/2208.04202) | 2 passes in training | last; first pass directly 50% of the time | 50/50 | yes | ImageNet-64 UINT8(RAND) FID 90.7 → 12.3 |
| Progressive Distillation [2202.00512](https://arxiv.org/abs/2202.00512) | N → N/2 student steps | all steps (x-space MSE to teacher 2-step target) | max(SNR,1) or SNR+1 | n/a (single step trained) | real-data target "blurry"; teacher target "sharp" |
| ADD [2311.17042](https://arxiv.org/abs/2311.17042) | 4 student timesteps | all (adv + distill on x̂0), one sampled | λ = 2.5; c(t) = α_t / SDS / NFSD | n/a (noised real input) | FID 20.8 adv-only, 315.6 distill-only, 20.6 both |
| DMD2 [2405.14867](https://arxiv.org/abs/2405.14867) | 4 (999/749/499/249) | all (DMD + GAN on x̂0), one sampled | uniform over steps | yes (no-grad backward simulation) | regression removed; SDXL FID 19.32 vs 26.90 w/o GAN, 20.66 w/o backward sim. |
| Self Forcing [2506.08009](https://arxiv.org/abs/2506.08009) | 4 | all (DMD/SiD/GAN), one sampled as "final" | uniform | yes | final-only not ablated (not stated) |
| Phased DMD [2510.27684](https://arxiv.org/abs/2510.27684) | 4, two phases | each phase supervised at its own SNR level, not as clean output | per phase | yes | optical flow 3.23 (DMD2) → 9.30; Wan2.1 diversity LPIPS 0.521 → 0.544 (Qwen-Image metrics mixed) |
| Imagine Flash [2405.05224](https://arxiv.org/abs/2405.05224) | 1–3 | all (step-shifted teacher reconstruction + adv) | not stated | backward distillation (details not extracted) | FID 35.5; 45.9 w/o SRL; 44.2 w/o backward distillation |
| Hyper-SD [2404.13686](https://arxiv.org/abs/2404.13686) | 8→4→2→1 segments | all segments | MSE weight down, adversarial up as segments shrink | n/a | qualitative statement only |
| UFOGen [2311.09257](https://arxiv.org/abs/2311.09257) | t ~ U(1..1000), 1-step inference | all t: adv + x0 regression to real | λ_KL = 1.0 · γ_t | n/a | "pivotal ... stability" (qualitative) |
| Adaptive Video Distillation [2603.21864](https://arxiv.org/abs/2603.21864) | 4 | DMD on from-noise output; regression to real at all student timesteps (noised real input) | w_reg = 2.0 · adaptive ω_{t,s} | n/a | naive 83.04 / 78.61; adaptive 92.39 / 99.72; none 85.38 / 100.00 |
| CausVid [2412.07772](https://arxiv.org/abs/2412.07772) | 4 | ODE regression at all student timesteps (init only), then DMD | not stated | not extracted | frame quality 48.1 regression-only vs 64.4 with DMD |
| DCM [2506.03123](https://arxiv.org/abs/2506.03123) | 4, two experts | all; different extra loss per noise range | not extracted | n/a | VBench 80.30 → 83.08 (decoupling) → 83.80 |

### Inferences
**Inference (mine, not a cited fact).** The evidence does not support the claim that a regression-to-real term "needs" to be on the high-noise intermediate passes of a few-step student that already receive a distribution-matching loss. (i) What the refinement literature shows to be necessary is that every pass has *a* direct training signal on its own output, with the carried estimate detached; a DM loss on each intermediate pass already satisfies that, exactly as in DMD2 and Self Forcing. (ii) A pointwise squared-error term at a high-noise pass has the posterior mean as its optimum (EDM, Progressive Distillation, Blau & Michaeli: trade-off "more severe at higher noise levels"), so it pulls against the DM loss there; the only direct measurement in a comparable 4-step DMD video student (Adaptive Video Distillation, one 2026 preprint, teacher-forced inputs) found the naive version harmful and recovered only by down-weighting high-deviation samples, with the sensitivity located at the high-noise steps. (iii) Regression is reported as benign or useful where the pass input nearly determines the target — the low-noise / final pass (SDXL-Lightning, Hyper-SD, AVD App. 9.2) — which matches final-pass-only placement. (iv) If intermediate regression is ever tried, the precedents point to small or decaying weights on early passes (RAFT γ^{N−i}, DSN decay, ADD c(t) = α_t, SNR-type weights) and to coarse / structural targets rather than detail targets (Imagine Flash, P2's "coarse" stage). The statistics-matching parts of such a term (per-channel mean / std / total variation) are distribution-level summaries rather than pointwise regression, so the posterior-mean blur argument applies to them less than to block-matched level / contrast / pattern errors; no source tested this distinction, so it is my reasoning only. The main residual risk of final-only placement suggested by this literature is not blur but drift of the intermediate passes that the final pass must then repair (Phased DMD's "absence of explicit constraints on intermediate generator steps" remark) — which is a question about whether the DM loss alone keeps those passes well-behaved, not about regression.

### Gaps
- No controlled final-only vs all-passes regression ablation exists in the sources read; the conclusion above rests on theory plus one closely matching preprint and several adjacent results.
- Not opened: LADD, SiD, Moment-Matching distillation, APT2, Freirich et al. (PD theory), Whang et al. (predict-and-refine), main-text AlphaFold2 ablation figure, IRCNN/RecycleNet.
- Section numbers for a few quotes (EDM, DDPM, Progressive Distillation, iCT, DDGAN) are described by passage rather than number because the extracted text did not expose the headings.
