# DMD / VSD / SiD when the real teacher sees privileged information (ground truth or future frames) and when a paired regression anchor is added

Labels used in these notes:
- **[QUOTED]** means the text or number was taken from the cited source, read in this session.
- **[DERIVED]** means I derived it here. These are not claims from the literature. Each derivation states its assumptions.
- **[UNVERIFIED]** means it comes from prior knowledge and was not re-read in this session. Check before citing.

Notation:
- c is the context the student sees (past frames, prompt, actions).
- y is the privileged variable. It is either the clean target x0 itself or the ground-truth future frames.
- q_θ(x|c) is the student, written q.
- q_t and p_t are distributions after the forward noising x_t = α_t x + σ_t ε.
- s_real(x_t | c, y) = ∇ log p_t(x_t | c, y) is the privileged teacher score.
- s_fake(x_t | c) = ∇ log q_t(x_t | c) is the fake score.

---

## Q1. DMD1's paired regression loss: why it was added, its weight, results with and without it, and why DMD2 removed it

### Takeaway
DMD1 added an LPIPS regression from fixed noise z to the teacher's deterministic ODE output y = Φ(z), with weight λ_reg = 0.25. Its stated purpose was to prevent the mode collapse or mode dropping that the reverse-KL score difference allows.

Removing it hurt FID in DMD1: 2.62 → 5.61 on ImageNet-64 and 2.66 → 5.58 on CIFAR-10. DMD2 dropped it for three reasons: the pairs are expensive, the loss "upper-bounds" the student by the teacher, and it is "at odds with" distribution matching. DMD2 replaced its stabilising role with a two time-scale update rule (5 fake-score updates per generator update), and replaced the teacher-bound with a GAN on real images.

### Cited Findings
- [QUOTED] The DMD1 regression loss is L_reg = E_{(z,y)~D} ℓ(G_θ(z), y), with ℓ = LPIPS (Sec. 3.3, Eq. 9). Each pair is a Gaussian noise z and the teacher's output y from a deterministic ODE solver. The total loss is D_KL + λ_reg·L_reg with "λ_reg = 0.25 unless otherwise specified"; it is 0.5 for unconditional CIFAR-10, and a sweep from 0.1 to 1 appears for LAION-6+ (Table 5). — [Yin et al., DMD, CVPR 2024, arXiv 2311.18828](https://arxiv.org/html/2311.18828)
- [QUOTED] Dataset sizes (App. B):
  - CIFAR-10: Heun solver, 18 steps; 100k class-conditional pairs or 500k unconditional pairs.
  - ImageNet-64: Heun solver, 256 steps; 25k pairs.
  - LAION-Aesthetic 6.25+: PNDM solver, 50 steps; 500k pairs.
  - LAION-Aesthetic 6+: PNDM solver, 50 steps; 12M pairs.
  - When CFG is used, the pairs are sampled from the guided model (Sec. 3.4).

  — [DMD, arXiv 2311.18828](https://arxiv.org/html/2311.18828)
- [QUOTED] Why the loss was added (Sec. 3.3): the score-difference objective "is susceptible to mode collapse/dropping", because the score is invariant to scaling of the density. The regression is used "to ensure all modes are preserved". Sec. 1 says it "serves as an effective regularizer in the presence of the distribution matching loss". — [DMD](https://arxiv.org/html/2311.18828)
- [QUOTED] Ablation (Table 2, FID):

  | Variant | CIFAR-10 | ImageNet-64 |
  |---|---|---|
  | Without distribution matching | 3.82 | 9.21 |
  | Without regression loss | 5.58 | 5.61 |
  | Full DMD | 2.66 | 2.62 |

  Sec. 4.2 says "omitting the regression loss leads to training instability and a propensity for mode collapse". The no-regression run also lowered the learning rate to 1e-5 "to prevent training divergence" (App. C.2), so the comparison is not perfectly controlled. — [DMD](https://arxiv.org/html/2311.18828)
- [QUOTED] The DMD gradient is Eq. 7: ∇_θ D_KL ≃ E[w_t α_t (s_fake(x_t,t) − s_real(x_t,t)) dG/dθ].
  - Real score: s_real = −(x_t − α_t μ_base(x_t,t))/σ_t² (Eq. 4).
  - Weighting: w_t = (σ_t²/α_t)·CS/‖μ_base(x_t,t) − x‖₁ (Eq. 8).
  - Timesteps: t ~ U(0.02T, 0.98T).
  - The real score uses the CFG-guided mean, and the fake score is not modified (Sec. 3.4).
  - In DMD1 the real score is conditioned only on what the student also sees (class or text). There is no privileged conditioning.

  — [DMD](https://arxiv.org/html/2311.18828)
- [QUOTED] DMD2 gives three reasons for removing the regression loss:
  - It requires "creating millions of noise-image pairs by running the full sampling steps of the teacher model".
  - "It causes the student's quality to be upper-bounded by the teacher's" (Sec. 1).
  - It "is at odds with the distribution matching idea" (Sec. 4.1).

  — [Yin et al., DMD2, NeurIPS 2024, arXiv 2405.14867](https://arxiv.org/html/2405.14867)
- [QUOTED] Without the regression loss, DMD2 reports training "leads to training instabilities and significantly degrades quality", and the loss "fluctuates significantly, without converging to a stable point" (Sec. 4.2). Its fix: "using 5 fake score updates per generator update, without the regression loss, provides good stability" (Sec. 4.2; App. F.2). — [DMD2](https://arxiv.org/html/2405.14867)
- [QUOTED] DMD2 ImageNet-64 ablation (Sec. 5.3 / Table 3, FID):
  - Without the regression loss: 3.48.
  - Adding TTUR: 2.61 (DMD1 with regression: 2.62).
  - Adding the GAN: 1.51.
  - The table layout in the HTML is garbled, so the mapping of two other entries (2.56, 2.52) to configurations could not be confirmed.

  — [DMD2](https://arxiv.org/html/2405.14867)
- [QUOTED] DMD2 SDXL ablation (Table 4, FID):

  | Variant | FID |
  |---|---|
  | Without GAN | 26.90 |
  | Without distribution matching (GAN only) | 13.77 |
  | Without backward simulation | 20.66 |
  | Full DMD2 | 19.32 |

  FID favours the GAN-only variant here. DMD2 relies on human preference for quality. — [DMD2](https://arxiv.org/html/2405.14867)

### Inferences
- [DERIVED] Why ODE-pair regression is an anchor rather than a blur source: the target y = Φ_teacher(z) is a deterministic function of the student's own input z. The L2/LPIPS optimum is therefore G*(z) = E[y | z] = Φ(z), with no conditional variance to average over. It is mode-covering on the teacher's support, because every z keeps its own target, so no mode can be abandoned. This explains why it counteracts reverse-KL mode dropping. It also explains why it caps quality at the teacher's ODE map (DMD2's objection).
- [DERIVED] The DMD1 regression and a "ground-truth-conditioned teacher" are opposites in this respect. The first regresses to a target that the student's input determines exactly. The second, derived in Q3, implicitly regresses to a target that the student's input does not determine (y given c). That gives E[y|c], which is averaged and blurry.

### Gaps
- Neither DMD paper reports a run with a regression anchor to real data paired by context, as opposed to teacher ODE pairs. I found no published ablation of "LPIPS-to-ground-truth + DMD".

---

## Q2. DMD2's two time-scale rule, and which DMD / VSD / SiD variants use real data or a real-data-conditioned real score

### Takeaway
DMD2 uses real data only through a GAN discriminator on the fake-score bottleneck. Its real score stays the frozen teacher, conditioned on the same c as the student.

Other uses of real data follow the same pattern:
- SiDA: adversarial loss on real images.
- Data-Forcing Distillation (2026): evaluates the teacher score on a noised real sample under the same c, instead of the student sample.
- EditStream (2026): gives the teacher and auxiliary model a ground-truth clean suffix that the student cannot see, as privileged context during a warm-up stage.

None of these gives a convergence analysis of a teacher conditioned on ground truth.

### Cited Findings
- [QUOTED] DMD2's GAN is "a classification branch on top of the bottleneck of the fake diffusion denoiser" (Sec. 4.3). It is trained "to distinguish between real images and images produced by our generator". The GAN weight is 3e-3 for ImageNet and 1e-3 for SD1.5 (App. F.2, F.3). DMD2 says the GAN potentially allows "our student generator to surpass it [the teacher] in sample quality" (Sec. 4.3). — [DMD2](https://arxiv.org/html/2405.14867)
- [QUOTED] DMD2's backward simulation replaces "the noisy real images during training, with noisy synthetic images" for multi-step students (Sec. 4.5). — [DMD2](https://arxiv.org/html/2405.14867)
- [QUOTED] SiDA (Zhou et al., ICLR 2025) uses the encoder of the generator's score network as a discriminator between real and SiD-generated images, with no extra parameters. Its motivation is that SiD assumes the teacher score approximates the data score, which is a bottleneck for a weak teacher. Reported one-step FIDs:
  - ImageNet-512 (EDM2-XXL size): 1.366, versus the teacher's 1.81 with CFG and 63 steps.
  - CIFAR-10: 1.499 unconditional, 1.396 conditional.
  - ImageNet-64: 1.110.

  — [SiDA arXiv 2410.14919](https://arxiv.org/abs/2410.14919v4); [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/28519)
- [QUOTED] Data-Forcing Distillation (Chen et al., arXiv 2606.18478, Jun 2026) keeps the fake score on G_θ(z,c) but evaluates the real score at a real sample x ~ p_real(·|c) (Sec. 4.3, Eq. 8).
  - The one-line change is `teacher_data = data.detach() if (torch.rand() < p) else gen_data.detach()`, mixing g = (1−w)g_DMD + w·g_DFD with w = 1/2.
  - The paper frames the problem as reverse-KL mode-seeking that causes diversity loss and over-saturation.
  - Wan2.1-1.3B T2V results:
    - Diversity (DINO): 0.190 → 0.205.
    - Camera trajectory distance: 4.284 → 19.256 (teacher 26.651).
    - VBench: 0.901 → 0.906.
  - It is a post-training stage on a DMD2 model and "fails to converge" without that pretraining (Sec. 5.2).

  — [DFD abs](https://arxiv.org/abs/2606.18478); [DFD html](https://arxiv.org/html/2606.18478)
- [QUOTED] EditStream (Zhou et al., Adobe, arXiv 2608.21424, Aug 2026), Stage-1 warm-up: "the clean suffix acts as privileged context for constructing the bidirectional VMM correction". The teacher and auxiliary "can attend to both the clean prefix and suffix", while the student attends "only to the clean prefix and the current active block". The suffix is ground truth: other blocks are "replaced by their ground truth clean latents" (Sec. 5.1–5.2.1). Reported effects:
  - Warm-up "empirically reduces block-boundary jitter".
  - Without warm-up, VBench is 82.74 versus 84.42 for the full recipe.
  - No ablation isolates the ground-truth suffix.
  - The paper notes warm-up "does not by itself eliminate the teacher-forcing exposure gap" and adds an unrolled Stage 2 where the student conditions on its own history.

  — [EditStream](https://arxiv.org/html/2608.21424)
- [QUOTED] CausVid uses a bidirectional teacher with a causal student, initialised on 1,000 teacher ODE pairs for 3k iterations. It uses DMD2-style training with TTUR ratio 5. The bidirectional teacher scores the student's own generated clip, not ground-truth futures. — [CausVid arXiv 2412.07772](https://arxiv.org/html/2412.07772v4)
- [UNVERIFIED] Several other variants are data-free in their base form, meaning the real score is a frozen teacher on generator samples, with no real data and no privileged conditioning:
  - Diff-Instruct (Luo et al., NeurIPS 2023; integral KL).
  - SiD (Zhou et al., ICML 2024; Fisher-divergence / score-identity).
  - TDM (Luo et al., 2025; trajectory distribution matching).

  Flash Diffusion (Chadebec et al.) is recalled as combining a teacher-regression distillation loss on noised real images with a DMD-style term and an adversarial term. Its details were not checked here.

### Inferences
- [DERIVED] The "real data with the real score" variants found here (DFD, DMD2/SiDA GAN) all keep the teacher's conditioning equal to the student's c. Only EditStream gives the teacher ground-truth future context that the student lacks, and it uses that only in a warm-up followed by self-conditioned unrolling. I found no paper that runs DMD to convergence with a ground-truth-conditioned real score and reports what the student converges to.
- [DERIVED] DFD is not the gradient of any KL. The real score evaluated at a real sample x_real and the fake score at a student sample are different points, so the update does not correspond to a divergence between q and p. Its benefit is empirical.

### Gaps
- No primary-source check was done this session for Diff-Instruct, SiD (base), TDM, or Flash Diffusion data usage.
- I found no "real-data DMD" paper under that name.

---

## Q3. What E_y KL(q(x|c) ‖ p(x|c,y)) reduces to (derivations), and papers that state it

### Takeaway
[DERIVED] The expected reverse KL to privileged conditionals is not the reverse KL to the marginal. It equals KL(q‖p(·|c)) plus a q-dependent penalty E_{x~q} KL(p(y|c) ‖ p(y|x,c)). That penalty is the lautum information at q = p, and it is nonzero whenever y is informative about x.

Its minimiser is the normalised geometric mean of the conditionals, exp E_y log p(x|c,y). The correct target, the marginal p(x|c), is their arithmetic mean.

When y is the clean target itself (an oracle teacher), the objective is exactly KL(q_t ‖ N(α_t E[y|c], σ_t² I)) + const at every noise level t. The student collapses to a point mass at the conditional mean E[y|c]: L2 regression to the mean, zero diversity, blur.

When y is informative future frames, the student keeps only the residual (within-future) variance and loses the between-future variance.

The forward KL / DSM direction does not have this bias, which is why diffusion training can use conditional targets but DMD cannot.

Published support:
- Causal Forcing proves the analogous conditional-expectation collapse for regression on ODE pairs that violate frame-level injectivity, and links it to blur.
- The privileged-imitation literature (A2D) reports the analogous suboptimality.
- The denoising-score identity (marginal score = posterior-weighted conditional score) shows exactly where the weighting goes wrong.

### Cited Findings
- [QUOTED] Denoising score matching: the marginal score is the posterior expectation of the conditional (kernel) score. Vincent (2011) matches the conditional kernel score instead of the marginal score, and both objectives share a minimiser. — summary of DSM literature in search results; primary: Vincent, "A Connection Between Score Matching and Denoising Autoencoders", Neural Computation 2011 [UNVERIFIED page numbers]. Supporting text: [Exact Denoising Posterior Score, arXiv 2506.13614](https://arxiv.org/html/2506.13614v1)
- [QUOTED] Stable Target Field (Xu, Tong, Jaakkola, ICLR 2023) builds a lower-variance target by weighting conditional scores over a reference batch of clean samples. The weights are self-normalised importance weights, and "the bias vanishes with increasing reference batch size". It is the explicit recipe for turning conditional scores into an estimate of the marginal score with posterior weights. — [STF arXiv 2302.00670](https://arxiv.org/abs/2302.00670v2); [code](https://github.com/Newbeeer/stf)
- [QUOTED] Causal Forcing (Zhu, Zhao, He, Su, Li, Zhu; arXiv 2602.02214, Feb 2026):
  - Def. 3.1 defines frame-level injectivity.
  - Prop. 3.3 states that when it is violated, the optimal regression solution is G* = E[x_0^i | x_t^i, x_t^{<i}, t]. "Then the optimal solution does not follow the data distribution."
  - Sec. 3.2: "learning a conditional mean averages over frames, which manifests as blurred visual results."
  - "a large architectural gap at initialization cannot be resolved by the subsequent DMD stage."
  - Table 2, chunk-wise, VBench total / Dynamic: bidirectional-teacher ODE + DMD 82.00 / 24, versus AR-teacher ODE + DMD 84.04 / 68.

  — [Causal Forcing html](https://arxiv.org/html/2602.02214); [abs](https://arxiv.org/abs/2602.02214)
- [QUOTED] ProlificDreamer (VSD): SDS "suffers from over-saturation, over-smoothing, and low-diversity problems". VSD models the 3D parameter "as a random variable instead of a constant as in SDS", and "SDS is a special case of VSD". So a point-mass student under a score-distillation objective gives the over-smoothing regime. — [Wang et al., NeurIPS 2023, arXiv 2305.16213](https://arxiv.org/abs/2305.16213)
- [QUOTED] SDS has been reinterpreted as a high-variance version of DDIM, and that variance is blamed for over-smoothing. — [Lukoianov et al., Score Distillation via Reparametrized DDIM, arXiv 2405.15891](https://arxiv.org/html/2405.15891)
- [QUOTED] Terminology warning: sources conflict on "mean-seeking". Most call forward KL mode-covering and reverse KL mode-seeking. Some call forward KL "mean-seeking" when the student family is too weak. — search-result summaries incl. [JSD score distillation arXiv 2503.10660](https://arxiv.org/abs/2503.10660)

### Inferences (derivations; all [DERIVED])

**D1. Exact decomposition for general privileged y.** Assume the student does not see y, so x ⟂ y | c under q. Then:

E_{y~p(y|c)} KL(q(x|c) ‖ p(x|c,y)) = −H(q) − E_q E_y log p(x|c,y).

Bayes gives log p(x|c,y) = log p(x|c) + log p(y|x,c) − log p(y|c). Substituting:

E_y KL(q‖p(·|c,y)) = KL(q(x|c) ‖ p(x|c)) + E_{x~q} KL(p(y|c) ‖ p(y|x,c)).

The entropy constants cancel exactly. This holds identically at every diffusion level, replacing x with x_t, q with q_t, and p(y|x,c) with p_t(y|x_t,c).

Consequences:
- The second term is ≥ 0. It vanishes for all x only if y ⟂ x under p.
- At q = p it equals the lautum information L(X;Y|c) = KL(p(x|c)p(y|c) ‖ p(x,y|c)).
- Its gradient pushes q toward x whose implied posterior over the future, p(y|x,c), covers the prior p(y|c). These are "hedged" x that are compatible with every future, which is the averaging bias.
- The term is mass-covering in y (forward KL in y) and is applied inside a reverse KL in x.

Reference for lautum information: Palomar & Verdú, IEEE Trans. IT 2008 [UNVERIFIED].

**D2. Forward-KL contrast: why DSM tolerates privileged targets and DMD does not.**

E_y KL(p(x|c,y) ‖ q) = KL(p(x|c) ‖ q) + I(X;Y|c).

The excess is constant in q, so the minimiser is the marginal. Forward-KL / maximum-likelihood objectives, such as diffusion training with conditional targets, are unbiased under privileged conditioning. Reverse-KL objectives (DMD, VSD, SDS) are not.

At the score level, the identity is ∇ log p_t(x_t|c) = E_{y ~ p(y | x_t, c)} ∇ log p_t(x_t|c,y). The weights must be the posterior given x_t. A DMD batch draws y from the data, independent of the student's x_t, which is prior weighting. Prior-weighted averaging of conditional scores is not the marginal score.

Remedies:
- Self-normalised posterior weights over a reference batch of y's (as in STF) would remove the bias asymptotically. This needs p_t(x_t|c,y), which is tractable for an oracle Gaussian kernel and not for a learned future-conditioned teacher.
- [DERIVED, caveat] Alternatively, draw y from the model's own forward predictive given the student's sample. Since E_{y~p(y|x,c)} ∇_x log p(y|x,c) = 0, conditional scores averaged over y ~ p(y|x,c) equal ∇ log p(x|c). At noise level t, the exact requirement is y ~ p(y|x_t,c). A futures generator that conditions on the student's sample is unbiased only approximately, to the extent q ≈ p.
- This is the structure of CausVid-style joint-clip scoring, where the "future" is the student's own generated continuation. Ground-truth futures are not.

**D3. Minimiser = geometric pool.** For any q:

E_y KL(q ‖ p_y) = KL(q ‖ q*) − log Z, where q*(x) = exp(E_y log p(x|c,y)) / Z.

So the optimum is the log-linear (geometric) pool of the privileged conditionals, which is a product-of-experts consensus. The true target p(x|c) = E_y p(x|c,y) is the linear (arithmetic) pool, a mixture.

If the conditionals for different futures put mass in different places (multimodal futures), the geometric pool is concentrated where they overlap or interpolate. That is the "average" location: low diversity and in-between content. References for log-linear pooling: Genest & Zidek 1986; Hinton 2002 (PoE) [UNVERIFIED].

DMD averages this over t with one q. The optimum is the q whose noised versions best match the per-t geometric pools of the noised conditionals.

**D4. Oracle teacher (y = the clean target; the teacher's denoiser outputs y).** Then p_t(x_t|c,y) = N(α_t y, σ_t² I) and s_real = −(x_t − α_t y)/σ_t². With ȳ = E[y|c]:

E_y KL(q_t ‖ p_t(·|c,y)) = KL(q_t ‖ N(α_t ȳ, σ_t² I)) + (α_t² / 2σ_t²) tr Cov[y|c].

This uses E_y ‖x_t − α_t y‖² = ‖x_t − α_t ȳ‖² + α_t² tr Cov[y|c], with x ⟂ y.

Zero KL needs q_t = N(α_t ȳ, σ_t² I), and since q_t = (scaled q) * N(0, σ_t²), that means q = δ_ȳ. This holds simultaneously for every t, so for any time weighting the global optimum is the deterministic conditional-mean predictor G(z,c) ≡ E[y|c]. That is exactly the L2-regression solution: mean-seeking, blurred, with z ignored, which is a full mode collapse.

Gradient form: with s_fake = −(x_t − α_t μ_fake(x_t))/σ_t², the per-sample DMD direction is

s_fake − s_real = (α_t/σ_t²)(μ_fake(x_t) − y) = (α_t/σ_t²)(x − y) + (α_t/σ_t²)(μ_fake(x_t) − x).

The first term is literally the L2 regression gradient toward the ground truth. The second term, in expectation, is the gradient of −H(q_t) (an entropy/spread term). It fades as q concentrates, because μ_fake(x_t) → x.

With DMD1's normaliser w_t ∝ σ_t²/α_t · 1/‖μ_real − x‖₁ = 1/‖y − x‖₁ for an oracle, the update becomes a magnitude-normalised regression, (x − y)/‖x − y‖₁, and does not vanish near the target. It keeps "pulling" with constant step size, which may add jitter around E[y|c].

**D5. Informative but not complete y (future frames y, current frame x, past c).** Assume the privileged conditionals are p(x|c,y) ≈ N(m(y), Σ) with a shared residual covariance Σ (the interpolation uncertainty given past and future). The geometric pool (D3) is N(E_y m(y), Σ) = N(E[x|c], Σ). The student therefore:

1. Centres on the conditional mean across futures, which is blur and averaged motion.
2. Keeps only Σ, the within-future variance.
3. Loses Cov_y[m(y)], the between-future variance, which is precisely the variability the future explains (where the scene goes next, which action is taken).

The true conditional has covariance Σ + Cov_y[m(y)].

The more informative the teacher's privileged future (the smaller Σ), the closer this is to D4: a regression to E[x|c] with a narrow, wrongly placed spread. "Leakage makes DMD into regression" is thus a quantitative statement. The fraction of conditional variance that the future explains, Cov_y[m(y)] / (Σ + Cov_y[m(y)]), is the fraction of the student's diversity destroyed. The mean is also displaced to the cross-future average.

**D6. Mode-seeking vs mean-seeking reconciled.** Reverse KL is mode-seeking with respect to its target. When the target is the geometric pool of sharp conditionals, the pool's single mode sits at the cross-y average, so mode-seeking that pool looks like mean-seeking with respect to the data. Moving E_y outside the reverse KL converts DMD's usual failure (dropping modes of the marginal) into conditional-mean regression.

**D7. Fake score conditioned on y does not help.** If the fake network is also given y, the student's noised distribution satisfies q_t(x_t|c,y) = q_t(x_t|c), because the student does not see y. A well-trained fake score will learn to ignore y, so the bias in D1 remains.

### Gaps
- I found no paper that writes down D1/D3/D4 for score distillation explicitly, i.e. the expected-KL decomposition or geometric-pool optimum for DMD with a ground-truth-conditioned teacher. Causal Forcing's Prop. 3.3 is the closest published statement, but it covers the ODE-regression stage, not the DMD KL.
- The lautum and log-linear pooling references were not re-read in this session.

---

## Q4. Papers that warn a target-leaking teacher degrades distillation, or report that leakage helped stability or structure

### Takeaway
In causal-video DMD, 2026 work consistently reports that teachers whose scores depend on information outside the student's information set (bidirectional or future-seeing) produce worse, blurrier or less dynamic students than causal teachers with matched context:
- Causal Forcing (Prop. 3.3, conditional expectation, blur).
- Context-Matched Distillation (information-set mismatch; VBench-I2V 82.65 → 88.33 with a causal teacher).
- Causal Self Forcing (causal teachers beat bidirectional).

The analogous result in imitation learning with privileged experts is Warrington et al. (ICML 2021). The one positive report of privileged ground-truth context is EditStream's warm-up, which reduces block-boundary jitter. That fits the D4/D5 prediction that leakage gives regression-like stability and structure, paid for in diversity and dynamics. EditStream follows the warm-up with self-conditioned training and does not isolate the effect.

### Cited Findings
- [QUOTED] Context-Matched Distillation (Bandyopadhyay et al., NVIDIA/Surrey, arXiv 2608.13391, Aug 2026, Sec. 4.1): with a bidirectional teacher, "the teacher score is computed under a different information set from the one used by the student at inference time". CMD replaces s_real with a per-frame causal score s_real,t(x_t, h_t), with h_t = (x_<t, c_≤t). Results:

  | Benchmark | Bidirectional teacher | Causal teacher (Base CMD) | Full CMD |
  |---|---|---|---|
  | VBench-I2V Total | 82.65 | 88.33 | 88.46 |
  | Long video (SANA-WM) | 65.98 | 69.37 | 70.02 |
  | Camera rotation error, simple split | 5.73 | 1.73 | 1.37 |

  CMD gives no theorem on what the student converges to. — [CMD html](https://arxiv.org/html/2608.13391); [project](https://hmrishavbandy.github.io/cmd-site/)
- [QUOTED] Causal Forcing: the violation of frame-level injectivity "results in blurred and inconsistent video generation". Its student is a "conditional-expectation solution, which degrades performance". On Dynamic Degree, it reports chunk-wise gains of 183% over Self Forcing's bidirectional ODE init. — [Causal Forcing](https://arxiv.org/html/2602.02214)
- [QUOTED] Causal Self Forcing (Ou et al., arXiv 2611.38678, Nov 2026): bidirectional teachers are "architecturally mismatched with their causal students". In DMD the teacher "only scores student rollouts". A Diffusion-Forcing teacher that scores on-policy rollouts under heavily noised history beats both bidirectional and causal baselines and its own multi-step teacher. The numbers were not read; only the abstract was fetched. — [CSF abs](https://arxiv.org/abs/2611.38678)
- [QUOTED] CausVid (an earlier counterpoint): a bidirectional teacher (scoring the student's own clip) beat a causal teacher (VBench temporal/frame/text: 94.7/64.4/30.1 versus 91.9/61.7/28.2), which CausVid attributes to the causal teacher's error accumulation. — [CausVid](https://arxiv.org/html/2412.07772v4)
- [QUOTED] EditStream warm-up with a ground-truth clean suffix as privileged teacher context "empirically reduces block-boundary jitter". Without warm-up VBench is 82.74 versus 84.42. The authors still need an unrolled stage to close the exposure gap. — [EditStream](https://arxiv.org/html/2608.21424)
- [QUOTED] Privileged-expert imitation (Warrington, Lavington, Ścibior, Schmidt, Wood, ICML 2021): imitating an expert that uses information the trainee cannot observe can give suboptimal or unsafe trainee actions. A2D adapts the expert to the trainee's information set and beats imitating a fixed expert. — [PMLR](https://proceedings.mlr.press/v139/warrington21a.html); [arXiv 2012.15566](https://arxiv.org/abs/2012.15566v3)
- [QUOTED] LLM on-policy self-distillation (AMR-SD, arXiv 2605.18529): exposing the teacher to raw ground-truth answers makes it "over-condition", narrowing its distribution onto oracle tokens. This is the discrete analogue of D4. — [AMR-SD](https://arxiv.org/html/2605.18529v1)

### Inferences
- [DERIVED] The empirical pattern matches D1–D5:
  - A teacher conditioned on information the student lacks gives regression-like targets. These are stable, structured and low-jitter, which is EditStream's observation.
  - The same targets average over the future, which shows up as blur and low Dynamic Degree (Causal Forcing) and as worse controllability (CMD's camera errors).
- [DERIVED] Distinguish two cases:
  1. **Teacher sees the student's own generated future** (CausVid joint-clip scoring). This is a reverse KL on the joint q(x_{1:T}) versus p(x_{1:T}). It is a proper divergence with the correct optimum if the causal student can represent the joint. Its problems are optimisation and factorisation, not leakage.
  2. **Teacher sees ground-truth future** that is independent of the student's sample. This is the biased E_y KL of D1, whose optimum is the geometric pool and, in the limit, E[y|c].

  For a "future-aware teacher" design, case 1 (or y sampled from the teacher's predictive given the student's sample, D2) is unbiased in principle. Case 2 is not.
- [DERIVED] A ground-truth-conditioned teacher could be used deliberately as a regression-style anchor (stability, structure) with small weight, like DMD1's λ_reg = 0.25. Unlike DMD1's ODE pairs, its fixed point is E[y|c], not a teacher sample, so it would trade diversity and dynamics for stability. Any such use needs a separate unbiased distribution-matching term to dominate.

### Gaps
- I found no published ablation that isolates "ground-truth future in the teacher's DMD real score versus no ground-truth future", holding everything else fixed.
- Causal Self Forcing numbers were not read.
- The full text of the theory section of Context-Matched Distillation (beyond Sec. 4.1) was not read in full.

---

## Q5. ODE-pair initialisation and its relation to the above

### Takeaway
ODE-pair initialisation is a regression with a deterministic target. It is benign when the student's input determines the target (DMD1 pairs, CausVid init from a causal teacher), and it collapses to a conditional expectation when it does not (a bidirectional teacher's pairs for a causal student; Causal Forcing Prop. 3.3).

In both regression and DMD, the deciding question is whether the target is a function of what the student sees. If it is, regression to it preserves modes. If it is not, the student learns E[target | student inputs].

### Cited Findings
- [QUOTED] CausVid init: 1,000 ODE pairs, regression loss (Eq. 6), 3k iterations at lr 5e-6. It is needed because "Directly training the causal student model using the DMD loss can be unstable due to architectural differences" (Sec. 4.3). Ablation (temporal/frame/text): no ODE init 93.4/60.6/29.4 versus with ODE init 94.7/64.4/30.1. — [CausVid](https://arxiv.org/html/2412.07772v4)
- [QUOTED] Causal Forcing: frame-level injectivity is required for ODE distillation of an AR student. A bidirectional teacher violates it, "preventing recovery of the teacher's flow map and instead inducing a conditional-expectation solution". — [Causal Forcing abs](https://arxiv.org/abs/2602.02214)
- [QUOTED] DMD1's regression pairs are deterministic ODE outputs per noise. — [DMD](https://arxiv.org/html/2311.18828)

### Inferences
- [DERIVED] Unified statement: for any squared-error or LPIPS-style regression, the optimum is E[target | student input], where LPIPS approximately has the L2 behaviour. For any reverse-KL score distillation whose real score conditions on extra y, the optimum is the geometric pool over y ~ p(y|c) (D3), which reduces to E[y|c] for an oracle teacher (D4).
- [DERIVED] Both failures share one root: the teacher's information set strictly contains the student's.
- [DERIVED] DMD1's anchor works because its information sets coincide (target = Φ(z)).

### Gaps
- No primary source found that quantifies how much ODE-init blur from a mismatched information set survives a subsequent DMD stage. Causal Forcing claims it "cannot be resolved" but gives only end-to-end numbers.
