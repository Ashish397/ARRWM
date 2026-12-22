# Few-step image diffusion distillation: where the losses are applied, and quality vs number of student steps

Method of verification. Every line tagged **VERIFIED** was read in this session from the primary source: the arXiv HTML full text (downloaded and searched locally; `arxiv.org/html/<id>` serves the latest version, so numbers are the latest version's) or the official repo cloned at the stated commit. Lines tagged **UNVERIFIED** are my reading/interpretation or something the source does not state outright. "Not stated" means I searched the primary source and did not find it. Table numbers are as rendered in the arXiv HTML.

Shorthand used only in the tables: "x0" = the student's clean-sample prediction at a step; "noised real" = student input is real (or teacher-synthetic) data pushed through the forward process; "backward sim" = student input is produced by running the student's own earlier steps.

---

## Q1. DMD (Yin et al. 2023): what the regression loss is, where it is applied, its weight, and the ablation

### Takeaway
DMD is a one-step generator; its regression loss is LPIPS between the generator's (only) output and a pre-computed teacher ODE sample from the same noise, weight 0.25. Removing it roughly doubles FID (2.66 → 5.58 CIFAR-10, 2.62 → 5.61 ImageNet-64) and causes mode collapse; there is no intermediate step in DMD, so it says nothing directly about intermediate-step regression.

### Cited Findings
- **VERIFIED** Definition (Sec. 3.3, Eq. 9): paired dataset D = {z, y} of noise z and teacher outputs y "obtained by sampling the pretrained diffusion model using a deterministic ODE solver"; `L_reg = E_(z,y)~D ℓ(G_θ(z), y)`; "We use Learned Perceptual Image Patch Similarity (LPIPS) as the distance function ℓ". Solvers: Heun 18 steps (CIFAR-10), 256 steps (ImageNet), PNDM 50 steps (LAION). — [DMD, arXiv 2311.18828](https://arxiv.org/html/2311.18828)
- **VERIFIED** Applied to which output: the one-step generator output G_θ(z) on the paired stream only. "We apply the two losses to distinct data streams: unpaired fake samples for the distribution matching gradient and paired examples ... for the regression loss." (Sec. 3.3). — [DMD](https://arxiv.org/html/2311.18828)
- **VERIFIED** Weight: "the final objective is D_KL + λ_reg L_reg, using λ_reg = 0.25 unless otherwise specified"; App. B: "weighted at 0.25 for class-conditional training and at 0.5 for unconditional training". — [DMD](https://arxiv.org/html/2311.18828)
- **VERIFIED** Why it exists (Sec. 3.3): the distribution-matching objective "is susceptible to mode collapse/dropping ... To avoid this, we use an additional regression loss to ensure all modes are preserved". — [DMD](https://arxiv.org/html/2311.18828)
- **VERIFIED** Ablation (Table 2 left, FID): w/o Dist. Matching 3.82 (CIFAR) / 9.21 (ImageNet); w/o Regress. Loss 5.58 / 5.61; DMD 2.66 / 2.62. Text (Sec. 4.2): "omitting the regression loss leads to training instability and a propensity for mode collapse, resulting in a reduced diversity". — [DMD](https://arxiv.org/html/2311.18828)
- **VERIFIED** LPIPS vs L2 (App. I): "The model trained using L2 loss achieves an FID score of 2.78, compared to 2.66 with LPIPS". — [DMD](https://arxiv.org/html/2311.18828)

### Inferences
- The DMD regression target is paired with the generator input (same z), so it is a deterministic target, not a regression toward an unpaired real sample.

### Gaps
- DMD has one step, so no evidence on intermediate vs final placement.

---

## Q2. DMD2 (Yin et al. 2024): multi-step generator, backward simulation, where DMD and GAN losses land, gradient flow, why regression was removed, schedule, 1-step vs 4-step numbers

### Takeaway
In DMD2's official code one step index is drawn at random per iteration, the earlier steps are run under `no_grad`, and BOTH the DMD loss and the GAN loss are applied to that one step's x0 output (any of the 4 steps, intermediate or last); there is no regression term in the 4-step model. On SDXL, going from 1 to 4 steps does not improve FID (19.01 → 19.32) but improves patch FID (26.98 → 20.86), and the 4-step model already matches the teacher on those metrics.

### Cited Findings
- **VERIFIED** Schedule (Sec. 4.4): "We fix a predetermined schedule with N timestep {t1,...,tN}, identical during training and inference ... Our 4-step model uses the following schedule: 999, 749, 499, 249, for a teacher model trained with 1000 steps." Inference alternates denoise `x̂ = G(x_ti, ti)` and re-noise `x_t(i+1) = α x̂ + σ ε`. Code agrees: `denoising_step_list = range(denoising_timestep-1, 0, -(denoising_timestep//num_denoising_step))` → [999, 749, 499, 249]. — [DMD2, arXiv 2405.14867](https://arxiv.org/html/2405.14867); [main/sd_unified_model.py `__init__`, commit 8d8fa55](https://github.com/tianweiy/DMD2/blob/8d8fa55633d47cfb81bbc7a892e7248f9518763f/main/sd_unified_model.py)
- **VERIFIED** Backward simulation (Sec. 4.5): "replacing the noisy real images during training, with noisy synthetic images x_ti produced by the current student generator running several steps ... Our generator then denoises these simulated images and the outputs are supervised with the proposed loss functions."  — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED (code)** Which step gets the loss: `sample_backward` (decorated `@torch.no_grad()`) draws `selected_step = torch.randint(low=0, high=self.num_denoising_step, ...)` with the comment "we choose a random step and share it across all gpu", loops `for constant in self.denoising_step_list[:selected_step]` to produce the previous step's x0, and returns the timestep of the selected step. `prepare_denoising_data` (also `@torch.no_grad()`) re-noises that x0 to the selected timestep ("we also use uncorrelated noise"; pure noise if the timestep is 999). `forward` then runs ONE generator call with gradient at the selected step and converts to x0 (`get_x0_from_noise`). — [main/sd_unified_model.py `sample_backward`, `prepare_denoising_data`, `forward`](https://github.com/tianweiy/DMD2/blob/8d8fa55633d47cfb81bbc7a892e7248f9518763f/main/sd_unified_model.py)
- **VERIFIED (code)** Both losses on the same x0: `generator_forward(image, ...)` calls `compute_distribution_matching_loss(image, ...)` and, if `cls_on_clean_image`, `compute_generator_clean_cls_loss(image, ...)` (`gen_cls_loss = softplus(-logits)`); `train_sd.py` sums `loss_dm * dm_loss_weight + gen_cls_loss * gen_cls_loss_weight`. The SDXL 4-step script sets `--denoising --num_denoising_step 4 --denoising_timestep 1000 --backward_simulation --cls_on_clean_image --gen_cls_loss_weight 5e-3 --diffusion_gan --diffusion_gan_max_timestep 1000 --dfake_gen_update_ratio 5 --real_guidance_scale 8`. — [main/sd_guidance.py `generator_forward`](https://github.com/tianweiy/DMD2/blob/8d8fa55633d47cfb81bbc7a892e7248f9518763f/main/sd_guidance.py); [experiments/sdxl/sdxl_cond999_8node_lr5e-7_denoising4step_diffusion1000_gan5e-3_guidance8_noinit_noode_backsim_scratch.sh](https://github.com/tianweiy/DMD2/blob/8d8fa55633d47cfb81bbc7a892e7248f9518763f/experiments/sdxl/sdxl_cond999_8node_lr5e-7_denoising4step_diffusion1000_gan5e-3_guidance8_noinit_noode_backsim_scratch.sh)
- **VERIFIED (code)** Gradient through earlier steps: none; the earlier steps run inside `@torch.no_grad()` functions, so the selected step's input is detached. The paper text does not state this explicitly (**not stated** in the paper; a later paper describes it, see Phased DMD in Q6).
- **VERIFIED** Why regression was removed (Sec. 1, 4.1): "The regression loss also negates the key benefit of DMD's unpaired distribution matching objective, because it causes the student's quality to be upper-bounded by the teacher's"; it "makes large-scale distillation cumbersome, and is at odds with the distribution matching idea". Replacement: two time-scale update rule ("5 fake score updates per generator update") plus GAN. — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** ImageNet-64 ablation (ablation table, FID): DMD 2.62; no regression 3.48; no regression + TTUR 2.61; + GAN 1.51; GAN only 2.56; GAN + TTUR 2.52. "Simply removing the ODE regression loss from the original DMD results in a degraded FID of 3.48 due to training instability". — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** Regression still used once: for the ONE-step SDXL model only, "we initialized the one-step generator by pretraining it with a regression loss using a small set of 10K pairs for a short period. These adjustments are not necessary for the multi-step model or other backbones" (App., SDXL details). — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** 1-step vs 4-step, SDXL, 10K COCO-2014 prompts (Table 2; columns FID / Patch FID / CLIP): DMD2 1 step 19.01 / 26.98 / 0.336; DMD2 4 steps 19.32 / 20.86 / 0.332; SDXL teacher 100 passes cfg 6: 19.36 / 21.38 / 0.332; SDXL-Turbo 1 step 24.57 / 23.94 / 0.337, 4 steps 23.19 / 23.27 / 0.334; LCM-SDXL 1 step 81.62 / 154.40 / 0.275, 4 steps 22.16 / 33.92 / 0.317; Lightning 4 steps 24.46 / 24.56 / 0.323. — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** SDXL 4-step ablation (FID / Patch FID / CLIP): w/o GAN 26.90 / 27.66 / 0.328; w/o Distribution Matching 13.77 / 27.96 / 0.307; w/o Backward Simulation 20.66 / 24.21 / 0.332; full 19.32 / 20.86 / 0.332. "In the absence of the GAN loss, our baseline model produces oversaturated and oversmoothed images". — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** DMD2's criticism of regression at intermediate steps (Sec. 4.5, about Imagine Flash): "they do not entirely resolve the mismatch issue, because the teacher model of the regression loss now suffers from the training–test gap: it is never trained with synthetic images. This error is accumulated along the sampling path. In contrast, our distribution matching loss is not dependent on the input to the student model". — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** Limitation statement (Sec. 6): "our generator still requires four steps to match the quality of the largest SDXL model". — [DMD2](https://arxiv.org/html/2405.14867)

### Inferences
- DMD2 treats all N steps symmetrically: every step's x0 (including the 999 → x0 one-step output) is pushed toward the data distribution by DMD + GAN. It has no step that receives only a GAN, and no step that receives a regression term.
- Since the 4-step DMD2 model already equals the teacher on FID / Patch FID / CLIP in Table 2, these metrics leave little measurable headroom for a 5th step.

### Gaps
- DMD2 reports only 1 and 4 steps; no 2, 5, 6 or 8-step numbers, and no ablation of "loss on a random step" vs "loss on the last step only".

---

## Q3. ADD / SDXL-Turbo (Sauer et al. 2023) and LADD / SD3-Turbo (Sauer et al. 2024)

### Takeaway
Both train on 4 student timesteps, sample ONE of them per example, and apply the adversarial loss (and, in ADD, the teacher-distillation loss) to that timestep's x0 prediction; inputs are forward-noised data, not student rollouts. Neither paper compares "all timesteps" against "last only". LADD drops the distillation (MSE-to-teacher) loss once training data is teacher-synthetic.

### Cited Findings
**ADD (arXiv 2311.17042)**
- **VERIFIED** Student timesteps (Sec. 3.1): "sample s uniformly from a set T_student = {τ1,...,τn} of N chosen student timesteps. In practice, we choose N = 4. Importantly, we set τn = 1000 and enforce zero-terminal SNR". The other three values are **not stated**. — [ADD](https://arxiv.org/html/2311.17042)
- **VERIFIED** Inputs are noised real images: "The noised data points are produced from a dataset of real images x0 via a forward diffusion process x_s = α_s x0 + σ_s ε." — [ADD](https://arxiv.org/html/2311.17042)
- **VERIFIED** Loss placement (Eq. 1): `L = L_adv^G(x̂_θ(x_s, s), φ) + λ L_distill(x̂_θ(x_s, s), ψ)`, i.e. both terms on the x0 prediction at the sampled student timestep s. Distillation target: "we diffuse student samples x̂_θ with the teacher's forward process to x̂_θ,t, and use the teacher's denoising prediction x̂_ψ(x̂_θ,t, t) as a reconstruction target". "We compute the distillation loss in pixel space". λ = 2.5 (Sec. 4). — [ADD](https://arxiv.org/html/2311.17042)
- **VERIFIED** Ablation (Table 1 text): "The distillation loss on its own is not effective, but when combined with the adversarial loss, there is a noticeable improvement in results." — [ADD](https://arxiv.org/html/2311.17042)
- **VERIFIED** Steps vs quality: no FID-by-student-steps table. Claims are from user studies: "ADD-XL outperforms LCM-XL (4 steps) with a single step ... ADD-XL can beat SDXL (50 steps) with four steps in the majority of comparisons" (Sec. 4.2, Figs. 5–6); "more steps can give higher diversity and better spelling capabilities" (supplement, Fig. 14). — [ADD](https://arxiv.org/html/2311.17042)
- **UNVERIFIED (my reading of sub-table order)** Table 1(f) "Steps: 1 → FID 20.6 / CS 0.319; 2 → 20.8 / 0.321; 4 → 20.3 / 0.317" is the TEACHER-steps ablation ("several steps do not conclusively result in better performance"), not student sampling steps. — [ADD](https://arxiv.org/html/2311.17042)
- **VERIFIED (third-party measurement of the released model)** Sampling SDXL-Turbo / SD-Turbo beyond the trained step count gets worse. PCM Table 3 (FID-SD, CC12M-30K, SDXL-Turbo 512px, 1/2/4/8/16 steps): 6.64 / 6.53 / 7.39 / 13.88 / 26.55. PCM Table 1 (FID-SD, COCO-30K, SD-Turbo): 10.62 / 12.22 / 16.66 / 24.30 / 30.32. — [PCM, arXiv 2405.18407](https://arxiv.org/html/2405.18407)

**LADD (arXiv 2403.12015)**
- **VERIFIED** Timesteps and sampling (Sec. 5 setup): "We train across four discrete timesteps t ∈ [1, 0.75, 0.5, 0.25]. For two- and four-step inference, we found the consistency sampler ... to work well. For two step inference, we evaluate the model at t ∈ [1, 0.5]." Warm-up "initial probability distribution p = [0, 0, 0.5, 0.5]. After 500 iterations, the focus shifts towards full noise (p = [0.7, 0.1, 0.1, 0.1]) to refine single-shot performance." — [LADD](https://arxiv.org/html/2403.12015)
- **VERIFIED** Loss: adversarial only, on teacher features of the re-noised student output: "we renoise the generated latents at timestep t̂ drawn from a logit-normal distribution ... apply the teacher model to the noised latents, extracting the full token sequence after each attention block. On each token sequence, we apply independent discriminator heads." — [LADD](https://arxiv.org/html/2403.12015)
- **VERIFIED** Distillation loss dropped (Sec. 4.2, Fig. 5): "While a distillation loss benefits training with real data, it offers no advantage for synthetic data. Thus, training on synthetic data can be effectively conducted using only an adversarial loss." Exception (inpainting): "Since we do not employ synthetic data for this task, we use an additional distillation loss to improve text-alignment." — [LADD](https://arxiv.org/html/2403.12015)
- **VERIFIED** Steps vs quality (Sec. 5.1; human preference figures only, no numeric table): "Taking four steps instead of one significantly improves results further"; "SD3-Turbo reaches the same image quality as its teacher model SD3, but in four instead of 50 steps"; Sec. 6: this is "at the expense of prompt alignment". — [LADD](https://arxiv.org/html/2403.12015)

### Inferences
- ADD/LADD supervise the x0 prediction at every trained timestep (one sampled per example), with 70% of LADD's samples at the pure-noise step. They are "loss at every step", not "loss at the last step only".
- ADD's "regression" is toward a teacher denoising of the student's own (re-noised) output, i.e. a target that moves with the student; it is not a regression toward a real image.

### Gaps
- Neither paper states or tests applying losses only at the last timestep. Neither gives an FID table by student step count.

---

## Q4. Consistency family and related: LCM, CTM, PCM, TCD, Hyper-SD, SDXL-Lightning, Imagine Flash, SiD / SiDA / few-step SiD, Multistep CM, Moment Matching, TDM, SANA-Sprint

### Takeaway
Every method here applies its loss at a randomly sampled timestep/segment each iteration (so, over training, at every student step), never at the final sample only. Step-count tables show large gains from 1 → 2 → 4 steps and small, flat, or negative changes from 4 → 8.

### Cited Findings
**LCM (arXiv 2310.04378)**
- **VERIFIED** Loss (Eq. after "Skipping-Step"): `L_CD = E_{z,c,ω,n}[ d( f_θ(z_{t_{n+k}}, ω, c, t_{n+k}), f_θ⁻(ẑ^{Ψ,ω}_{t_n}, ω, c, t_n) ) ]`, random n, noised real latents, EMA-model target at the adjacent ODE point; x0-space consistency at every timestep. — [LCM](https://arxiv.org/html/2310.04378)
- **VERIFIED** Steps vs quality (Table 1, 512px, ω=8, LAION-Aesthetic-6+; 1 / 2 / 4 / 8 steps): FID 35.36 / 13.31 / 11.10 / 11.84; CLIP Score 24.14 / 27.83 / 28.69 / 28.84. Text: "The performance gaps across 2, 4, and 8 inference steps are negligible ... However, a noticeable gap exists in one-step inference". — [LCM](https://arxiv.org/html/2310.04378)

**CTM (arXiv 2310.02279)**
- **VERIFIED** Distillation loss in clean-data space at random (t, s, u): `x_est(x_t,t,s) := G_sg(θ)(G_θ(x_t,t,s), s, 0)`; `L_CTM = E_t E_s E_u E_x0 E_xt|x0 [ d(x_target, x_est) ]` (Sec. 3.2). — [CTM](https://arxiv.org/html/2310.02279)
- **VERIFIED** Auxiliary DSM (regression to REAL data) at all t, but only on the zero-length-jump output: `L_DSM = E_{t,x0} E_{xt|x0} [ ‖x0 − g_θ(x_t, t, t)‖² ]`; "the DSM loss improves jump precision when s ≈ t by acting as a regularizer". Code: `get_DSM_loss` draws sigmas from the diffusion schedule sampler, `x_t = x_start + noise * sigma`, calls the model with `s=sigmas`, `denoising_loss = mean_flat(denoising_weights * (denoised - x_start) ** 2)`. — [CTM](https://arxiv.org/html/2310.02279); [code/cm/karras_diffusion.py `get_DSM_loss`, commit f034847](https://github.com/sony/ctm/blob/f034847c62532d79939adbe76af9ff33b9d6783d/code/cm/karras_diffusion.py)
- **VERIFIED** GAN on x_est at random (t, s): `L_GAN = E_x0[log d(x0)] + E_t E_s E_x0 E_xt|x0 [ log(1 − d(x_est(x_t,t,s))) ]`. Code: `ctm_losses` samples t and s, `x_t = x_start + noise * t`, `get_gan_fake` returns `fake = estimate` (the CTM estimate). Weights are adaptive (VQGAN-style), GAN enabled after warm-up. — [CTM](https://arxiv.org/html/2310.02279); [karras_diffusion.py `ctm_losses`, `get_gan_fake`](https://github.com/sony/ctm/blob/f034847c62532d79939adbe76af9ff33b9d6783d/code/cm/karras_diffusion.py)
- **VERIFIED** Effect of DSM weight (Fig. 11 text): "It preserves sample quality for small NFE unless DSM scale outweighs CTM. For large NFE sampling, it significantly improves sample quality due to accurate score estimation." — [CTM](https://arxiv.org/html/2310.02279)
- **VERIFIED** Steps vs quality: ImageNet-64 FID, CTM NFE 1 = 1.92, NFE 2 = 1.73 (results table); CIFAR-10 NFE 1 = 1.98 (uncond.), 1.73 (cond.), NFE 2 = 1.63. On CM-style stochastic multistep: "their generation quality does not improve as NFE increases"; "CM's multistep sampler (γ=1) significantly degrades sample quality as NFE increases" (Fig. 7). — [CTM](https://arxiv.org/html/2310.02279)

**PCM (arXiv 2405.18407)**
- **VERIFIED** Loss in every phase (Eq. 5): `L_PCM = E_{P(m),P(n|m),...}[ λ(t_n) d( f^m_θ(x_{t_{n+1}}, t_{n+1}), f^m_θ⁻(x̂^φ_{t_n}, t_n) ) ]` with `P(m) := uniform({0,...,M−1})`; target is the EMA model's prediction of the sub-trajectory end point x_{s_m} (a noisy edge point, not x0, except in the last phase). Adversarial loss on the re-noised phase end-point predictions, total `L_PCM + λ L_PCM^adv`, "λ = 0.1 for all training settings" (Sec. 3.3). Code default `--multiphase 4`, `--adv_weight 0.1`, `--loss_type {l2, huber}`. — [PCM](https://arxiv.org/html/2405.18407); [train_pcm_lora_sdxl_adv.py, commit b127277](https://github.com/G-U-N/Phased-Consistency-Model/blob/b127277f641f28ad2459647a05f78133e5b3fd34/code/text_to_image_sdxl/train_pcm_lora_sdxl_adv.py)
- **VERIFIED** Steps vs quality, SD1.5 (Table 1, FID-SD on COCO-30K, 1 / 2 / 4 / 8 / 16 steps): PCM 8.27 / 9.79 / 5.81 / 5.00 / 4.70; LCM 53.43 / 11.03 / 6.66 / 6.62 / 7.56; CTM 63.55 / 9.93 / 9.30 / 15.62 / 21.75. Same table, FID-CLIP on COCO-30K: PCM 11.66 / 9.17 / 9.07 / 9.49 / 10.13. — [PCM](https://arxiv.org/html/2405.18407)
- **VERIFIED** Steps vs quality, SDXL (Table 3, FID-SD on CC12M-30K, 1 / 2 / 4 / 8 / 16): PCM 8.76 / 7.02 / 6.59 / 5.19 / 4.92; SDXL-Lightning 8.69 / 7.29 / 5.26 / 5.83 / 6.10; SDXL-LCM 57.70 / 19.64 / 11.22 / 12.89 / 23.33. — [PCM](https://arxiv.org/html/2405.18407)
- **UNVERIFIED** Whether each PCM step count is a separately trained checkpoint (the method ties the number of phases to the step count; I did not confirm which checkpoints produced each column).

**TCD (arXiv 2402.19159)**
- **VERIFIED** Steps vs quality, SDXL, COCO val (Table 1; 2 / 4 / 8 / 20 steps): TCD FID 14.66 / 12.68 / 13.64 / 13.56; Image Complexity Score 0.4701 / 0.5095 / 0.5336 / 0.5563; ImageReward 34.58 / 68.49 / 73.09 / 74.96; PickScore 21.51 / 22.31 / 22.5 / 22.36. LCM FID 16.15 / 15.03 / 16.93 / 18.13; ImageReward 18.78 / 52.72 / 55.16 / 49.32. Text: "LCM experiences a notable decline in quality at high NFEs". — [TCD](https://arxiv.org/html/2402.19159)
- **UNVERIFIED** Loss placement: trajectory consistency loss at randomly sampled (t, s) pairs on noised real data (consistent with the paper's Fig. 2 caption, "Trajectory Consistency Function (TCF) for training"; I did not extract the loss equation).

**Hyper-SD (arXiv 2404.13686)**
- **VERIFIED** TSCD loss at a random start timestep within every segment: "The starting timesteps t_n are uniformly and randomly sampled from {t1,...,t_{N−1}}. We then sample ending timesteps t_end ∈ [t_b, t_{n−1}]"; `L_TSCD = d(Ψ(x_tn, f_stu(x_tn,tn,c), t_end), Ψ(x̂_{tn−1}, f⁻_stu(x̂_{tn−1},tn−1,c), t_end))` (Sec. 3.1). Segments reduced "8 → 4 → 2 → 1 in four stages". — [Hyper-SD](https://arxiv.org/html/2404.13686)
- **VERIFIED** MSE vs adversarial by stage: "we employ a hybrid of adversarial loss ... and Mean Squared Error (MSE) Loss. Empirically, we observe that MSE Loss is more effective when the predictions and target values are proximate (e.g., for k=8,4), whereas adversarial loss proves more precise as the divergence between predictions and targets increases (e.g., for k=2,1). Accordingly, we dynamically increase the weight of the adversarial loss and diminish that of the MSE loss across the training stages." — [Hyper-SD](https://arxiv.org/html/2404.13686)
- **VERIFIED** DMD is used only for the one-step enhancement: "we advance one-step generation with an optimized Distribution Matching Distillation (DMD) technique. ... We incorporate a Mean Squared Error (MSE) loss alongside the score-based distillation to promote training stability." (Sec. 3.3). — [Hyper-SD](https://arxiv.org/html/2404.13686)
- **VERIFIED** Steps evidence is thin (Table 2, COCO-5k; CLIP Score / Aes Score / Image Reward / Pick Score): Hyper-SDXL 4-step LoRA 32.56 / 5.74 / 0.93 / 0.232; Hyper-SDXL 1-step UNet 32.85 / 5.85 / 1.19 / 0.231 (different checkpoints; no 8-step row in this table). — [Hyper-SD](https://arxiv.org/html/2404.13686)
- Official training code: **not released** as far as I could tell (**UNVERIFIED**; I did not open the ByteDance/Hyper-SD repo).

**SDXL-Lightning (arXiv 2402.13929)**
- **VERIFIED** Loss at an arbitrary timestep of noised real data: "given data x0, c from the dataset, and noise ε, we jump to arbitrary timestep t: x_t = forward(x0, ε, t). We use the frozen teacher network to perform n inference steps to derive x_{t−ns}"; the student predicts x_{t−ns}; original PD loss `L_mse = ‖x̂_{t−ns} − x_{t−ns}‖²` is replaced: "we use an adversarial discriminator ... computes the probability of x_{t−ns} being generated from the teacher as opposed to the student, given condition x_t and c" (Sec. 2.3, 3.2). — [SDXL-Lightning](https://arxiv.org/html/2402.13929)
- **VERIFIED** MSE → blur (Sec. 1, 3.1): "progressive distillation with mean squared error (MSE) loss produces blurry results under 8 inference steps"; "This explains why distillation with MSE loss produces blurry results. The student model simply does not have the capacity to match the teacher"; "We find that other distance metrics, e.g. L1 and perceptual loss, also produce undesirable results." Where MSE is still used: "we perform distillation from 128 steps directly to 32 steps with MSE loss. We find MSE is sufficient for the early stage." Then "adversarial loss to distill the step count in this order: 32 → 8 → 4 → 2 → 1" (Sec. 3.6). — [SDXL-Lightning](https://arxiv.org/html/2402.13929)
- **VERIFIED** Steps vs quality (Table 2, 10K COCO prompts; FID Whole / FID Patch / CLIP): Ours 1 step 22.61 / 41.53 / 26.02; 2 steps 23.11 / 35.12 / 25.98; 4 steps 22.30 / 33.52 / 26.07; 8 steps 21.43 / 33.55 / 25.86; SDXL 32 steps 18.49 / 35.89 / 26.48. Text: "the quality degrades as the number of inference steps decreases". Each step count is its own distillation stage/checkpoint. — [SDXL-Lightning](https://arxiv.org/html/2402.13929)

**Imagine Flash (arXiv 2405.05224)**
- **VERIFIED** Backward distillation with stop-gradient (Sec. 4.1): "we first perform backward iterations of the student model to obtain x^Θ_{T→t} = stopgrad(f_Θ^{|T−t|}(x_T)), and then use this as input for both the student and teacher models"; footnote: "the computation of x^Θ_{T→t} is cheap, as we distill for few steps only and gradient computation are omitted ∀ t′ > t." — [Imagine Flash](https://arxiv.org/html/2405.05224)
- **VERIFIED** Squared-error regression to a teacher target at EVERY student step (Eq. 8, Shifted Reconstruction Loss): `∇_Θ ‖ x̂0(f_Φ^k(χ_{tΦ}), ε̂_Φ, γ(t)/k) − x̂0(x^Θ_{T→t}, ε̂_Θ, t) ‖²`, where the target is the teacher run for k=8 steps from the student's own x0 prediction re-noised to γ(t): "γ(t>900) := 990; γ(900≥t>500) := 950; γ(t≤500) := 200". Student timesteps: "t ∈ {999, 750, 500} and t ∈ {999, 666} for our 3-step and 2-step models". Stated intent: "distill structural knowledge during the early backward steps and focus on generating more refined details towards the final backward steps". — [Imagine Flash](https://arxiv.org/html/2405.05224)
- **VERIFIED** An adversarial loss is added ("we train our model with an additional adversarial loss ... StyleGAN-T discriminator"); the paper does not say at which steps it is applied (**not stated**). — [Imagine Flash](https://arxiv.org/html/2405.05224)
- **VERIFIED** Ablation (Table 3, 3-step, FID / CLIP): Ours 35.5 / 30.2; w/o Noise Correction 35.5 / 30.0; w/o Discriminator 39.0 / 29.0; w/o Backward Distillation 44.2 / 28.2; w/o SRL 45.9 / 25.7. "Without backward distillation ... this quality degradation is characterized by increased blurriness"; "Removing the discriminator slightly blurs the images". — [Imagine Flash](https://arxiv.org/html/2405.05224)
- **VERIFIED** Steps vs quality (Table 1, COCO2017 5k; FID / CLIP): 1 step 40.4 / 29.0; 2 steps 34.7 / 30.1; 3 steps 35.5 / 30.2; Emu teacher 25 steps 35.7 / 30.8. — [Imagine Flash](https://arxiv.org/html/2405.05224)

**SiD / SiDA / few-step SiD (arXiv 2404.04057, 2410.14919, 2505.12674)**
- **VERIFIED** SiD and SiDA are one-step: few-step SiD describes SiD as "a data-free, one-step distillation framework" and says the earlier SiDA work "is optimized without CFG or multistep generation". — [Few-step SiD](https://arxiv.org/html/2505.12674)
- **VERIFIED** Few-step SiD defines and compares the two placements (Sec. 3.1): "Final-Step Matching, which compares only the final output x_g^(K) against the data distribution, and Uniform-Step Matching, which compares a uniform mixture over the outputs of all generation steps". Final-step: "backpropagating through the entire generation chain ... while increasing K can improve FID scores for final-step matching, it also slows convergence and tends to degrade the CLIP scores." Uniform-step: "randomly samples a step k ∈ {1,...,K} and generates its output as x_g^(k) = G_θ(a_tk sg(x_g^(k−1)) + σ_tk z_k, τ_k, c) ... sg(·) denotes stop-gradient that prevents gradients from propagating into earlier steps. Ideally, each output—including both final and intermediate steps—should align with the data distribution." It notes the same scheme with t_init = T "was employed in Kohler et al. (2024) and Yin et al. (2024a), where it is referred to as 'backward simulation.'" — [Few-step SiD](https://arxiv.org/html/2505.12674)
- **VERIFIED** Numbers (Table 6, SD1.5, 30k COCO-2014 prompts; FID / CLIP): SiDa Zero-CFG 1 step 9.63 / 0.321; final-step matching 2 steps 8.75 / 0.315, 4 steps 8.52 / 0.308; uniform-step matching 2 steps 10.71 / 0.321, 4 steps 10.07 / 0.321. Text: "final-step matching improves FID but lowers CLIP, suggesting increased diversity at the cost of alignment. Uniform-step matching maintains high CLIP while also benefiting FID as the number of steps increases." — [Few-step SiD](https://arxiv.org/html/2505.12674)

**Multistep Consistency Models (arXiv 2403.06807)**
- **VERIFIED** Loss in x-space at a random t inside each of the N segments, `L_t = w_t · ‖x̂_diff‖` "for instance w_t = SNR(t)+1" (Algorithm 1). — [Multistep CM](https://arxiv.org/html/2403.06807)
- **VERIFIED** Steps vs quality (Table 1, FID, consistency distillation; 1 / 2 / 4 / 8 / 16 steps): ImageNet64 small 4.3 / 2.0 / 1.7 / 1.6 / 1.5; ImageNet128 small 8.5 / 3.1 / 2.4 / 2.1 / 2.0; ImageNet64 large 3.2 / 1.9 / 1.6 / 1.4 / 1.4; ImageNet128 large 7.0 / 3.1 / 2.3 / 2.1 / 2.0. — [Multistep CM](https://arxiv.org/html/2403.06807)

**Moment Matching distillation (Salimans et al. 2024, arXiv 2406.04103) — DMD-type multi-step**
- **VERIFIED** Loss at a random continuous time, input is noised REAL data (Algorithm 2): "Sample target time s ~ p(s), sample time delta δt ~ U[0, 1/k]. Set sampling time t = minimum(s+δt, 1). Sample clean data from D and do forward diffusion to produce z_t. Sample z_s from the distilled generator using x̃ = g_η(z_t), z_s ~ q(z_s|z_t, x̃)"; generator loss `L(η) = w(s) x̃ᵀ sg[g_φ(z_s) − g_θ(z_s)]`. "we have chosen to train our generator g_η on all continuous times t ∈ (0,1] even though at inference time we only evaluate on k discrete timesteps." — [Moment Matching](https://arxiv.org/html/2406.04103)
- **VERIFIED** Design statement against regression-to-the-mean: "the goal is now no longer for x̃ = g_η(z_t, t) to approximate the expectation E_q[x|z_t] but rather to produce an approximate sample from this distribution." — [Moment Matching](https://arxiv.org/html/2406.04103)
- **VERIFIED** Steps vs quality (Tables 1–2, alternating version; FID / IS at 1, 2, 4, 8 steps): ImageNet 64: 3.0 / 89; 3.86 / 60; 1.50 / 75; 1.24 / 78. ImageNet 128: 3.3 / 170; 3.14 / 163; 1.72 / 184; 1.49 / 184. Text: "especially competitive when using 8+ sampling steps"; "Algorithm 2 is stable ... especially when taking k ≥ 8 sampling steps". — [Moment Matching](https://arxiv.org/html/2406.04103)

**TDM (arXiv 2503.06674) — distribution matching on the student trajectory**
- **VERIFIED** "at each training iteration, we use an ODESolver ... to sample from the K-step student model and save the intermediate samples x_ti on the trajectory", then minimises a reverse KL at each; "when backpropagating through x_t, we only consider one ODE step for saving GPU memory"; "we deliberately ensure that the diffused intervals [t_i, t_{i+1}] do not overlap ... trajectory samples at different timesteps have different distributions." Critique of plain distribution matching: "These methods mostly ignore the intermediate steps of trajectory, making it hard to extract extra information with increased sampling steps." — [TDM](https://arxiv.org/html/2503.06674)

**SANA-Sprint (arXiv 2503.09641)**
- **VERIFIED** One model for 1–4 steps; Table 2 rows (steps: FID / CLIP / GenEval, MJHQ-30K): 0.6B: 1 step 7.04 / 28.04 / 0.72; 2 steps 6.54 / 28.40 / 0.76; 4 steps 6.48 / 28.45 / 0.76. 1.6B: 1 step 7.69 / 28.27 / 0.76; 2 steps 6.50 / 28.45 / 0.77; 4 steps 6.54 / 28.45 / 0.77. (The abstract quotes "7.59 FID and 0.74 GenEval in only 1 step", which differs from the table rows I extracted; flagging the discrepancy, possibly a version/row difference.) — [SANA-Sprint](https://arxiv.org/html/2503.09641)

### Inferences
- Across this family the common pattern is "one random timestep (or segment) per iteration, loss on that step's output"; the only family member that ever uses a final-output-only loss is few-step SiD's final-step matching baseline, which needs backprop through all steps and loses CLIP.
- Where squared-error regression is applied at every step (PD, Multistep CM, LCM/PCM/Hyper-SD, Imagine Flash, CTM), the target is always tied to the same input as the student (teacher ODE point from the same x_t, EMA-model output at the adjacent ODE point, or teacher run from the student's own latent). Regression toward REAL data appears only as (a) CTM's DSM on the zero-length jump g_θ(x_t,t,t) from noised real data and (b) UFOGen's diffusion-style term (see Q6).

### Gaps
- TCD loss equation and Hyper-SD training code not opened. PCM per-step checkpoint mapping not confirmed.
- No paper in this group reports a 5-step or 6-step student.

---

## Q5. Progressive Distillation (Salimans & Ho 2022): the x-space MSE at every student step

### Takeaway
PD applies a weighted x-space squared error at a uniformly sampled student step every iteration, on noised real data, toward a deterministic teacher target; the paper itself explains that regressing toward the original data instead gives a blurry (posterior-mean) prediction.

### Cited Findings
- **VERIFIED** Loss (Algorithm 2): `t = i/N, i ~ Cat[1,...,N]`; `z_t = α_t x + σ_t ε`; two teacher DDIM steps give `x̃ = (z_t'' − (σ_t''/σ_t) z_t) / (α_t'' − (σ_t''/σ_t) α_t)` ("Teacher x̂ target"); `L_θ = w(λ_t) ‖x̃ − x̂_θ(z_t)‖²`. — [Progressive Distillation, arXiv 2202.00512](https://arxiv.org/html/2202.00512)
- **VERIFIED** Weightings (Sec. 4): "`L_θ = max(‖x − x̂_t‖², ‖ε − ε̂_t‖²) = max(α_t²/σ_t², 1) ‖x − x̂_t‖²`; 'truncated SNR' weighting" and "`L_θ = ‖v_t − v̂_t‖² = (1 + α_t²/σ_t²) ‖x − x̂_t‖²`; 'SNR+1' weighting". Plain SNR weighting "implicitly gives a weight of zero to data with zero SNR, and is therefore not a suitable choice for distillation". — [PD](https://arxiv.org/html/2202.00512)
- **VERIFIED** Sharp vs blurry target (Sec. 3): "The resulting target value x̃(z_t) is fully determined given the teacher model and starting point z_t, which allows the student model to make a sharp prediction when evaluated at z_t. In contrast, the original data point x is not fully determined given z_t, since multiple different data points x can produce the same noisy data z_t: this means that the original denoising model is predicting a weighted average of possible x values, which produces a blurry prediction." — [PD](https://arxiv.org/html/2202.00512)
- **VERIFIED** Steps vs quality (Table 2, CIFAR-10 FID): 1 step 9.12; 2 steps 4.51; 4 steps 3.00; 8 steps 2.57. Text (Fig. 4): "progressive distillation produces near optimal results up to 4 or 8 sampling steps. At 2 or 1 sampling steps, the sample quality degrades relatively more quickly." — [PD](https://arxiv.org/html/2202.00512)

### Inferences
- PD is the canonical "regression at every student step" method, and it works because the target is deterministic given the input. Its own text is the clearest primary-source statement of why an MSE toward real data at a noisy step blurs.

### Gaps
- None for this question.

---

## Q6. Papers that explicitly compare "loss on all/intermediate steps" vs "final output only", or report that a regression (MSE/LPIPS) on intermediate x0 predictions causes blur or hurts diversity

### Takeaway
I found one explicit head-to-head of final-only vs every-step placement (few-step SiD, for a distribution-matching loss, not a regression) and one explicit claim that clean-x0 supervision at randomly truncated intermediate steps costs diversity (Phased DMD). I found NO paper that ablates a regression/MSE-to-target term on intermediate steps against the same term on the final step only. Statements that MSE-type regression blurs few-step students exist (SDXL-Lightning, PD), but they concern regression in general, not intermediate-vs-final placement.

### Cited Findings
- **VERIFIED** Final-only vs every-step, distribution-matching loss (few-step SiD, Table 6 and Sec. 3.1; SD1.5, FID / CLIP): final-step matching 4 steps 8.52 / 0.308 vs uniform-step matching 4 steps 10.07 / 0.321; one-step 9.63 / 0.321. "final-step matching improves FID but lowers CLIP ... Uniform-step matching maintains high CLIP". — [Few-step SiD, arXiv 2505.12674](https://arxiv.org/html/2505.12674)
- **VERIFIED** Random-step x0 supervision hurts diversity (Phased DMD, Sec. 1–2): "DMD2 and Self-Forcing introduce a stochastic gradient truncation strategy (SGTS), where few-step backward simulation may terminate at a random step and gradient backpropagation is restricted to the final denoising step. This approach improves training convergence and stability by supervising all intermediate steps ... However, SGTS can terminate backward simulation after only one step during training, essentially distilling a one-step generator for that iteration. As a result, the generative diversity and motion dynamics ... are reduced to levels comparable to those of their one-step generators." Also: "the absence of explicit constraints on intermediate generator steps compromises training stability and results in suboptimal performance for few-step models" (about fully back-propagated final-only DMD). — [Phased DMD, arXiv 2510.27684](https://arxiv.org/html/2510.27684)
- **VERIFIED** Phased DMD diversity numbers for image generation (Table 3, 4-step students, 21 prompts × 8 seeds; mean pairwise DINOv3 cosine similarity ↓ / mean pairwise LPIPS distance ↑): Wan2.1-T2V-14B used for text-to-image: base 0.708 / 0.607, vanilla DMD 0.825 / 0.522, DMD2 0.826 / 0.521, Phased DMD 0.782 / 0.544. Qwen-Image: base 0.907 / 0.483, DMD2 0.941 / 0.309, Phased DMD 0.958 / 0.322 ("The diversity improvement on Qwen-Image is marginal"). Qualitative: "images generated by the vanilla 4-step DMD model exhibit a loss of fine details. Although the 4-step DMD2 model improves image quality, it does so at the cost of reduced diversity." — [Phased DMD](https://arxiv.org/html/2510.27684)
- **VERIFIED** Regression at intermediate steps on student-generated inputs is criticised by DMD2: "the teacher model of the regression loss now suffers from the training–test gap: it is never trained with synthetic images. This error is accumulated along the sampling path." — [DMD2](https://arxiv.org/html/2405.14867)
- **VERIFIED** Counter-evidence: Imagine Flash applies a squared-error teacher-target loss at every step on student-generated inputs and reports it as its most important component (Table 3: w/o SRL FID 45.9 / CLIP 25.7 vs full 35.5 / 30.2). Its targets are step-dependent: structure-level at early steps, detail-level at late steps. — [Imagine Flash](https://arxiv.org/html/2405.05224)
- **VERIFIED** MSE/L1/perceptual regression blurs few-step students (SDXL-Lightning Sec. 1, 3.1): "progressive distillation with mean squared error (MSE) loss produces blurry results under 8 inference steps"; "other distance metrics, e.g. L1 and perceptual loss, also produce undesirable results". — [SDXL-Lightning](https://arxiv.org/html/2402.13929)
- **VERIFIED** Regression toward real data from a noisy input is a posterior mean, hence blurry (PD Sec. 3): "the original denoising model is predicting a weighted average of possible x values, which produces a blurry prediction." — [PD](https://arxiv.org/html/2202.00512)
- **VERIFIED** Stage-dependent MSE (Hyper-SD Sec. 3.1): "MSE Loss is more effective when the predictions and target values are proximate (e.g., for k=8,4), whereas adversarial loss proves more precise as the divergence between predictions and targets increases (e.g., for k=2,1)." — [Hyper-SD](https://arxiv.org/html/2404.13686)
- **VERIFIED** Regression toward real x0 at all timesteps as a stabiliser in a diffusion-GAN (UFOGen, one-step sampling): generator gradient `∇_θ( −log D_φ(x′_{t−1}, t−1) + λ_KL γ_t ‖x0 − x′0‖² )`; "The objective consists of an adversarial loss to match noisy samples at time step t−1, and a reconstruction loss at time step 0. Note that the reconstruction term is essentially the training objective of diffusion models"; "This introduction of a reconstruction objective plays a pivotal role in enhancing the stability of the training dynamics." Inputs there are noised REAL images, so x0 is paired with the input. — [UFOGen, arXiv 2311.09257](https://arxiv.org/html/2311.09257)
- **VERIFIED** DSM-to-real-data weight must not dominate (CTM Fig. 11): "It preserves sample quality for small NFE unless DSM scale outweighs CTM." — [CTM](https://arxiv.org/html/2310.02279)
- **VERIFIED** Regression bounds the student by the teacher (DMD2 Sec. 1): the regression loss "causes the student's quality to be upper-bounded by the teacher's". — [DMD2](https://arxiv.org/html/2405.14867)

### Inferences
- In every surveyed method that uses a regression term, the regression target is paired with the student's input: same noise z (DMD), same x_t (PD, LCM, PCM, Hyper-SD, CTM, Multistep CM, UFOGen with noised real data), or a teacher run started from the student's own latent/output (ADD, Imagine Flash). I did not find any surveyed image method that regresses the output of a backward-simulated (student-generated-input) step toward an unpaired real sample. So the literature gives no direct precedent, for or against, for a squared-error-to-real-data term on a backward-simulated final step, and none for extending it to intermediate steps.
- The primary-source reasoning that bears on "add the regression to intermediate (higher-noise) passes too": (i) PD and Moment Matching say that an x0 regression at a noisy step is minimised by the posterior mean, which is blurry, unless the target is fully determined by the input; this effect grows with the noise level of the pass; (ii) Lightning reports MSE/L1/perceptual regression blurs students below 8 steps; (iii) CTM reports a real-data DSM term is harmless only while its scale stays below the main loss; (iv) Imagine Flash is the one case where an every-step squared-error loss is the main driver, and there the target is a teacher refinement of the student's own prediction, not real data.
- On placement of distribution-level losses (DMD/GAN): DMD2, few-step SiD (uniform-step), ADD, LADD, PCM, CTM all supervise every step's output; only few-step SiD's final-step baseline and "vanilla few-step DMD" in Phased DMD supervise the final output alone, and both require backprop through all steps. No surveyed method applies a GAN to the last step only while applying DMD to the other steps only.

### Gaps
- No direct ablation found of "regression/MSE/LPIPS on intermediate x0 outputs + final" vs "final only" for a few-step student. This is a genuine hole in the literature I searched, not a search omission I can rule out for all papers.
- I did not survey video distillation papers (out of scope here), where Self-Forcing/CausVid-style truncation is discussed more.

---

## Q7. Diminishing-returns evidence for 4 → 5 / 6 / 8 steps in distilled students

### Takeaway
No surveyed paper reports a 5- or 6-step distilled student, and none compares 4 vs 5 for a DMD-type student. Where 4 and 8 steps are both reported, the 4 → 8 change is small relative to 1 → 4 and is often flat or negative on at least one metric; DMD2's 4-step SDXL model already matches its teacher on the reported metrics.

### Cited Findings
(all rows VERIFIED from the tables cited in Q2–Q5; change = value at 8 steps minus value at 4 steps unless noted)
- DMD-type: Moment Matching, ImageNet 64 FID 1 / 2 / 4 / 8 steps = 3.0 / 3.86 / 1.50 / 1.24 (4→8: −0.26; 2→4: −2.36); ImageNet 128 = 3.3 / 3.14 / 1.72 / 1.49 (4→8: −0.23; 2→4: −1.42). — [Moment Matching, Tables 1–2](https://arxiv.org/html/2406.04103)
- DMD-type: DMD2 SDXL, 1 vs 4 steps: FID 19.01 → 19.32; Patch FID 26.98 → 20.86; CLIP 0.336 → 0.332; teacher (100 passes, cfg 6) 19.36 / 21.38 / 0.332. — [DMD2, Table 2](https://arxiv.org/html/2405.14867)
- Score-distillation-type: few-step SiD (uniform-step, SD1.5), 1 / 2 / 4 steps FID 9.63 / 10.71 / 10.07, CLIP 0.321 / 0.321 / 0.321. — [Few-step SiD, Table 6](https://arxiv.org/html/2505.12674)
- Adversarial progressive: SDXL-Lightning 4 → 8: FID (Whole) 22.30 → 21.43; FID (Patch) 33.52 → 33.55; CLIP 26.07 → 25.86. — [SDXL-Lightning, Table 2](https://arxiv.org/html/2402.13929)
- Consistency: LCM 4 → 8: FID 11.10 → 11.84; CLIP Score 28.69 → 28.84. — [LCM, Table 1](https://arxiv.org/html/2310.04378)
- Consistency: TCD (SDXL) 4 → 8: FID 12.68 → 13.64; ImageReward 68.49 → 73.09; PickScore 22.31 → 22.5; Image Complexity Score 0.5095 → 0.5336. — [TCD, Table 1](https://arxiv.org/html/2402.19159)
- Consistency: PCM 4 → 8 → 16: SD1.5 FID-SD (COCO-30K) 5.81 → 5.00 → 4.70, FID-CLIP 9.07 → 9.49 → 10.13; SDXL FID-SD (CC12M-30K) 6.59 → 5.19 → 4.92. — [PCM, Tables 1 and 3](https://arxiv.org/html/2405.18407)
- Consistency: Multistep CM (distilled) 4 → 8 → 16: ImageNet64 small 1.7 → 1.6 → 1.5; ImageNet128 small 2.4 → 2.1 → 2.0; ImageNet128 large 2.3 → 2.1 → 2.0. — [Multistep CM, Table 1](https://arxiv.org/html/2403.06807)
- Regression: PD CIFAR-10 FID 4 → 8: 3.00 → 2.57 (1 → 2 → 4: 9.12 → 4.51 → 3.00). — [PD, Table 2](https://arxiv.org/html/2202.00512)
- Below 4: Imagine Flash 2 → 3 steps: FID 34.7 → 35.5, CLIP 30.1 → 30.2 (teacher 35.7 / 30.8). SANA-Sprint 0.6B 2 → 4 steps: FID 6.54 → 6.48, GenEval 0.76 → 0.76. — [Imagine Flash, Table 1](https://arxiv.org/html/2405.05224); [SANA-Sprint, Table 2](https://arxiv.org/html/2503.09641)
- Sampling a model at more steps than it was trained for can hurt: SDXL-Turbo FID-SD 1 / 2 / 4 / 8 / 16 = 6.64 / 6.53 / 7.39 / 13.88 / 26.55; CTM-SD1.5 FID-SD 63.55 / 9.93 / 9.30 / 15.62 / 21.75. — [PCM, Tables 1 and 3](https://arxiv.org/html/2405.18407)

### Inferences
- Doubling 4 → 8 typically buys roughly 0.1–0.5 FID on ImageNet-scale benchmarks and mixed-sign changes on text-to-image FID/CLIP; a single extra step (4 → 5) would be expected to buy a fraction of that. This is an extrapolation: no source measures 5 steps.
- The metrics that still move from 4 to 8 are detail/preference-type ones (TCD ImageReward and complexity score, PCM FID-SD), not CLIP or whole-image FID; DMD2's Patch FID is the metric that moved most from 1 to 4 steps. If a 5th pass helps, the surveyed data suggests it would show in fine-detail metrics rather than in alignment or whole-image FID.
- An added step only helps if it is trained at that schedule: models sampled off their trained schedule degrade (Turbo, CTM rows above).

### Gaps
- No 4-vs-5 or 4-vs-6 measurement for any distilled image student; no human-preference study by step count beyond 1 vs 4 (ADD, LADD). No DMD2-style student reported at 8 steps for images.

---

## Q8. Cross-work summary table

### Takeaway
Random-single-step supervision with a detached input (or noised-data input) is the norm; regression terms, where present, use input-paired teacher/ODE targets; DMD2 is the only DMD+GAN multi-step image method here and applies both losses to the same randomly chosen step.

### Cited Findings
All cells VERIFIED in the sections above unless marked (U) = UNVERIFIED or "n.s." = not stated in the primary source. Sources as linked above.

| work | #student steps | loss(es) | applied to which step's output | gradient through earlier steps? | regression-to-target term? | steps-vs-quality evidence |
|---|---|---|---|---|---|---|
| DMD (2311.18828) | 1 | DMD + LPIPS regression | the single output | n/a | Yes: LPIPS to teacher ODE sample from same noise, λ=0.25 | n/a; w/o regression FID 2.66→5.58 (CIFAR), 2.62→5.61 (ImageNet) |
| DMD2 (2405.14867) | 1 or 4 (999/749/499/249) | DMD + GAN (weight 5e-3 in SDXL script) | x0 of ONE random step per iteration (any of the 4), both losses on it | No (earlier steps under `no_grad`; backward sim) | No (removed; only 10K-pair pre-training for 1-step SDXL) | SDXL 1 vs 4 steps: FID 19.01/19.32, Patch FID 26.98/20.86, CLIP 0.336/0.332 |
| ADD (2311.17042) | N=4 trained (τ_n=1000; others n.s.) | adversarial + teacher distillation, λ=2.5 | x0 at one uniformly sampled student timestep | n/a (input = noised real) | Yes: distance to teacher denoising of the student's re-noised output | User studies only; released Turbo degrades at 8/16 steps (PCM tables) |
| LADD (2403.12015) | 4 trained (t=1, 0.75, 0.5, 0.25; p=0.7/0.1/0.1/0.1) | adversarial on teacher features | x0 at one sampled timestep | n/a (input = noised teacher-synthetic) | No for synthetic data (kept only for inpainting) | "four steps instead of one significantly improves" (human pref., no table) |
| LCM (2310.04378) | 1–8 | consistency distillation | f_θ at one random timestep | n/a (noised real) | Yes: to EMA-model output at adjacent ODE point | FID 1/2/4/8 = 35.36/13.31/11.10/11.84 |
| CTM (2310.02279) | any | CTM + DSM + GAN (adaptive weights) | CTM and GAN on x_est at random (t,s); DSM on g_θ(x_t,t,t) at random t | n/a (noised real); stop-grad on transport to time 0 | Yes: CTM to teacher/EMA target; DSM squared error to real x0 | ImageNet-64 FID NFE 1/2 = 1.92/1.73 |
| PCM (2405.18407) | 1–16 (M phases) | phased consistency + adversarial (λ=0.1) | phase end-point prediction at one random timestep in one random phase | n/a (noised real) | Yes: to EMA-model output (l2/huber) | SDXL FID-SD 1/2/4/8/16 = 8.76/7.02/6.59/5.19/4.92 |
| TCD (2402.19159) | 2–20 | trajectory consistency (U) | random (t,s) (U) | n/a (U) | Yes (U) | FID 2/4/8/20 = 14.66/12.68/13.64/13.56 |
| Hyper-SD (2404.13686) | 1–8 | TSCD (MSE + adversarial), human feedback; DMD + MSE for 1-step | random start timestep in each segment; DMD on 1-step output | n/a (noised real) | Yes: MSE to segment target, weight reduced as segments shrink | Table 2 only 1 vs 4 (different checkpoints) |
| SDXL-Lightning (2402.13929) | 1/2/4/8 (separate stages) | adversarial (MSE only for 128→32) | prediction of x_{t−ns} at arbitrary t | n/a (noised real) | No below 32 steps ("MSE ... blurry results under 8 inference steps") | Patch FID 1/2/4/8 = 41.53/35.12/33.52/33.55 |
| Imagine Flash (2405.05224) | 2 (999/666) or 3 (999/750/500) | squared-error SRL to shifted teacher target + adversarial | x0 at each student step t (adversarial placement n.s.) | No (stopgrad on backward iterations) | Yes: teacher run k=8 steps from student's re-noised x0 | FID 1/2/3 = 40.4/34.7/35.5; w/o SRL 45.9 |
| SiD / SiDA (2404.04057 / 2410.14919) | 1 | Fisher-divergence score distillation (+ diffusion GAN in SiDA) | the single output | n/a | No | n/a |
| Few-step SiD (2505.12674) | 1/2/4 | SiD (+ diffusion GAN) | uniform-step: one random step's output; final-step: last output only | uniform: No (sg); final: Yes (full chain) | No | SD1.5 4-step FID/CLIP: final 8.52/0.308, uniform 10.07/0.321 |
| Progressive Distillation (2202.00512) | N halved each round | weighted x-space MSE | x̂ at one uniformly sampled step i ~ Cat[1..N] | n/a (noised real) | Yes: to 2-step teacher DDIM target | CIFAR FID 1/2/4/8 = 9.12/4.51/3.00/2.57 |
| Multistep CM (2403.06807) | 1–16 | x-space consistency, w=SNR+1 | one random t inside a segment | n/a (noised real) | Yes: to teacher/EMA target | IN64 small FID 1/2/4/8/16 = 4.3/2.0/1.7/1.6/1.5 |
| Moment Matching (2406.04103) | 1–8 | DMD-type moment matching | x̃ at one random continuous time | n/a (noised real) | No | IN64 FID 1/2/4/8 = 3.0/3.86/1.50/1.24 |
| TDM (2503.06674) | K (4 shown) | reverse KL at trajectory points | intermediate samples x_ti on the student ODE trajectory | one ODE step only | No | n.s. in what I read |
| Phased DMD (2510.27684) | 4 | DMD per SNR phase | phase k's intermediate x_tk (not x0) | truncated | No | diversity table only (DINOv3/LPIPS) |
| UFOGen (2311.09257) | 1 at inference | adversarial at x_{t−1} + λ_KL γ_t ‖x0 − x′0‖² | every sampled t | n/a (noised real) | Yes: squared error to the real x0 that produced the input | n.s. in what I read |

### Inferences
- Mapping onto the system described in the brief (DMD on one random pass among 1–3; GAN + squared-error-to-real on the last pass only, detached input): the closest published design is DMD2, which differs in two ways: it puts the GAN on the same randomly chosen step as DMD (so every step gets both), and it has no regression term at all.
- No row has a regression-to-real-data term on a backward-simulated step; the rows with regression-to-real (CTM DSM, UFOGen) use noised real inputs so that the target is the image that generated the input.

### Gaps
- TCD and Hyper-SD rows rest partly on unopened material (marked U). SiD/SiDA rows rest on the few-step SiD paper's description of them plus the SiDA abstract, not on a full read of those two papers.
- ADM/DMDX (2507.18569), Flash Diffusion (2406.02347), NitroFusion (2412.02030), rCM (2510.08431), Diffusion2GAN (2405.05967) were downloaded but not analysed to a quotable standard; they are omitted from the table rather than filled from memory.
