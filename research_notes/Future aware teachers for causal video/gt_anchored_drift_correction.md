# GT-anchored drift correction (own rollouts as context, real continuation as target) vs teacher-score-only distribution matching

Scope note: every number below was read from the paper's arXiv HTML or abstract page (via a fetch tool that summarises pages) unless marked **[NOT VERIFIED]**. The fetch tool summarises pages, so "verbatim" quotes are as the tool returned them. Table values should be re-checked against the PDF before they go into a paper.

Taxonomy used throughout:
- **(A) GT-anchored closed loop**: the context is degraded by the model's own predictions, and the loss target is the real continuation. Examples: Stable Video Infinity (SVI), Resampling Forcing, Epona chain-of-forward (target not explicit), HorizonDrive SRR, AR Forcing (target not explicit).
- **(B) Self-generated targets, no teacher**: BAgger. The targets are the model's own reversed rollouts, which end on a real frame.
- **(C) Teacher score only, no GT on rollouts**: Self Forcing (DMD/SiD), Self Forcing++, CausVid, LongLive, HorizonDrive stage 2 (TRD).
- **(D) Open-loop robustness**: noisy context with GT targets but no own rollouts. Examples: GameNGen, Diffusion Forcing, History Guidance.

---

## Q1. Stable Video Infinity (SVI, error-recycling fine-tuning): how GT is used with the model's own errors, and long-video results

### Takeaway
SVI is the clearest GT-anchored method. It takes a real clip, adds the model's own banked errors to the clean video latent, the noise and the reference image, and trains the flow model to output the velocity that points to the **clean ground-truth latent**. At 250 s it keeps VBench subject consistency at 97.50 (FramePack 79.37). Its dynamic degree, however, is modest (17.61 to 21.43 in the "consistent" setting). Its own limitations section says it "corrects" legitimate test-time style as if it were error, which shows mild over-correction.

### Cited Findings
- **Inputs.** A clean clip and its reference image are VAE-encoded to X_vid and X_img, and noise X_noi ~ N(0, I) is drawn. Errors are injected probabilistically: X̃_vid = X_vid + 1_vid·E_vid, X̃_noi = X_noi + 1_noi·E_noi, X̃_img = X_img + 1_img·E_img. — [SVI arXiv 2510.09212 (HTML)](https://arxiv.org/html/2510.09212v1)
- **Injection probabilities (Table 9).** Latent 0.9, image 0.9, noise 0.01. The tool reported "a clean-input probability of 0.5", meaning that fraction of samples gets no error. — [SVI](https://arxiv.org/html/2510.09212v1)
- **How errors are computed.** One-step bidirectional integration: the forward pass gives a video estimate and the backward pass gives a noise estimate. E_vid = X̂_vid − X_vid^rcy and E_noi = X̂_noi^img − X_noi^rcy, i.e. residuals of the model's one-step predictions against the "recycled" references. E_img is sampled uniformly over the temporal axis of E_vid. — [SVI](https://arxiv.org/html/2510.09212v1); abstract: "approximate predictions with one-step bidirectional integration and calculate errors with residuals" — [arXiv abs](https://arxiv.org/abs/2510.09212)
- **Target is ground truth.** The loss is the squared error between the velocity predicted from error-injected inputs and V_t^rcy = X_vid − X̃_noi, where X̃_t = t·X̃_vid + (1−t)·X̃_noi. The target velocity points back to the **clean (GT) video latent** X_vid. — [SVI](https://arxiv.org/html/2510.09212v1)
- **Replay memory.** There are two banks (B_vid and B_noi). The 1000 training timesteps map onto 50 grid bins, each holding up to Z = 500 errors. When a bin is full, the most similar error (L2) is replaced. Warmup gathers errors across machines for 20 iterations. E_vid and E_noi are sampled from the current timestep's bin, and E_img from the video bank across all timesteps "because reference-image error accumulates over the whole trajectory". Table 8: Z = 1 and Z = 10 perform worst, and performance saturates at Z = 500. — [SVI](https://arxiv.org/html/2510.09212v1)
- **Training setup.** Wan2.1-I2V-14B-480P with LoRA rank 128 / alpha 128 on q, k, v, o, ffn.0 and ffn.2; lr 2e-5, 10 epochs. Data: MixKit (~6K videos) for Shot and Film, 5,000 Hallo3 clips for Talk, TikTok for Dance. Run on "a large-scale GH200 cluster". — [SVI](https://arxiv.org/html/2510.09212v1)
- **Long-video results.** Table 1 (Subject / Background / Aesthetic / Imaging / Dynamic / Smoothness):
  - Consistent, 50 s: SVI-Shot 98.13 / 98.19 / 63.84 / 71.88 / 17.61 / 98.93; Wan 2.1 87.03 / 92.45 / 56.40 / 65.70 / 12.68 / 98.51; FramePack 93.08 / 94.72 / 63.57 / 66.72 / 7.75 / 99.57; HistoryGuidance 83.77 / 90.90 / 40.42 / 55.48 / 4.93 / 99.38; StreamingT2V 84.79 / 89.27 / 56.81 / 66.41 / 57.04 / 99.00.
  - Consistent, 250 s: SVI-Shot 97.50 / 97.89 / 65.75 / 71.54 / 21.43 / 98.81; FramePack 79.37 / 86.64 / 55.66 / 57.61 / **0.00** / 99.63; HistoryGuidance 64.84 / 80.51 / 29.84 / 50.41 / 7.14 / 99.42; StreamingT2V 66.32 / 77.62 / 40.49 / 55.18 / 85.71 / 95.60; Wan 2.1 80.00 / 87.27 / 56.19 / 65.37 / 14.29 / 98.74.
  - Creative (prompt stream), 250 s: SVI-Shot 91.96 / 95.04 / 63.31 / 65.25 / 64.29 / 97.97; SVI-Film 70.90 / 84.30 / 55.09 / 57.73 / 64.29 / 98.89; FramePack 70.95 / 83.46 / 52.39 / 53.72 / 0.00 / 99.48.
  - Subject consistency drops 0.63 points from 50 s to 250 s for SVI-Shot, versus 7.03 for Wan 2.1 and 13.71 for FramePack.
  - Self Forcing and CausVid are **not** experimental baselines in SVI.
  - — [SVI](https://arxiv.org/html/2510.09212v1)
- **Conditional results.** Talking (Sync-C / Sync-D / FVD): SVI-Talk 6.12 / 8.74 / 390 vs MultiTalk 1.26 / 9.57 / 520. Dancing (PSNR / SSIM / FVD): SVI-Dance 20.01 / 0.71 / 299 vs UniAnimate-DiT 18.97 / 0.69 / 337. — [SVI](https://arxiv.org/html/2510.09212v1)
- **Ablation (Table 4, one epoch; Subj / Bg / Aes / Img).** Full 94.69 / 95.39 / 61.88 / 71.22; w/o E_img 73.82 / 84.21 / 49.58 / 57.63; w/o E_noi 94.22 / …; w/o E_vid 93.56 / …; Wan 2.1 66.73 / 82.83 / 43.95 / 42.31. Error on the **reference image** (the conditioning context) is the component that matters most. — [SVI](https://arxiv.org/html/2510.09212v1)
- **Self-generated vs handcrafted errors (Table 6; Subj / Bg / Aes / Img).** Self only 69.34 / 83.14 / 52.83 / 56.97; handcrafted only (blur and colour augmentation) 69.21 / 83.65 / 49.62 / 45.17; self + handcrafted 69.24 / 83.48 / 48.51 / 39.50. Handcrafted blur and colour corruption of the context **lowers imaging quality**. — [SVI](https://arxiv.org/html/2510.09212v1)
- **Correction strength (Table 7, LoRA alpha at test time).** Subject consistency is 92.16 at α = 0.2, 97.49 at 0.4, 99.59 at 0.8 and 98.54 at 1.0. The paper says weaker correction gives "more catastrophic errors". — [SVI](https://arxiv.org/html/2510.09212v1)
- **Metric gaming (Table 5).** "Copy Reference Img" scores 100.00% subject consistency with 0.00% dynamic degree. The authors say an "abnormally large dynamic degree … indicates uncontrollable motion degradation". — [SVI](https://arxiv.org/html/2510.09212v1)
- **Limitations stated by the authors:**
  - "adjacent clips can exhibit color shifts" when test styles differ from training; the authors suspect the model treats the style as an error and corrects it.
  - Identity drift or swap when a character leaves the frame, because there is no long-term memory.
  - "trained on small datasets without scaling up".
  - The paper does **not** discuss blur or diversity.
  - — [SVI](https://arxiv.org/html/2510.09212v1)

### Inferences
- SVI's GT anchoring works because the corruption is local and small. It is a one-step residual of the model's own prediction added to a real latent, applied to half or fewer of the samples. The real target is therefore still inferable from the corrupted context. This differs from anchoring a free-running, long-drifted rollout to the real ride.
- The colour-shift limitation is the most direct published sign of **over-correction toward the training distribution**: content the model cannot tell apart from error (a new style) gets "fixed". This matches the "rigid / pulled to the data mean" worry, but it is anecdotal and not measured.
- SVI's dynamic degree in the consistent setting (17.61 to 21.43) is only slightly above base Wan 2.1 (12.68 to 14.29). The authors frame this as controlled rather than suppressed motion, but SVI is not a high-motion method.

### Gaps
- No diversity or multi-sample variance measurements in SVI.
- No direct comparison against Self Forcing, Self Forcing++ or CausVid in the same table.
- Exact numbers for the Figure 5 drift curves are not available.
- GPU count and compute are not given.

---

## Q2. The wider family: Diffusion Forcing, History Guidance, Rolling Diffusion, noise augmentation, Self Forcing / Self Forcing++, BAgger, Resampling Forcing, CausVid

### Takeaway
GT-anchored closed-loop training without a teacher can match or beat teacher-distilled students on temporal stability at 15 s. Resampling Forcing gets the best Temp. score in all segments but loses on per-frame Visual: 63.99 vs LongLive 67.17 at 10 to 15 s. Teacher-score-only methods (Self Forcing, CausVid) beat teacher forcing and diffusion forcing at 5 s. Past their training length they collapse to near-static or over-exposed or darkened video unless trained on their own long rollouts (Self Forcing++). BAgger, which uses no GT continuation and no teacher, reports the best motion score of the compared open models (87.59 vs Self Forcing 73.93) and says distribution matching is "mode seeking".

### Cited Findings

**Resampling Forcing (Guo et al., Dec 2025): GT-anchored, teacher-free**
- **Method.** Each GT frame is noised to t_s, and the **online model** (stop-gradient, one-step Euler) denoises it autoregressively, conditioned on already-degraded history. The degraded frames x̃ become the history condition, and **"use the ground-truth video as the training objective."** t_s ~ LogitNormal(0, 1) with shift s = 0.6, which concentrates it in the low-noise region. "Using online model weights ensures that the error distribution evolves alongside training." Training starts with a 10K-step teacher-forcing warm-up, then 15K (5 s) + 5K (249 frames) steps of Resampling Forcing. — [Resampling Forcing arXiv 2512.15702](https://arxiv.org/html/2512.15702)
- **Table 1 (15 s, VBench Temp. / Visual / Text, segments 0–5 / 5–10 / 10–15 s):**
  - Ours: 91.20 / 64.72 / 25.79; 90.44 / 64.03 / 25.61; 89.74 / 63.99 / 24.39.
  - Self Forcing (Wan-14B teacher): 90.03 / 67.12 / 25.02; 84.27 / 66.18 / 24.83; 84.26 / 63.04 / 24.29.
  - CausVid: 89.35 / 65.80 / 23.95; 89.59 / 65.29 / 22.90; 87.14 / 64.90 / 22.81.
  - LongLive: 81.84 / 66.56 / 24.41; 81.72 / 67.05 / 23.99; 84.57 / 67.17 / 24.44.
  - — [Resampling Forcing](https://arxiv.org/html/2512.15702)
- **Table 2 (0–15 s, Temp. / Visual / Text).** Noise augmentation 87.15 / 61.90 / 21.44; parallel resampling 88.01 / 62.51 / 24.51; autoregressive resampling 90.46 / 64.25 / 25.26. Closed-loop corruption beats open-loop noise augmentation. — [Resampling Forcing](https://arxiv.org/html/2512.15702)
- **Claims and missing items.** The paper says that with self-resampling "errors no longer compound… stabilized to a near-constant level". It does not discuss blur, diversity or motion magnitude. The resampling-strength ablation (Fig. 7) is qualitative only. Its causality argument against distilled baselines: "the bidirectional teacher is inherently non-causal". In the milk-pouring example, LongLive's liquid level rises and then falls. — [Resampling Forcing](https://arxiv.org/html/2512.15702)

**BAgger (Po, Chan, Chen, Wetzstein; CVPR 2026): own rollouts, no teacher, no GT continuation**
- **Method.** Roll out from a real frame, **reverse** the clip, and re-prompt (e.g. "a reversed video of …"). The first 4 chunks (the most drifted frames) are kept clean as context, and the diffusion loss covers the remaining 3 chunks, which lead back toward the real start frame. The targets are self-generated frames; the only real frame is the original start frame. Seed data gets the standard Diffusion Forcing loss. Each round adds 27K corrective clips and retrains from base Wan2.1-1.3B for 16K steps. — [BAgger arXiv 2512.12080](https://arxiv.org/html/2512.12080v1)
- **Table 1 (50 s T2V; Subject / Bg / Smooth / Dynamic / Aesthetic / Imaging / ΔAes / ΔImg):**
  - Diffusion Forcing σ = 0: 80.70 / 87.74 / 98.11 / 81.25 / 53.05 / 59.97 / 5.12 / 7.34.
  - Diffusion Forcing σ = 0.2: 82.13 / 88.76 / 98.37 / 75.78 / 53.98 / 57.49 / 7.83 / 12.27.
  - History Guidance: 79.15 / 86.20 / 98.65 / 59.38 / 49.24 / 54.33 / 8.83 / 14.56.
  - BAgger round 1: 82.69 / 89.02 / 99.03 / **61.72** / 53.84 / 53.67 / 4.84 / 11.83.
  - BAgger round 2: 82.29 / … / 80.47 / 54.68 / 59.98 / 3.79 / 5.92.
  - BAgger round 3: 84.05 / 89.58 / 98.61 / 76.56 / 55.35 / 63.41 / 3.29 / 3.57.
  - — [BAgger](https://arxiv.org/html/2512.12080v1)
- **Table 2 (Motion Quality / Frame Quality).** BAgger 1.3B (no teacher, 20 NFE) 87.59 / 59.38; Self Forcing 1.3B (14B teacher, 4 NFE) 73.93 / **64.81**; MAGI-1 73.11 / 57.06; SkyReels-V2 71.87 / 56.72. — [BAgger](https://arxiv.org/html/2512.12080v1)
- **Qualitative statements:**
  - Distribution-matching losses are "known to be mode seeking and can suppress diversity".
  - Self Forcing reaches its quality "by generating relatively static video sequences".
  - Diffusion Forcing shows "pronounced over-smoothing and over-saturation".
  - History Guidance "over-attends to already drifted states", raising saturation and suppressing motion.
  - Seed-only training gives severe over-saturation, and one BAgger round over-corrects toward under-saturation (Fig. 6).
  - "Crucially, BAgger does not rely on distribution-matching losses."
  - — [BAgger](https://arxiv.org/html/2512.12080v1)

**Self Forcing (Huang et al., 2025): teacher score on own rollouts, data-free**
- **Table 2 (chunk-wise, VBench Total).** TF many-step 83.58; DF many-step 82.95; TF + DMD 82.32; DF + DMD 82.76; Self Forcing DMD 84.31 / SiD 84.07 / GAN 83.88. Frame-wise: TF 80.34; DF 77.24; Self Forcing DMD 84.26. — [Self Forcing arXiv 2506.08009](https://arxiv.org/html/2506.08009v1)
- **Use of data.** "DMD/SiD implementations of our algorithm remain data-free". The GAN variant's "real" set is 70k videos generated by the 14B model. No regression to GT on rollouts.
- **Noise augmentation.** Noisy context "does not fundamentally resolve the exposure bias problem".
- **Limitation.** "quality degradation remains observable when generating videos substantially longer than those seen during training."
- — [Self Forcing](https://arxiv.org/html/2506.08009v1)

**Self Forcing++ (Cui et al., ICLR 2026): teacher re-noising on long own rollouts, no GT**
- **Method.** The student rolls out N ≫ 5 s, and a contiguous window is sampled. "we add noise back to the denoised latent vectors and use it as the starting noise" (backward noise initialization). A frozen Wan2.1-T2V-1.3B teacher gives the DMD signal on the window. "we don't need real data for training." An optional GRPO stage uses an optical-flow reward. 4 min 15 s is reached "before GRPO". — [Self Forcing++ (HF paper md)](https://huggingface.co/papers/2510.02283.md); [arXiv abs](https://arxiv.org/abs/2510.02283v1)
- **Results at 100 s (Text / Temporal / Dynamic / Visual Stability / Framewise).** Self Forcing++ 26.04 / 90.87 / **54.12** / **84.22** / 60.66; Self Forcing 22.00 / 87.39 / 26.41 / 32.03 / 58.25; CausVid 24.41 / 89.06 / 34.60 / 39.21 / 61.01; SkyReels-V2 22.05 / 88.80 / 38.75 / 56.72 / 50.48; MAGI-1 23.75 / 87.62 / 22.21 / 39.38 / 50.90. At 50 s: SF++ 55.36 dynamic / 90.94 stability; Self Forcing 34.35 / 40.12; CausVid 37.35 / 40.47. Visual Stability is scored by Gemini-2.5-Pro. Framewise quality "is unreliable for long videos". — [Self Forcing++](https://huggingface.co/papers/2510.02283.md)
- **Failure modes of baselines.** "CausVid trends towards over-exposure, while Self-Forcing videos progressively darken". Baselines "frequently collapse into nearly static sequences". VBench "tends to overrate degraded and over-exposed frames". The paper reports no diversity metric. Stated limitations: slower training than teacher forcing, and no long-term memory. — [Self Forcing++](https://huggingface.co/papers/2510.02283.md)

**CausVid long-video behaviour (from third-party tables)**
- At 15 s, CausVid Temp. goes 89.35 → 89.59 → 87.14 across segments (Resampling Forcing Table 1). At 50/75/100 s, CausVid dynamic degree is 37.35 / 35.82 / 34.60 and visual stability 40.47 / 39.84 / 39.21 (Self Forcing++ Table). — [Resampling Forcing](https://arxiv.org/html/2512.15702); [Self Forcing++](https://huggingface.co/papers/2510.02283.md)

**Noise augmentation of context (open loop, GT target)**
- **GameNGen.** "we corrupt context frames by adding a varying amount of Gaussian noise to encoded frames"; the level is sampled uniformly up to 0.7, discretised into 10 buckets and embedded. It "allows the network to correct information sampled in previous frames, and is critical for preserving frame quality over time". Fig. 7: "When noise augmentation is not used quality degrades quickly after 10-20 frames" (PSNR and LPIPS vs GT over 64 steps, 512 trajectories; numbers only in the plot). — [GameNGen arXiv 2408.14837](https://arxiv.org/html/2408.14837)
- **DIAMOND.** The excerpt fetched did not describe context noise augmentation (Algorithm 1 noises only the target frame). Drift claim: with DDPM, error "leads to severe compounding error, causing the world model to quickly drift out of distribution". **[NOT VERIFIED: whether DIAMOND applies context noise augmentation.]** — [DIAMOND arXiv 2405.12399](https://arxiv.org/html/2405.12399)
- **Oasis.** Not fetched. **[NOT VERIFIED]**
- **Rolling Diffusion.** Not fetched. **[NOT VERIFIED]**
- **Diffusion Forcing and History Guidance.** No primary pages fetched; numbers above come from the BAgger and SVI tables.

### Inferences
- Methods that use GT continuations on own rollouts (SVI, Resampling Forcing) report strong **temporal consistency** but **not the best per-frame visual quality**. Self Forcing and LongLive Visual scores are higher at 0 to 10 s in Resampling Forcing's table, and Self Forcing's Frame Quality is the highest in BAgger's table. This is confounded by few-step distillation from a 14B teacher, so it is not clean evidence that GT anchoring costs sharpness.
- Teacher-score-only methods have a visible **motion and diversity cost**, documented by competitors:
  - static sequences (BAgger on Self Forcing; Self Forcing++ on Self Forcing and CausVid);
  - a "mode seeking" description of distribution matching (BAgger).
  - Self Forcing++ shows this mostly goes away once the student trains on its own long rollouts (dynamic degree about 54 at 100 s), still without GT.
- Closed-loop corruption beats open-loop noise augmentation at equal GT targets (Resampling Forcing Table 2: Temp. 90.46 vs 87.15).

### Gaps
- No primary-source fetch for Diffusion Forcing, History-Guided Video Diffusion (DFoT), Rolling Diffusion, Oasis or CausVid's own long-video section.
- No paper found that runs GT-target closed loop and teacher-score closed loop **on the same base model** in one table.

---

## Q3. Does pulling a drifted rollout toward the true continuation cause mean-seeking blur, rigid output or diversity loss when the real future is not inferable?

### Takeaway
I found **no paper that directly measures this failure** (blur or diversity loss from GT-anchoring heavily drifted rollouts). The evidence is indirect:
- **The mechanism exists.** L2-optimal one-step predictions are conditional means and blur (DIAMOND).
- **Over-correction is reported.** SVI "corrects" legitimate styles, BAgger round 1 under-saturates and loses motion (Dynamic 81.25 → 61.72), and Diffusion Forcing over-smooths.
- **The successful GT-anchored methods keep the corruption small** so the target stays inferable: low-noise resampling, one-step residual errors, and clean-input fraction.

### Cited Findings
- **DIAMOND on one-step denoising.** "The optimal single-step prediction is thus the expectation over possible reconstructions for a given noisy input". "single-step denoising interpolates between possible outcomes and results in blurry predictions"; "multi-step sampling produces a crisp image by driving the generation towards a particular mode". — [DIAMOND](https://arxiv.org/html/2405.12399)
- **SVI over-correction.** Adjacent clips show colour shifts; the model is suspected to treat the test style as error and correct it. Handcrafted blur and colour errors added to the context lower imaging quality (45.17 vs 56.97 for self errors; 39.50 when combined). — [SVI](https://arxiv.org/html/2510.09212v1)
- **SVI motion.** Dynamic degree 17.61 (50 s) and 21.43 (250 s), vs base Wan 2.1 12.68 / 14.29 and StreamingT2V 57.04 / 85.71. The authors read high dynamic degree as "uncontrollable motion degradation". — [SVI](https://arxiv.org/html/2510.09212v1)
- **BAgger.**
  - Round 1 has the lowest dynamic degree of all BAgger rounds (61.72 vs Diffusion Forcing 81.25) and lower Imaging (53.67); both recover by rounds 2 and 3 (Dynamic 80.47 / 76.56, Imaging 59.98 / 63.41).
  - Fig. 6: one round "over-corrects toward under-saturated outputs".
  - Diffusion Forcing shows "pronounced over-smoothing and over-saturation".
  - — [BAgger](https://arxiv.org/html/2512.12080v1)
- **Resampling Forcing design.** The resampling noise is concentrated at low t_s (shift s = 0.6), so degraded history stays close to GT. Visual score (63.99 to 64.72) is below teacher-distilled LongLive and Self Forcing (up to 67.17). — [Resampling Forcing](https://arxiv.org/html/2512.15702)
- **Distribution matching side.** BAgger: distribution-matching losses are "mode seeking and can suppress diversity". Self Forcing++: baselines "collapse into nearly static sequences". — [BAgger](https://arxiv.org/html/2512.12080v1); [Self Forcing++](https://huggingface.co/papers/2510.02283.md)
- **Driving models.** LongDWM: "The result of Vista shows extremely blurred frames" on long rollouts (Vista is trained on 25-frame clips). — [LongDWM arXiv 2506.01546](https://arxiv.org/html/2506.01546v1)

### Inferences
- A diffusion or flow loss with a GT target on a drifted context learns p(real future | drifted context). This is a **distribution**, not a mean, so multi-step sampling need not blur.
- The risk is subtler. When the drifted context and the real future disagree on content the model cannot infer (a car that exists in the real ride but not in the rollout, or a different lane), the learned conditional becomes broad. The model learns to **down-weight its context** and to regress toward typical training content, which is "rigid" or prior-like output.
- Blur in the literal sense is expected mainly where few-step or one-step generators are trained with such targets, per DIAMOND's mechanism. This matters for distilled 1 to 4 step students.
- SVI's colour-shift note and BAgger round 1's under-saturation and lost motion are consistent with this "pull to the prior" effect. Neither paper measured diversity.
- The successful GT-anchored methods avoid the regime by keeping corruption small and model-shaped: one-step residuals (SVI), low-t resampling with online weights (Resampling Forcing), scheduled late-to-early rollout recovery (HorizonDrive). None anchors a **minutes-long, free-running** rollout to the real ride's continuation.

### Gaps
- No ablation found that varies drift magnitude (how far the context is from GT) under a GT target and measures blur (sharpness/LPIPS), diversity (multi-sample variance) or motion.
- No paper reports per-sample diversity for SVI, Resampling Forcing or HorizonDrive.
- The specific "cartoonish" failure mode was not found in any source.

---

## Q4. Action-conditioned driving / navigation world models with GT-anchored training on own rollouts

### Takeaway
Driving and navigation is where GT anchoring on own rollouts is most direct:
- **HorizonDrive's Scheduled Rollout Recovery** explicitly trains reconstruction of ground-truth future clips from histories corrupted by the model's own predictions. It then distils a short-window student with teacher-rollout DMD, so it is a GT-anchored teacher followed by a distribution-matched student.
- **Epona** (chain-of-forward) and **AR Forcing** (robot navigation, RECON / SCAND / HuRoN / TartanDrive) feed own predictions back as context. Their pages do not state explicitly that the target is GT.
- I found no evidence that GAIA-1/2, Vista, NWM or Cosmos use own-rollout GT-anchored training.

### Cited Findings
- **HorizonDrive (arXiv 2605.11596).**
  - SRR "trains the base model to reconstruct ground-truth future clips from histories corrupted by the model's own predictions" (paraphrase by the fetch tool of the abstract). The schedule moves from late-rollout drift toward finer early-rollout correction.
  - Stage 2: the rollout-capable teacher is AR-extended, and a short-window student is trained with "teacher rollout DMD (TRD)".
  - On nuScenes, versus the strongest long-horizon streaming baselines: FID −52%, FVD −37%, ARE −21%, DTW −9% (relative). Minute-scale rollouts under bounded memory.
  - **The full PDF was too large to fetch, so there are no ablation numbers or blur/diversity statements.**
  - — [HorizonDrive abs](https://arxiv.org/abs/2605.11596)
- **Epona (ICCV 2025).**
  - Chain-of-forward: "we apply Chain-of-Forward every 10 steps, each time performing three forward passes". Each pass uses the one-step estimate x̂_0 = x_t + t·v_Θ(x_t, t) as context for the next. **The target for these passes is not stated explicitly** in the fetched text.
  - nuScenes: FID 7.5 / FVD 82.8, max 120 s (600 frames); Vista 6.9 / 89.4 (15 s); DrivingWorld 7.4 / 90.9 (40 s). InfinityDrive FVD 70.06 (appendix).
  - Without chain-of-forward: "Visual quality deteriorates rapidly after 10–20 seconds" (Fig. 7; the Fig. 8 ablation has no numbers in the text).
  - — [Epona arXiv 2506.24113](https://arxiv.org/html/2506.24113v1)
- **AR Forcing (arXiv 2605.31314), diffusion robot-navigation world models.** "integrates the standard diffusion loss into the autoregressive training loop"; "the model uses its own predictions to update the context". No discriminators or distribution-matching losses. Datasets: RECON, SCAND, HuRoN, TartanDrive. Improves "consistency of generated images during long-horizon navigation" and trajectory accuracy. The abstract does not name the base model (NWM?) and gives no numbers. — [AR Forcing abs](https://arxiv.org/abs/2605.31314)
- **LongDWM.** Does **not** train on own rollouts. It fixes the gap by coarse/fine decoupling plus fine-to-coarse flow distillation. nuScenes FVD at 113 frames: 289.5 vs Vista 398.5. — [LongDWM](https://arxiv.org/html/2506.01546v1)
- **GeoSCope.** Base driving models' long-horizon FVD rises 58 to 99% under rollout (search-snippet level only). **[NOT VERIFIED beyond snippet]** — [GeoSCope arXiv 2611.41463](https://arxiv.org/pdf/2611.41463)
- **Learning to Drive from a World Model (arXiv 2504.19077).** Uses noise-level augmentation and calls it essential for robustness to accumulated errors in sequential sampling (search-snippet level). **[NOT VERIFIED beyond snippet]** — [arXiv 2504.19077](https://arxiv.org/pdf/2504.19077)

### Inferences
- HorizonDrive is the closest published analogue to "GT-anchored teacher, then DMD student". Its reported gains (FID −52%, FVD −37%) suggest that GT-anchored rollout recovery produces a better long-horizon teacher than the alternatives it compares against. Whether this costs diversity is unknown.
- In driving, the real future is only partly inferable from (context, ego action): other agents' behaviour is not determined. This is exactly the regime where Q3's "pull to the prior" risk applies. None of these papers report diversity.

### Gaps
- No verified information on GAIA-1, GAIA-2, Vista, NWM (Navigation World Models), Cosmos, DrivingWorld or Oasis training against own rollouts. Not fetched within the tool budget; treat any claim about them as **[NOT VERIFIED]**.
- HorizonDrive's SRR schedule details, ablations and any blur/diversity analysis need the full PDF.
- AR Forcing's target (GT or not) and quantitative results need the full paper.
