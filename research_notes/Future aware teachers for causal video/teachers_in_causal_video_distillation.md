# What the teacher sees when a bidirectional video diffusion model is distilled into a causal / autoregressive few-step generator or world model

Verification legend used below:
- **[code-verified]**: I read this line myself in a shallow clone of the official repo (cloned 2026-12-12). The code line is quoted exactly.
- **[paper-quote via fetch]**: the text came from the paper's arXiv HTML page, but through a fetch tool that summarises the page. Short quoted phrases are probably verbatim. Treat them as near-verbatim until checked against the PDF.
- **[snippet only]**: seen only in a search-engine snippet or a site-generated overview. Unverified.

---

## Q1. CausVid (Yin et al., CVPR 2025): what attention the teacher uses, what it conditions on, why the distillation is asymmetric, and whether causal and bidirectional teachers are compared

### Takeaway
CausVid's teacher (the real score) is a full-attention bidirectional model. It scores the student's whole 21-latent-frame output at one shared noise level and receives no ground-truth frames directly. In the public code, however, the student's input during DMD is not a self-rollout. It is the **ground-truth (real MixKit) video latent, noised independently per 3-frame block** in diffusion-forcing style, and some blocks are given exactly the clean ground truth (timestep 0). Ground truth therefore reaches the teacher indirectly, through student outputs that were conditioned on noisy or clean ground truth. The paper ablates the teacher type: bidirectional beats causal on all three VBench-style axes.

### Cited Findings
- **Teacher attention.** "we employ bidirectional attention in the teacher model while constraining the student model to causal attention" — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Rationale for the asymmetric setup.** "causal diffusion models typically underperform their bidirectional counterparts"; with a causal teacher "issues such as error accumulation would propagate from teacher to student"; "To overcome the limitations of a causal teacher, we propose an asymmetric distillation approach." — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Causal vs bidirectional teacher ablation (Table 4; few-step, ODE init on, 4 steps).**

  | Teacher | Temporal Quality | Frame Quality | Text Alignment |
  |---|---|---|---|
  | Causal | 91.9 | 61.7 | 28.2 |
  | Bidirectional | 94.7 | 64.4 | 30.1 |

  The paper's conclusion: "the bidirectional teacher model outperforms the causal teacher model." The ablation measures no drift or long-horizon effect directly. — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Teacher config [code-verified].** `configs/wan_causal_dmd.yaml` sets `generator_task: causal_video`, `real_task_type: bidirectional_video`, `fake_task_type: bidirectional_video`, `real_guidance_scale: 3.5`, `num_frame_per_block: 3`, `image_or_video_shape: [1, 21, 16, 60, 104]`, `backward_simulation: false`, `data_path: mixkit_latents_lmdb`. — [CausVid repo](https://github.com/tianweiy/CausVid/blob/main/configs/wan_causal_dmd.yaml)
- **What the real score is called on [code-verified].** In `causvid/dmd.py`, `_compute_kl_grad` calls `self.real_score(noisy_image_or_video=noisy_image_or_video, conditional_dict=conditional_dict, timestep=timestep)`. Here `noisy_image_or_video` is the student prediction `pred_image` re-noised with `noise = torch.randn_like(image_or_video)`. The timestep goes through `_process_timestep(timestep, type=self.real_task_type)`, and for `bidirectional_video` that does `timestep[index] = timestep[index, 0]`, i.e. **one noise level for all 21 frames**. The teacher receives no other latent input (no ground truth, no context). — [CausVid dmd.py](https://github.com/tianweiy/CausVid/blob/main/causvid/dmd.py)
- **Student input during DMD is noised ground truth [code-verified].** With `backward_simulation: false`, `_run_generator` builds each candidate input as `noisy_image = self.scheduler.add_noise(clean_latent..., noise..., noisy_timestep...)`, and `else: noisy_image = clean_latent` when `timestep == 0`. It then picks a per-block index with `self._process_timestep(index, type=self.generator_task_type)` (one noise level per 3-frame block). In `train_distillation.py`, `clean_latent = batch["ode_latent"][:, -1]`, taken from the LMDB built from **real MixKit videos** ("We use the MixKit Dataset (6K videos) as a toy example for distillation"). The code also sets `gradient_mask = None  # timestep != 0`, so DMD gradients flow even into blocks whose input was the clean ground truth. — [CausVid dmd.py](https://github.com/tianweiy/CausVid/blob/main/causvid/dmd.py), [train_distillation.py](https://github.com/tianweiy/CausVid/blob/main/causvid/train_distillation.py), [README](https://github.com/tianweiy/CausVid)
- **Student attention mask [code-verified].** `causal_model.py` uses `return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)`, so each 3-frame block attends to all earlier blocks. Those earlier blocks are noisy ground truth in training, not clean frames. — [causal_model.py](https://github.com/tianweiy/CausVid/blob/main/causvid/models/wan/causal_model.py)
- **The paper's description of DMD inputs.** "The score function of the generator distribution is trained online using the generator's outputs." The paper does not say whether the teacher ever sees ground-truth frames. — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Image-to-video is zero-shot, with no ground-truth first frame during distillation.** "Given a text prompt and an initial image, we duplicate the image to create the first segment of frames." — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **ODE-regression initialisation.** "Directly training the causal student model using the DMD loss can be unstable due to architectural differences." Ablation (bidirectional teacher, 4 steps): without ODE init 93.4 / 60.6 / 29.4; with ODE init 94.7 / 64.4 / 30.1 (Temporal / Frame / Text). — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Remaining drift.** "we still observe quality degradation when generating videos that are extremely long." — [CausVid paper](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Later papers' view of CausVid's training input.** Self Forcing: "its training outputs (generated via DF) do not come from the distribution the model produces at inference time." — [Self Forcing](https://arxiv.org/abs/2506.08009). Causal Self Forcing measures the cost with a causal teacher: student input = noised ground truth ("CausVid-style") gives WBench overall 67.8, versus 75.7 for on-policy self-rollouts. — [Causal Self Forcing](https://arxiv.org/abs/2611.38678) [paper-quote via fetch]

### Inferences
- In CausVid the teacher never conditions on ground truth. The **student** is fed ground truth (noised, and at t=0 clean). The teacher sees 21 frames that are the student's denoisings of a real video. Each scored frame is thus "the student's own output", but anchored to a real clip. This is the closest any mainstream recipe comes to letting ground truth into the scored sample. It is anchoring on the student side, not privileged information on the teacher side.
- Because the bidirectional teacher scores all 21 frames jointly at one noise level, the teacher's correction for block k depends on the student's own blocks k+1 and later (student-generated "future"). It does not depend on ground-truth future frames.

### Gaps
- The CausVid paper's internal (non-Wan) implementation may differ from the public Wan code. The paper's own text does not confirm the diffusion-forcing ground-truth input. CausVid's `_run_generator` docstring says backward simulation "removes the need of any datasets", but the shipped config turns it off.
- No CausVid experiment measures drift for causal vs bidirectional teachers. Table 4 reports only short-clip quality.

---

## Q2. Self Forcing, Self Forcing++, Rolling Forcing, LongLive, Causal Forcing(++), APT2, MAGI-1, StreamDiT, SkyReels-V2, Matrix-Game 2.0, GameCraft, Yan, MineWorld, Vid2World and later 2026 work: teacher attention, teacher context, window vs rollout, ablations, leakage

### Takeaway
The dominant recipe since Self Forcing works as follows:
- The teacher is a **frozen bidirectional (full-attention) base model**. In the public configs it is often the larger Wan2.1-T2V-14B.
- The teacher scores **only the student's own self-rolled-out frames**, re-noised at one uniform noise level, inside a **fixed 21-latent-frame (~5 s) window** that matches the teacher's native length.
- For long rollouts (Self Forcing++, LongLive, Rolling Forcing), that window is slid or sampled over a much longer rollout. Earlier frames inside the window are the student's own frames, detached from the gradient, and the first frame of the window is re-encoded as an image latent.

No mainstream recipe feeds ground-truth frames to the DMD real score. Since mid-2026 a counter-literature argues the bidirectional teacher "leaks" the student-generated future and the full control trajectory. That line includes CMD, Causal Self Forcing, Causal Forcing, Rollout-Marginal Distillation, History Forcing, Context Forcing and WorldPlay. In their own experiments, **causal or context-matched teachers** beat bidirectional ones on long-horizon degradation and camera control.

### Cited Findings

**Teacher attention, inputs and window per work**

- **Self Forcing (Huang et al., 2025) [code-verified].**
  - `model/base.py`: `self.real_score = WanDiffusionWrapper(model_name=self.real_model_name, is_causal=False)`; generator `is_causal=True`.
  - `configs/self_forcing_dmd.yaml`: `real_name: Wan2.1-T2V-14B`, `data_path: prompts/vidprom_filtered_extended.txt` (text prompts only), `num_frame_per_block: 3`, `image_or_video_shape: [1, 21, ...]`.
  - `model/dmd.py`: the DMD timestep is drawn with `uniform_timestep=True`, and the teacher input is `noisy_latent = self.scheduler.add_noise(image_or_video ...)`, where `image_or_video` is the student's self-rollout.
  - For rollouts longer than 21 frames, `base.py` keeps the last 20 latents and re-encodes the frame before them: `pred_image_or_video_last_21 = torch.cat([image_latent, pred_image_or_video[:, -20:, ...]], dim=1)`. The first block gets no gradient: `gradient_mask[:, :self.num_frame_per_block] = False`.
  - Default `num_training_frames: 21`, so teacher window = student training rollout = 21 latents.
  - The README says the method is "data-free (**no video data is needed**)" except for the GAN variant.
  - Sources: [Self-Forcing repo](https://github.com/guandeh17/Self-Forcing), [paper](https://arxiv.org/abs/2506.08009)
- **Self Forcing paradigm comparison (Table 2, VBench Total, chunk-wise / frame-wise)** [paper-quote via fetch]:

  | Paradigm | Chunk-wise | Frame-wise |
  |---|---|---|
  | DF + DMD | 82.76 | 80.56 |
  | TF + DMD | 82.32 | 78.12 |
  | Self Forcing DMD | 84.31 | 84.26 |

  Limitation stated in the paper: "quality degradation remains observable when generating videos substantially longer than those seen during training." — [Self Forcing](https://arxiv.org/abs/2506.08009)
- **Self Forcing++ (Cui et al., Oct 2025).**
  - The teacher is a "5-second short-horizon teacher". The student rolls out "beyond the teacher's horizon with rolling KV Cache". The method is to "Uniformly sample continuous latent frames from the long video and apply DMD with backward noise initialization."
  - The model "has never been trained on real data."
  - Generation is claimed up to 4 min 15 s, "up to 20x beyond teacher's capability."
  - The limitations admit residual drift: "unoccluded objects may also gradually change due to underlying continuous value drifts."
  - Sources: [project page](https://self-forcing-plus-plus.github.io/) [paper-quote via fetch]; [arXiv 2510.02283](https://arxiv.org/abs/2510.02283)
  - The README describes the teacher as refining the student: "Bi-directional diffusion can be seen as a process of gradually restoring a degraded target. We adapt it to autoregressive generation by having a short-horizon teacher refine the student's outputs." [code-verified README] — [repo](https://github.com/justincui03/Self-Forcing-Plus-Plus)
  - The window length K "matching the teacher's training horizon" comes from alphaXiv's AI overview only [snippet only]. Code is not released ("Our code will be released soon").
- **LongLive 1.0 (NVlabs) [code-verified].**
  - `configs/longlive_train_long.yaml`: `real_name: Wan2.1-T2V-14B`, `streaming_training: true`, `streaming_chunk_size: 21`, `streaming_max_length: 240`, `streaming_min_new_frame: 18`.
  - `model/base.py`: `self.real_score = WanDiffusionWrapper(model_name=self.real_model_name, is_causal=False)`.
  - `model/streaming_training.py`: each scored chunk is `full_chunk = torch.cat([previous_frames, generated_new_frames], dim=1)`, i.e. **overlap frames from the student's own earlier rollout plus 18–21 new frames**, with 21 frames in total. Only the new frames get gradient: `gradient_mask[:, overlap_frames_to_use:overlap_frames_to_use + new_frames_to_generate, ...] = True`. The first frame is "re-encoded as an image latent".
  - Teacher window: 21 latents. Student rollout: up to 240 latents.
  - Source: [LongLive repo](https://github.com/NVlabs/LongLive)
- **LongLive 2.0 [code-verified].** The teacher is Wan2.2-TI2V-5B, and a flag makes it causal: `score_is_causal = all_causal` ("all-causal 5B mode"), default `all_causal: False`. `num_training_frames: 32`. — [LongLive2.0/model/base.py](https://github.com/NVlabs/LongLive)
- **Rolling Forcing (TencentARC).**
  - Code [code-verified]: `real_score ... is_causal=False`, config `real_name: Wan2.1-T2V-14B`, `default_config.yaml num_training_frames: 27`.
  - Paper [paper-quote via fetch]: "The DMD loss is computed on the last 21 frames"; "we sample a subset of non-overlapping windows to construct the predicted clean video"; Self Forcing and Rolling Forcing objectives are alternated "with equal probability"; the method "does not require any video data."
  - ΔDrift ablation: full model 0.01; w/o RF training 0.89; w/o SF training 1.62; w/o attention sink 4.63; w/o RF inference 5.53. Baselines: Self Forcing 1.66, CausVid 2.18, MAGI-1 2.15, SkyReels-V2 5.59.
  - The paper's text names the distilled base as Wan2.1-T2V-1.3B, while the config's teacher is 14B. The paper probably means the student base. Unresolved.
  - Sources: [repo](https://github.com/TencentARC/RollingForcing), [arXiv 2509.25161](https://arxiv.org/abs/2509.25161)
- **Causal Forcing (Zhu et al., Feb 2026).**
  - Stage 3 DMD uses the bidirectional base as teacher. Code [code-verified]: `self.real_score = WanDiffusionWrapper(model_name=self.real_model_name, is_causal=False)`, and `causal_forcing_dmd_chunkwise.yaml` sets `real_name: Wan2.1-T2V-14B`.
  - Stage 1 AR teacher: "an autoregressive diffusion model trained via teacher forcing" on "a 3K dataset synthesized by the base bidirectional model".
  - Stage 2 causal ODE conditions on "clean frames x_gt^{<i} from the real dataset."
  - DMD: "the student model condition[s] on its own generated prefix and perform[s] self-rollout".
  - Sources: [paper](https://arxiv.org/abs/2602.02214) [paper-quote via fetch], [repo](https://github.com/thu-ml/Causal-Forcing)
- **Causal Forcing++ (Zhao et al., 2026).**
  - In *causal DMD* "all models involved ..., including the teachers and the student, are autoregressive", and "the above objective must be trained under teacher forcing". The real and fake scores are conditioned on the **ground-truth prefix**, as is the student. Ground truth is shared, not privileged.
  - Finding: "the first few frames generated by causal DMD even appear sharper and better than those from causal CD", but "its quality rapidly drifts during autoregressive rollout, leading to severe exposure bias."
  - Final Stage 3 is asymmetric DMD with a bidirectional teacher and critic.
  - Source: [arXiv 2605.15141](https://arxiv.org/abs/2605.15141) [paper-quote via fetch]
- **APT2 / Seaweed autoregressive adversarial post-training (2025).**
  - No score teacher. The critic is a **causal** discriminator: "We use the same causal generator architecture as our discriminator backbone", giving "a logit for every frame".
  - It "is trained on generated segments and real videos from the dataset". In teacher-forcing mode it "always uses the KV cache from the real videos to attend to the ground-truth past frames".
  - Long training splits rollouts into "short segments, e.g. 10 seconds, for discriminator evaluation" with "an overlapping 1-second duration".
  - Teacher-forcing adversarial training failed: "The content starts to drift significantly only a few frames into the generation process"; "Student-forcing training is critical in mitigating error accumulation."
  - Initialisation is teacher-forced ("ground-truth frames from the dataset are given as past-frame inputs").
  - Source: [arXiv 2506.09350](https://arxiv.org/abs/2506.09350) [paper-quote via fetch]
- **Matrix-Game 2.0 (Skywork, 2025).**
  - DMD teacher = bidirectional (action-conditioned) foundation model. The student "samples previous frames from its own distribution rather than the ground-truth training data"; "self-forcing is a data-free training method".
  - ODE-pair init: 40k pairs, 6k steps, chunks "with independent timesteps".
  - Chunk 3 latents, local attention 6. A 9-frame KV cache produced artifacts earlier.
  - No causal-vs-bidirectional teacher ablation.
  - Source: [arXiv 2508.13009](https://arxiv.org/abs/2508.13009) [paper-quote via fetch]
- **SkyReels-V2.**
  - The DF transformer is fine-tuned from a full-sequence model: first "with bidirectional attention", then "context-causal attention".
  - Few-step distillation is DMD on "high-quality video data instead of pure noise". The teacher's identity and context are not stated.
  - Source: [arXiv 2504.13074](https://arxiv.org/abs/2504.13074) [paper-quote via fetch]
- **MAGI-1.**
  - Natively chunk-causal. Few-step via "shortcut model" self-bootstrap distillation, with no separate bidirectional teacher named.
  - Pretraining injects "up to 5% noise into clean chunks to alleviate exposure bias". The distilled model shows "Saturation artifacts progressively intensify".
  - Source: [arXiv 2505.13211](https://arxiv.org/abs/2505.13211) [paper-quote via fetch]
- **StreamDiT.** "Sampling distillation is performed in each segment of a chosen partitioning scheme", applied to its own moving-buffer model, with no bidirectional-to-causal teacher. — [arXiv 2507.03745](https://arxiv.org/abs/2507.03745) [snippet only]
- **Hunyuan-GameCraft-2.** "it's necessary to distill the foundational bidirectional model into a few-step causal generator ... scale ... Self-Forcing, to a 14B MoE image-to-video model." — [arXiv 2511.23429](https://arxiv.org/abs/2511.23429) [snippet only]
- **Physics-aware streaming WM (Zhao et al., 2026).** The teacher is "a physics-aware bidirectional teacher" (Wan2.1-14B + LoRA), distilled via DMD into a 1.3B causal student. No privileged inputs are mentioned. — [arXiv 2608.07981](https://arxiv.org/abs/2608.07981) [paper-quote via fetch]
- **SurgCast (Oct 2026).**
  - Uses a "frozen bidirectional teacher DT" and trainable bidirectional fake score, both under "the same condition c". The student sample y is re-noised "as xτ = y cos τ + η sin τ".
  - Warm start: "We first warm-start the student using teacher ODE trajectories, regressing its clean-latent estimates to the trajectory endpoint on future frames", then DMD "with self-generated rollout histories as in Self Forcing".
  - Its "Oracle" model (ground-truth future skeletons) is a separately trained *comparison model*, not a distillation teacher: FVD 107.59 predicted vs 104.44 oracle on SutureBot.
  - Source: [arXiv 2610.15645](https://arxiv.org/abs/2610.15645) [read via local pdftotext of the arXiv PDF; quotes verbatim]

**(d) Ablations: causal vs bidirectional teacher, and teacher context**
- **CausVid (Table 4).** Bidirectional teacher > causal teacher (94.7 / 64.4 / 30.1 vs 91.9 / 61.7 / 28.2). Short clips only. — [CausVid](https://arxiv.org/abs/2412.07772)
- **Context-Matched Distillation (CMD; Bandyopadhyay et al., NVIDIA, Aug 2026).**
  - Core claim: "The score for a target can therefore depend on future frames and controls" that are unavailable to the student.
  - The causal teacher is fine-tuned from the bidirectional base (Cosmos-Predict2.5-2B).
  - Results:
    - Base CMD "raises Total by 5.68 points" over bidirectional scoring (VBench-I2V).
    - Long video (SANA-WM): Base CMD +3.39 Total; Full CMD +4.04 Total vs "Bidir. teacher".
    - Camera control (ray map): rotation error 5.73 → 1.73, CamMC 0.333 → 0.142.
  - **Teacher context ablation:** Prefix Scoring conditions the teacher on the clean, cached, student-generated prefix, and that prefix had to be noised. "Clean prefixes alone (PS, t_prefix=0) scored below base CMD on Total (87.25 vs. 88.33)". The default corrupts the prefix at t_prefix=256.
  - Source: [arXiv 2608.13391](https://arxiv.org/abs/2608.13391) [paper-quote via fetch]
- **Causal Self Forcing (Ou et al., Nov 2026).**
  - "bidirectional scoring conditions each block on future frames and controls that the causal student never sees."
  - The causal Diffusion-Forcing teacher scores on-policy rollouts "under a heavily noised history context". WBench overall: CSF 75.7, bidirectional + SF 72.8 (released SolarWM-5B checkpoint, so **not a retrained, matched baseline**), Full CMD 72.3.
  - **Clean-context (TF-style) DMD with the same teacher: 68.2 vs 75.7 for high-noise context.**
  - 60 s SANA-WM ΔIQ (temporal quality degradation), simple / hard: SF 24.31 / 19.67, CMD 6.34 / 6.11, CSF 5.19 / 3.42.
  - Rotation error (simple): SF 20.64, CMD 25.21, CSF 9.88.
  - Sharpness: SF's high PSNR/SSIM "are largely a byproduct of its degradation" (blurry late frames).
  - Source: [arXiv 2611.38678](https://arxiv.org/abs/2611.38678) [paper-quote via fetch]
- **Rollout-Marginal Distillation (Gao et al., Sep 2026).**
  - Video-level DMD is problematic "Because a chunk is evaluated together with its past and future": the teacher may preserve earlier artifacts for consistency.
  - RMD's chunk teacher scores each chunk "without checking the history or future chunks" (LoRA-adapted on generated chunks).
  - 1-min Total: RMD 81.26, Self Forcing 70.94, Causal Forcing 69.88. Video-DMD-only 72.44, marginal-only 80.64.
  - The method "requires neither paired continuations for generated histories nor real long-video context."
  - Source: [arXiv 2609.37925](https://arxiv.org/abs/2609.37925) [paper-quote via fetch]
- **Context Forcing (Chen et al., ICML 2026).**
  - LongLive's setup: "The teacher's inability to see beyond its 5s window creates a student-teacher mismatch." Context Forcing replaces it with "a long-context teacher aware of the full generation history". Teacher and student run "on the same student-generated context".
  - The teacher is trained on real clips, with context sampled from 5–20 s. Error-Recycling Fine-Tuning makes the teacher robust: "we inject realistic accumulated errors into the teacher's context".
  - Removing contextual distillation: Total 82.45 → 80.36; subject consistency 94.88 → 93.20; dynamic degree 58.26 → 48.12.
  - Source: [arXiv 2602.06028](https://arxiv.org/abs/2602.06028) [paper-quote via fetch]
- **WorldPlay (Dec 2025).**
  - Teacher = bidirectional diffusion model augmented with memory. "its bidirectional nature inevitably differs from the student's causal, autoregressive process."
  - Teacher memory is aligned to the student's memory chunks. A memory-less teacher, or memory chosen at latent level, hurt the results.
  - w/o vs with Context Forcing, long-term (≥250 frames): PSNR 16.27 → 18.94, LPIPS 0.495 → 0.371, R_dist 0.611 → 0.332.
  - The fetch summary also reports that in an ablation the authors "obtain historical chunks by sampling from real videos", which they found better than self-rolled-out history. Whether that history is privileged relative to the student is unclear (see Gaps).
  - Source: [arXiv 2512.14614](https://arxiv.org/abs/2512.14614) [paper-quote via fetch]
- **History Forcing (Kuang et al., Nov 2026).**
  - Target `s_HF = s_ref + λ(s_AR+ − s_AR−)`: a bidirectional reference plus the difference of two AR teachers with and without extra history. The history is student-generated (long video) or the teacher's own fixed-camera rollout (world model), never ground truth or future.
  - λ = 1 raises subject consistency 91.84 → 92.58 but dynamic degree falls (89.72 at λ = 0.5 → 78.06 at λ = 1).
  - Source: [arXiv 2611.02782](https://arxiv.org/abs/2611.02782) [paper-quote via fetch]

**(e) Reported failures from the teacher "seeing the answer"**
- Every 2026 paper above frames the problem as **future leakage from the bidirectional teacher**: it sees the *student's own* later frames and the *full control trajectory*. None of them is about the teacher seeing ground truth.
  - CMD: "a bidirectional teacher that receives the complete camera trajectory can use future poses when scoring the current frame" — [CMD](https://arxiv.org/abs/2608.13391)
  - CSF: future frames and controls "that the causal student never sees" — [CSF](https://arxiv.org/abs/2611.38678)
  - Their quantified symptom is worse camera and rotation error and worse long-horizon degradation. These come from cross-method comparisons, not a controlled leakage experiment: CSF "reports no experiment that directly tests a bidirectional teacher seeing future frames ... and measures the resulting failure."
- **Failures from clean or ground-truth conditioning that are reported:**
  1. Teacher-forced (ground-truth prefix) causal DMD gives sharp early frames, then "rapidly drifts" — [Causal Forcing++](https://arxiv.org/abs/2605.15141)
  2. Teacher-forced adversarial training drifts "only a few frames into the generation" — [APT2](https://arxiv.org/abs/2506.09350)
  3. Clean-context teacher scoring underperforms noised-context scoring — CMD 87.25 vs 88.33; CSF 68.2 vs 75.7 — [CMD](https://arxiv.org/abs/2608.13391), [CSF](https://arxiv.org/abs/2611.38678)
  4. Noised-ground-truth student input (CausVid-style) gives 67.8 vs 75.7 on-policy — [CSF](https://arxiv.org/abs/2611.38678)

### Inferences
- **Window vs rollout.** Self Forcing and Causal Forcing: teacher window = rollout = 21 latents (~5 s at 16 fps). Self Forcing++, LongLive and Rolling Forcing keep the 21-latent teacher window but roll the student out far longer (LongLive training up to 240 latents; Self Forcing++ minutes). Inside the window, earlier frames are the student's own, detached from the gradient. The only "context" the teacher has beyond the window is a re-encoded first frame.
- **Clean context hurts the teacher.** Across CMD, CSF, Causal Forcing++ and APT2, giving the teacher (or critic) *clean* context — whether ground truth or the student's own clean prefix — consistently scores worse or drifts more than noised or on-policy context. The likely mechanism is that a clean-context teacher can "copy" from context instead of judging the chunk. This is the empirical neighbour of "seeing the answer", though no paper names it that way.

### Gaps
- Matrix-Game 2.0, Yan, MineWorld, Vid2World:
  - **Yan:** found no reliable description of its distillation teacher.
  - **MineWorld:** to my knowledge a discrete-token AR transformer with parallel decoding, not DMD distillation. Not verified in this pass.
  - **Vid2World:** to my knowledge "causalizes" a pretrained video diffusion model with diffusion-forcing fine-tuning rather than DMD distillation. Not verified in this pass.
  - **Matrix-Game 2.0:** training code is not in the cloned public repo, so the teacher call is unverified at code level.
- The Self-Forcing++ numeric window length (K) and its ablation tables could not be retrieved: the PDF was over the fetch size limit and the HTML returned 404. The page I could fetch says "5-second short-horizon teacher".
- LongLive paper text (arXiv 2509.22622) was not fetched; the claims above come from its code.
- WorldPlay: the fetched summary conflicts on whether the teacher's memory is real-video history or the student's memory chunks. Needs a direct read of Sec. "Context Forcing" and its ablation.

---

## Q3. Does any paper give the teacher ground-truth future frames, or the ground-truth clean version of the scored chunk, while the student generates without them?

### Takeaway
**After a targeted search, I found no causal/AR video or world-model distillation paper in which the DMD real score (or critic) receives ground-truth future frames beyond the chunk, or the clean ground-truth counterpart of the chunk being scored, while the student generates without them.**

The closest works are:
- **OPSD-V (Jul 2026)**: the teacher's KV cache holds **ground-truth past** context from the same training video while the student uses its own cache. The authors call this "privileged temporal context" and flag possible mismatch. It has no ablation of the choice.
- **SoPhy (Dec 2026)**: the teacher receives **ground-truth future keyframes** (K = 9 latents), but the student is a non-causal, multi-step, full-clip I2V/T2V model, and the loss is feature (token-relation) alignment, not DMD. Its K ablation is the only reported "too much answer" effect: larger K degraded results.

### Cited Findings
- **OPSD-V (Liu et al., Jul 2026).**
  - The teacher "replaces older generated cache history with the corresponding real-video context". Eq. 12 is described as real chunks x1…x(i−2), then the latest student chunk. The context is past only, with no future chunks.
  - The teacher is an EMA of the student LoRA (decay 0.9999), "evaluated at the same student-visited denoising states, but uses a cleaner AR-consistent temporal cache".
  - The authors acknowledge "the student rollout may produce a trajectory different from the real video", which can cause "semantic and temporal mismatch". They keep the latest student chunk so the teacher is not "a fully teacher-forced oracle".
  - There is no ablation of real vs generated vs no context. Results on LongLive (1-min): VBenchLong Quality 0.8138 → 0.8242, Dynamic Degree 0.5012 → 0.5890.
  - Data: 3,800 one-minute real videos.
  - Source: [arXiv 2607.08766](https://arxiv.org/abs/2607.08766) [paper-quote via fetch]
- **SoPhy (Zama et al., MBZUAI, Dec 2026).**
  - The teacher is the same Cosmos-Predict2.5-2B, LoRA-tuned for keyframe interpolation, receiving up to K ground-truth latent keyframes: "K=9 latent keyframes for the teacher". The EMA teacher is updated from the student.
  - The student sees only the first frame and/or prompt.
  - Physics-IQ: SoPhy 36.77 vs SFT 31.83. Frozen teacher 35.80. The keyframe teacher without keyframes 27.83.
  - **Larger K degraded performance**, which the authors attribute to the teacher relying too heavily on ground truth and producing less informative features.
  - The student is not autoregressive or few-step: 35 steps, CFG 7.
  - Source: [arXiv 2612.17344](https://arxiv.org/abs/2612.17344) [paper-quote via fetch]
- **Mainstream recipes use no ground truth on the teacher side:**
  - Self Forcing is "data-free" — [repo](https://github.com/guandeh17/Self-Forcing)
  - Rolling Forcing "does not require any video data" — [arXiv 2509.25161](https://arxiv.org/abs/2509.25161)
  - Self Forcing++ "has never been trained on real data" — [project](https://self-forcing-plus-plus.github.io/)
  - RMD "requires neither paired continuations for generated histories nor real long-video context" — [arXiv 2609.37925](https://arxiv.org/abs/2609.37925)
  - Matrix-Game 2.0 is "data-free" in its self-forcing stage — [arXiv 2508.13009](https://arxiv.org/abs/2508.13009)
- **Ground truth enters, symmetrically or student-side only:**
  - Causal Forcing++ causal DMD conditions teacher *and* student on the ground-truth prefix (teacher forcing) and drifts — [arXiv 2605.15141](https://arxiv.org/abs/2605.15141)
  - CausVid's student gets noised ground truth, and the teacher scores the student output — [CausVid code](https://github.com/tianweiy/CausVid/blob/main/causvid/dmd.py)
  - APT2's discriminator in teacher-forcing mode attends to "ground-truth past frames" — [arXiv 2506.09350](https://arxiv.org/abs/2506.09350)
- **The "Oracle" in SurgCast is not a teacher.** It is a separately trained comparison model given ground-truth future skeletons (a control signal, not frames). The DMD teacher sees "the same condition c" as the student. — [arXiv 2610.15645](https://arxiv.org/abs/2610.15645)
- **Outside video (snippet only, not verified):** ForeTime-VLA (robot manipulation) uses "a privileged teacher that sees sampled future frames" and a causal branch that matches it — [arXiv 2608.20735](https://arxiv.org/abs/2608.20735). OSWAM distils "from a teacher that attends to future video tokens" for one-step action generation — [arXiv 2610.35850](https://arxiv.org/abs/2610.35850).
- **The 2026 consensus runs against future-aware teachers.** CMD argues the teacher must be causal so "teacher scores cannot depend on future frames or controls" — [CMD](https://arxiv.org/abs/2608.13391); CSF agrees — [CSF](https://arxiv.org/abs/2611.38678).

### Inferences
- The idea of a teacher that sees the ground-truth future, or the clean ground-truth chunk, while scoring a causal student's rollout appears **unexplored** for few-step AR video / world-model DMD as of Dec 2026.
- The nearest empirical signals point to two risks:
  1. Privileged ground-truth context mismatches the student's diverged rollout (OPSD-V's acknowledged caveat).
  2. Too much ground truth makes the teacher signal less informative (SoPhy's K ablation; CMD/CSF finding that clean context underperforms noised context).
- With ground truth in hand, the teacher's score for a self-rollout chunk would pull toward the *specific* ground-truth continuation, not toward the conditional distribution. Under a diverged rollout this could be inconsistent with the student's own history. That is the mechanism OPSD-V names but does not measure.
- No paper reports a "leakage" failure from a teacher seeing *ground truth*. The reported "leakage" failures are all about bidirectional teachers seeing the student's own future frames or future controls.

### Gaps
- No controlled experiment anywhere compares a DMD teacher with vs without ground-truth future frames for a causal student. OPSD-V has no context ablation, and SoPhy is non-causal with a feature loss.
- ForeTime-VLA and OSWAM were seen only as search snippets. Their teacher designs and any reported failures are unverified.
- I could not rule out industrial or technical-report systems (e.g. Genie-style or proprietary world models) that use ground-truth-conditioned critics without publishing details.

---

## Q4. ODE-pair regression initialisation vs pure distribution matching for causal students, with respect to drift

### Takeaway
Every major recipe uses ODE-pair regression (or, from 2026, consistency distillation) before DMD, because pure DMD from a causal-masked init is unstable. However:
- No paper reports a *drift* metric for ODE-init vs no-init.
- The strongest result is Causal Forcing's: ODE pairs from a **bidirectional** teacher make a causal student regress to a conditional mean, giving blur and near-zero motion. ODE pairs from an **AR (causal) teacher** fix this, and the effect is large.
- Causal Forcing++ reports that AR-diffusion init without few-step regression gives "severe blur and almost no motion". Causal ODE init "suffers from scene collapse". Causal consistency distillation is best overall.

### Cited Findings
- **CausVid.** "Directly training the causal student model using the DMD loss can be unstable due to architectural differences." ODE init improves the scores to 94.7 / 64.4 / 30.1 from 93.4 / 60.6 / 29.4. Short clips, no drift metric. — [arXiv 2412.07772](https://arxiv.org/abs/2412.07772) [paper-quote via fetch]
- **Self Forcing.** "we first finetune the base model with causal attention masking on 16k ODE solution pairs sampled from the base model". No ablation. The init checkpoint is `configs/self_forcing_dmd.yaml: generator_ckpt: checkpoints/ode_init.pt` [code-verified]. — [arXiv 2506.08009](https://arxiv.org/abs/2506.08009), [repo](https://github.com/guandeh17/Self-Forcing)
- **Causal Forcing.**
  - "Distilling an AR student from a bidirectional teacher violates this condition [frame-level injectivity], preventing recovery of the teacher's flow map". The student "collapses to the conditional expectation"; "learning a conditional mean averages over frames, which manifests as blurred visual results."
  - Table 2 (after DMD), Total / Dynamic / VisionReward:
    - Chunk-wise: SF-ODE 82.00 / 24 / 3.330; Causal-ODE 84.04 / 68 / 6.326
    - Frame-wise: SF-ODE 81.83 / 2 / 1.951; Causal-ODE 83.75 / 64 / 6.204
  - No "no-init" arm and no drift metric. On length: "directly extrapolating it longer causes a training-inference gap, and leads to degradation."
  - Source: [arXiv 2602.02214](https://arxiv.org/abs/2602.02214) [paper-quote via fetch]
- **Causal Forcing++.**
  - 1-step results, Dynamic / VisionReward: AR-diffusion init 0 / 1.101; causal ODE 46 / 5.464; causal CD 66 / 5.412.
  - "AR diffusion initialization results in severe blur and almost no motion"; "causal ODE suffers from scene collapse".
  - Causal DMD as init (teacher-forced): sharp early frames, then "rapidly drifts". Even "causal CD also suffers from gradual quality decay during autoregressive rollout".
  - Source: [arXiv 2605.15141](https://arxiv.org/abs/2605.15141) [paper-quote via fetch]
- **Matrix-Game 2.0.** Uses 40k ODE pairs and 6k steps before self-forcing DMD. No ablation. — [arXiv 2508.13009](https://arxiv.org/abs/2508.13009)
- **Causal Self Forcing.** Argues a block-causal student "cannot be directly initialized from a bidirectional teacher", forcing 3–4 training stages. Its own pipeline initialises the student from the causal DF teacher's weights; CMD does the same ("The student is then initialized from the teacher's weights"). — [CSF](https://arxiv.org/abs/2611.38678), [CMD](https://arxiv.org/abs/2608.13391)
- **README FAQ.** Causal Forcing's README links an FAQ on "which is the better Initialization between AR diffusion and causal ODE distillation" [code-verified README, FAQ content not read] — [repo](https://github.com/thu-ml/Causal-Forcing)

### Inferences
- Bidirectional-teacher ODE pairs give the causal student an *averaged* (blurry, low-motion) starting point. DMD can partly but not fully recover from it (Causal Forcing's low Dynamic scores after DMD). Causal or teacher-forced pair sources fix the init but, per Causal Forcing++, can collapse or drift.
- Long-horizon drift appears to be governed mainly by the *DMD stage's* exposure: on-policy self-rollout and the teacher's context design. The init matters less. That said, no paper isolates init vs drift.

### Gaps
- No paper reports a drift or long-horizon metric that isolates ODE-pair init from pure DMD (or from consistency-distillation init) for a causal student.
- CausVid's ODE ablation and Causal Forcing's init ablation are short-clip (~5 s) evaluations only.
