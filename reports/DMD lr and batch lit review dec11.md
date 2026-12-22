# DMD learning rate, critic rate, batch and step count: literature review (Dec 11)

Scope: self-forcing / DMD distillation of causal video students, with priority on **action-conditioned world models**. Primary sources only: official configs and training scripts (pinned to the commit that was cloned), or the paper's LaTeX source from arXiv `e-print`. Every number carries a URL and a verbatim quote. Anything without both is marked **NOT VERIFIED**. Items the previous pass already verified are cited as "(prev. pass)" and not re-quoted.

Local copies of all sources: `/tmp/claude-1000/-home-ashish/6f43679e-6c3c-4f51-9d63-cbfcc43eb63e/scratchpad/lit/` (repos) and `.../lit/papers/<arxiv id>/` (LaTeX).

## 0. Bottom line

1. **Generator lr.** In the published self-forcing DMD recipes, the generator lr is 2e-6 for Wan-1.3B students at global batch 8 and at global batch 64 alike: Self Forcing, Causal Forcing, Causal Forcing++, Causal-rCM, Reward Forcing, Self Forcing++, and minWM's action-conditioned Wan2.1 recipe. Action-conditioned world models range from 1e-7 (Matrix-Game 3.0, 5B) through 1e-6 (WorldPlay) and 2e-6 (minWM Action2V) to 6e-6 (Matrix-Game 2.0, MagicWorld). The one exception is Yume-1.5 at 1e-5 (5B, batch 40, 600 iterations). Our 1e-5 sits at the top of that range. Our earlier runs gave no evidence that 1e-5 is safe, because with bf16 parameters and no fp32 masters about 72% of updates were swallowed.
2. **Fake lr and ratio.** The dominant recipe is fake lr = generator lr / 5, with 5 critic steps per generator step: 4e-7 against 2e-6. It appears in Self Forcing, Causal Forcing, Causal-rCM (ratio 6), Reward Forcing, minWM Action2V and WorldPlay (2e-7 against 1e-6). Matrix-Game 3.0 starts at /5 and then goes to 1:1. CausVid uses 1:1 and FastVideo DMD2 uses 4:1 in favour of the fake score. **No published recipe has the fake lr equal to the generator lr at 1e-5 with 5 critic steps per generator step.** Our fake lr is 25× the canonical value.
3. **Batch.** Published recipes keep the lr fixed when they change batch between 8 and 64; none scales it. The Self Forcing README treats 64 as the reference and suggests gradient accumulation on 8 GPUs to keep it. Causal Forcing's README says a smaller batch needs more steps. Our batch of 32 needs no lr change. Dropping to 8 is defensible (Self Forcing++ and FastVideo use 8), but expect to need roughly 2–4× more steps [judgement].
4. **Steps.** The papers count iterations as critic steps, with a generator update every 5th iteration. Published DMD stages run **550–1,000 iterations at batch 64**, or 110–200 generator updates. Causal Forcing warns that beyond about 1K iterations at batch 64, motion dynamics degrade. The action-conditioned world models run longer, at 2K–4K iterations (WorldPlay, Matrix-Game 2.0 and 3.0), and use **progressive rollout-length curricula** (RELIC, WorldPlay, Matrix-Game 3.0). Our stationary stage of 200 outer steps is only 40 generator updates, about one third of Self Forcing's 120.
5. **EMA.** Every Self-Forcing-family config uses decay 0.99, with the EMA created at iteration 200 and updated only on generator steps. **8-bit optimisers:** no DMD or self-forcing codebase uses one. The only use found is Yume's GAN-distillation fine-tune script (bitsandbytes `Adam8bit` over FSDP fp32 parameters).

**Recommended config (details in section 4):** stationary stage at generator 5e-6, fake 1e-6, ratio 5, batch 32, betas (0, 0.999), clip 10, 200 outer steps, EMA not used. The rolling stage drops to the canonical generator 2e-6 / fake 4e-7, runs about 1–2K outer steps with a progressive depth curriculum, and adds an EMA of 0.99 per generator update from rolling-stage start. Keep fp32 master weights. If node-hours allow, the better-evidenced alternative for the stationary stage is the canonical 2e-6 / 4e-7 run for about 600 outer steps.

---

## 1. Verified hyperparameters: DMD / self-forcing stage

"Iters" means training iterations as the paper or config counts them. In the Self-Forcing codebase and its descendants, one iteration is one critic step, and the generator steps on every `dfake_gen_update_ratio`-th iteration (see section 1.3). "G-upd" is iterations divided by the ratio, where the convention is verified.

### 1.1 Summary table

| Work (student) | Gen lr | Fake lr | Ratio | Betas | Global batch | DMD iters (G-upd) | EMA | Clip | Precision / optimiser | Rungs | Actions / extras |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Self Forcing, Wan-1.3B (prev. pass) | 2e-6 | 4e-7 | 5 | (0, 0.999) | 64 | 600 (120) | 0.99 from iter 200 | 10 | torch AdamW; FSDP bf16 compute, fp32 reduce; params loaded fp32 | 4 | T2V |
| **Causal Forcing**, Wan-1.3B chunk-wise | 2e-6 (config); paper says "Adam … 2e-6" | 4e-7 (config) | 5 | (0, 0.999) | 64 (paper) | 750 (150) | 0.99 from 200 | 10 | same codebase as Self Forcing | [1000, 750, 500, 250] warped | T2V; real = Wan-14B |
| **Causal Forcing++**, frame-wise 1/2/4-step | same as Causal Forcing | same | 5 | same | 64 | 1K (200) | same | same | same | 4/2/1 (first frame 4) | T2V; also camera-pose world model (no numbers) |
| **Causal-rCM** SF-DMD stage, Wan-1.3B | 2e-6 | 4e-7 | "student update freq. = 6" | (0, 0.999), wd 0.01 | 64 | "varies"; frame-wise 4-step stable ≈1k, 1–2-step ≈3k | NOT VERIFIED | NOT VERIFIED | AdamW, FSDP2 | max 4 | T2V; Cosmos-3 action variant (no numbers) |
| **Reward Forcing**, Wan-1.3B | 2e-6 | 4e-7 | 5 | (0, 0.999) | 64 (8 GPU × 1 × accum 8 in config; paper: 64 H200) | 600 (120) | 0.99 from 200 | (codebase default 10) | AdamW | [1000, 750, 500, 250] | T2V; reward-weighted DMD |
| Self Forcing++ (prev. pass + paper) | 2e-6 | 4e-7 | 5 | (0, 0.999) | 8 | NOT VERIFIED (no step count given) | from "200 epochs" | NOT VERIFIED | AdamW | [1000, 750, 500, 250] | long rollouts to 100 s |
| **minWM Wan2.1 Action2V** (camera-pose world model, Wan-1.3B) | 2e-6 | 4e-7 | 5 | (0, 0.999), wd 0.01 | `GBS = DP × data.batch_size`; batch_size 1; example command gives 8 GPU / sp 4 = 2 | max_steps 10,000 (config ceiling, not a reported optimum) | 0.99 from 200 | 10 (recipe default) | torch AdamW; FSDP2 bf16 params, fp32 reduce | [1000, 750, 500, 250] warped | **actions = camera pose via PRoPE; whole generator trainable** |
| **Matrix-Game 2.0** (1.8B incl. action modules) | 6e-6 | NOT VERIFIED (single "learning rate") | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | 4k DMD steps after 6k ODE steps | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | 3 (reduced from 4) | **keyboard + mouse action modules in DiT blocks** |
| **MagicWorld** (Matrix-Game-2.0-style) | 6e-6 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED (bidirectional stage: 4/GPU) | 10k DMD steps after 10k ODE | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | multi-shot rollout length 4 |
| **Matrix-Game 3.0** (Wan2.2-5B + action modules) | cold start 5e-7, then 1e-7 | cold start 1e-7, then 1e-7 | "student is updated for 5 steps per iteration", then 3 | NOT VERIFIED | NOT VERIFIED | 600 cold-start (GT past frames) + 2,400 multi-segment (k ~ U[1, 6]) | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | actions; teacher, critic and student all from base |
| **WorldPlay / HY-World 1.5** | 1e-6 | 2e-7 | "follow Self Forcing" | follow Self Forcing | 64 | 2K, progressive max length | follow Self Forcing | — | — | 4-step model released | **dual action representation; memory context** |
| **RELIC** (14B) | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED (32 H100) | 250 (5 s) + 150 (10 s) + 150 (20 s) | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | actions + camera poses; replayed backprop |
| **LingBot-World** (MoE high-noise expert) | NOT VERIFIED | NOT VERIFIED | "multiple updates of µfake for each student update" | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | few-step | **action-conditioned real and fake scores; GAN head on fake score, no R1/R2** |
| **Yume-1.5** (Wan2.2-5B) | 1e-5 ("identical hyperparameters") | not stated separately | NOT VERIFIED | Adam (betas NOT VERIFIED) | 40 | 600 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED for this stage | NOT VERIFIED | keyboard / text-controlled world model |
| Apollo World (driving) | NOT VERIFIED | NOT VERIFIED | "alternating" | — | — | — | — | — | — | 4 at inference | driving commands; real and fake from Stage I |
| Krea Realtime 14B (blog) | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | — | NOT VERIFIED (64 H100 FSDP) | NOT VERIFIED | EMA model exists | — | — | 4 | T2V |
| BlockVid / BIFE | 1e-4 → 5e-5 "for all stages" | NOT VERIFIED | — | AdamW, wd 1e-4 | NOT VERIFIED (32 H20) | NOT VERIFIED | — | — | — | 4 | T2V long tuning; anomalous and probably not the DMD lr [judgement] |
| CausVid (prev. pass) | 2e-6 | 2e-6 | — | (0.9, 0.999) | 64 | 6000 | — | — | — | — | T2V |
| LongLive init (prev. pass) | 2e-6 | 4e-7 | — | — | 64 | 700 | — | — | — | — | T2V; long LoRA tuning 1e-5 / 2e-6 |
| Rolling Forcing (prev. pass) | 1.5e-6 | 4e-7 | — | — | config 64, paper 8 | — | — | — | — | — | T2V |
| FastVideo self-forcing (prev. pass) | 2e-6 | 4e-7 | — | — | 8 | — | — | — | — | — | T2V |
| FastVideo DMD2 (prev. pass) | 2e-6 | 8e-6 | — | — | 4 | — | — | — | — | — | bidirectional |

### 1.2 Verbatim evidence (new in this pass)

**Causal Forcing** (arXiv 2602.02214; repo thu-ml/Causal-Forcing @ 4a35c2b)
- Config, [configs/causal_forcing_dmd_chunkwise.yaml](https://github.com/thu-ml/Causal-Forcing/blob/4a35c2b/configs/causal_forcing_dmd_chunkwise.yaml): `real_name: Wan2.1-T2V-14B` … `denoising_step_list: - 1000 - 750 - 500 - 250` … `lr: 2.0e-06` `lr_critic: 4.0e-07` `beta1: 0.0` `beta2: 0.999` `beta1_critic: 0.0` `beta2_critic: 0.999` `batch_size: 1` `ema_weight: 0.99` `ema_start_step: 200` `total_batch_size: 8` … `dfake_gen_update_ratio: 5` … `num_frame_per_block: 3`. Note that `total_batch_size: 8` is not read by the main trainer (it is only referenced in `long_video/trainer/ode.py`). The DMD launch command is `torchrun --nnodes=8 --nproc_per_node=8`, which with `batch_size: 1` gives 64.
- Weight decay, [configs/default_config.yaml](https://github.com/thu-ml/Causal-Forcing/blob/4a35c2b/configs/default_config.yaml): `weight_decay: 0.01`.
- Gradient clipping, [trainer/distillation.py L184–185](https://github.com/thu-ml/Causal-Forcing/blob/4a35c2b/trainer/distillation.py#L184): `self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)` / `self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)`.
- [README](https://github.com/thu-ml/Causal-Forcing/blob/4a35c2b/README.md): "**For bs64, we recommend training for no more than 1K steps; otherwise the motion dynamics may degrade. If bs is smaller (e.g., 8), more training steps is preferable.**" Also: "with ODE init, DMD can be trained very few steps (e.g., ~100), reducing the risk of dynamics degradation from long DMD training." Also: "multi-step AR diffusion init + DMD occasionally yields grid-like or waxy/greasy results."
- Paper ([arXiv 2602.02214](https://arxiv.org/abs/2602.02214), appendix): "Throughout all training stages, we use a batch size of 64 and the Adam optimizer with a learning rate of $2\times10^{-6}$, $\beta_1=0$, and $\beta_2=0.999$, while keeping all other settings identical to Self Forcing." Main text: "The resulting model initializes asymmetric DMD, trained on VidProM … for 750 steps until convergence under the same protocol as Self Forcing." The paper gives a single lr; the config separates the critic at 4e-7.

**Causal Forcing++** ([arXiv 2605.15141](https://arxiv.org/abs/2605.15141), `src/4-Experiment.tex`)
- "The numbers of training steps for the three stages are 20K, 5K, and 1K, respectively, and the batch size is 64. All other hyperparameters are kept the same as in Causal Forcing."
- Action-conditioned application (`src/3-Method.tex`): "we instantiate a chunk-wise 4-step generator based on Wan2.1-1.3B, using camera poses as the action signal … (iii) distilling this bidirectional model with Causal Forcing++ into an interactive action-conditioned world model." No separate hyperparameters are given for the action variant: NOT VERIFIED.
- AR-diffusion initialisation: "Using the multi-step AR diffusion model directly as initialization yields consistently weak performance … explicit few-step adaptation before asymmetric DMD is crucial."

**Causal-rCM** ([arXiv 2606.25473](https://arxiv.org/abs/2606.25473), `tables-exp/exp-detail.tex`, Stage 3 Wan2.1-1.3B SF-DMD column)
- "Global batch size & … & 64", "Student optimizer & … AdamW lr $=2\!\times\!10^{-6}$ $\beta=(0,0.999)$ wd $=0.01$", "Fake-score optimizer & … AdamW lr $=4\!\times\!10^{-7}$ $\beta=(0,0.999)$ wd $=0.01$", "CFG scale & … 5.0", "max rollout steps $=4$ student update freq. $=6$", "Training iterations & … varies".
- `main.tex`: "4-step frame-wise SF-DMD is more prone to camera drift … and can only be trained stably for about 1k iterations. In contrast, using 1 or 2 steps for later chunks largely suppresses this drift and allows stable training for around 3k iterations."
- Limitations: "This issue could be eliminated in action-conditioned interactive settings, where actions provide an explicit motion prior". This is the authors' speculation, not a measurement.

**minWM: action-conditioned Wan2.1 (camera / PRoPE) DMD recipe** (repo shengshu-ai/minWM @ 2a54f4d; linked from the Causal Forcing++ project)
- [configs/wan21/action2v/train/stage3_ar_dmd.py](https://github.com/shengshu-ai/minWM/blob/2a54f4d/configs/wan21/action2v/train/stage3_ar_dmd.py): `max_steps=10_000`; `optimizer=dict(lr=2e-6, betas=(0.0, 0.999), weight_decay=0.01)`, `critic_optimizer=dict(lr=4e-7, betas=(0.0, 0.999), weight_decay=0.01)`; `dfake_gen_update_ratio=5`; `guidance_scale=3.0`; `generator_ema_decay=0.99`, `generator_ema_start_step=200`; `_DENOISING_STEPS = [1000, 750, 500, 250]`; `num_frame_per_block=4`; `local_attn_size=20`; `use_prope=True`. Initialisation: "the generator starts from the promoted ODE-distill (causal ODE) checkpoint, the two score nets from the SFT (bidirectional) checkpoint."
- [README (action2v)](https://github.com/shengshu-ai/minWM/blob/2a54f4d/configs/wan21/action2v/README.md): "`total GPUs = sp_size × DP`, `GBS = DP × data.batch_size`"; the DMD command uses `training.sp_size=4` with `NPROC=8`. Also: "**The data is only used to take latent shape + prompt + camera as conditioning**, the clean latent does not enter the loss directly (self rollout, no real-video supervision)."
- Clipping: [minwm/engine/recipe_base.py L144](https://github.com/shengshu-ai/minWM/blob/2a54f4d/minwm/engine/recipe_base.py#L144) `max_grad_norm: float = 10.0`. Precision: [minwm/distributed/fsdp.py L33–34](https://github.com/shengshu-ai/minWM/blob/2a54f4d/minwm/distributed/fsdp.py#L33) `param_dtype … = torch.bfloat16, reduce_dtype … = torch.float32`. Optimiser: `_DEFAULT_OPTIMIZER = "torch.optim:AdamW"` over `[p for p in module.parameters() if p.requires_grad]`.
- Are the action parameters trained during DMD? The PRoPE branch has trainable `self.prope_o = nn.Linear(dim, dim)` ([blocks.py L150](https://github.com/shengshu-ai/minWM/blob/2a54f4d/minwm/modeling/wan21/blocks.py#L150)). The generator is built trainable, and the optimiser takes every parameter with `requires_grad`. So yes, they train with the whole student. This is a reading of the code; no sentence in the paper states it.

**Reward Forcing** ([arXiv 2512.04678](https://arxiv.org/abs/2512.04678); repo JaydenLyh/Reward-Forcing @ 4317f5a)
- Paper (`sec/5_experiments.tex`): "Training runs for 600 steps on 64 H200 GPUs with a total batch size of 64 (\~ 3 hours). The AdamW optimizer is adopted with learning rates of $2.0 \times 10^{-6}$ for the generator $G_{\theta}$ and $4.0 \times 10^{-7}$ for the fake score $s_{\text{fake}}$, updating the generator every 5 steps".
- [configs/reward_forcing.yaml](https://github.com/JaydenLyh/Reward-Forcing/blob/4317f5a/configs/reward_forcing.yaml): `lr: 2.0e-06` `lr_critic: 4.0e-07` `beta1: 0.0` … `ema_weight: 0.99` `ema_start_step: 200` `gradient_accumulation_steps: 8` … `dfake_gen_update_ratio: 5` … `full_training_steps: 601`.

**Self Forcing++** ([arXiv 2510.02283](https://arxiv.org/abs/2510.02283)): "Self-Forcing++ is trained with a training batch size of 8. … generator learning rate of $2e^{-6}$ and critic learning rate of $4e^{-7}$. The generator and critic update ratio is 5. AdamW optimizer is used for both generator and critic both with $\beta_1=0$ and $\beta_2=0.999$. … The model is updated with EMA starting at 200 epochs. We have also inspected the version without EMA which can also generate long high quality videos but the EMA version performs better." No DMD step count or precision is stated: NOT VERIFIED.

**Matrix-Game 2.0** ([arXiv 2508.13009](https://arxiv.org/abs/2508.13009), `sec/experiments.tex`)
- "After that, action modules are added into each DiT block, leading to the total model size as 1.8B. We train the foundation model for 120k steps with learning rate=2e-5, batch size=256."
- "For distillation, we firstly collect 40k ODE pairs and fine-tune the causal student model for 6k steps, with subsequent 4k training steps via DMD-based Self-Forcing. The learning rate is 6e-6. The chunk size of latent frames and attention local size are set as 3 and 6, respectively. Additionally, self-forcing is a data-free training method, allowing for manual design of the action sequence distribution, which can align better for input actions from users rather than random action sequences produced by automatic scripts."
- `sec/self_forcing.tex`: "The student generator takes corresponding actions as input". Also: "reduce the denoising steps from 4 to 3 in the distillation process."
- Whether the action modules are frozen or trained in DMD, the batch, the fake lr and the ratio are all **NOT VERIFIED**. The public repo ([SkyworkAI/Matrix-Game @ 51913b2](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2/Matrix-Game-2)) ships inference code only.

**MagicWorld** ([arXiv 2511.18886](https://arxiv.org/abs/2511.18886)): "For distillation training, we first collect 40k ODE pairs and fine-tune the causal student model for 10k steps. This is followed by an additional 10k steps of DMD-based training. The learning rate is set to 6$\times$10$^{-6}$. The multi-shot DMD rollout length is 4. The chunk size of latent frames, the local attention window size, and the sink size are set to 3, 9, and 3, respectively."

**Matrix-Game 3.0** ([arXiv 2604.08995](https://arxiv.org/abs/2604.08995), `sec/5.experiments.tex`): "For distillation, the models (teacher, critic, and student) are all directly initialized from the memory-augmented base model. To prevent the few-step student from collapsing during multi-segment inference at first, we employ a cold-start stage under a single-segment inference setting, where ground truth clips are used as the past frames. In this stage, the learning rates of the student and critic model are set to $5 \times 10^{-7}$ and $1 \times 10^{-7}$, respectively. And the student is updated for 5 steps per iteration. The cold-start stage spans the first 600 training steps. Subsequently, we switch to a multi-segment inference setting … The number of segments $k$ under this setting is randomly sampled from 1 to 6 in each iteration. During this stage, both the student and critic use a learning rate of $1 \times 10^{-7}$, and the student is updated for 3 steps per iteration. This stage is trained for 2,400 steps in total." The base is Wan2.2-TI2V-5B: "with action modules integrated into the first 15 DiT blocks". The phrase "student is updated for 5 steps per iteration" is ambiguous; it probably means the 1-in-5 ratio, but this is NOT VERIFIED.

**WorldPlay / HY-World 1.5** ([arXiv 2512.14614](https://arxiv.org/abs/2512.14614), `sec/X_suppl.tex`)
- Stage 1: "the model is trained on 61 frames (4 chunks) using the Adam optimizer with a learning rate of $1e-5$ and a batch size of 64."
- Stage 3, the distillation: "To stabilize the distillation process, we employ a progressive training strategy that gradually increases the maximum length of the generated latents. For the student model, the learning rate is set to $1e-6$, while for the bidirectional model, which is used to compute the fake score, the learning rate is set to $2e-7$. The models are trained for 2K iteration with a batch size of 64. All other hyperparameters follow~\cite{huang2025self}."
- Stage 2: "both the bidirectional and AR models are trained on sequences of up to 160 latents (637 frames)."

**RELIC** ([arXiv 2512.04040](https://arxiv.org/abs/2512.04040), `sections/6_experiments.tex`): "During distillation, we progressively increase the rollout length to keep training stable and facilitate convergence. Specifically, we first roll out 5-second sequences for 250 training iterations using the intermediate 5-second teacher, then extend the rollout to 10 seconds with the 10-second teacher for another 150 iterations, and finally increase the horizon to 20 seconds with the 20-second teacher for the last 150 iterations. … Our final model is trained on 32 H100 GPUs". lr, batch and ratio: NOT VERIFIED.

**LingBot-World** (paper PDF in repo [Robbyant/lingbot-world](https://github.com/Robbyant/lingbot-world/blob/main/LingBot_World_paper.pdf), §3.4.2)
- "We use the middle-trained MoE teacher model as our real score function and initialize the fake score model using the same MoE teacher".
- "Following [86], we adopt a two-time-scale update rule: perform multiple updates of µϕfake for each student update".
- "we backpropagate gradients only through the most recent K generation steps while maintaining the full context for forward computation".
- "we attach a classification head D(·) to the fake score network in DMD. … the adversarial loss is used only to update the discriminator head D, while the fake score network µfake is updated solely with the DMD loss. In addition, we do not apply regularization terms such as R1 or R2 [47], as the DMD objective is sufficiently stable in our setting."
- No lr, batch or step numbers are given: NOT VERIFIED.

**Yume-1.5** ([arXiv 2512.22096](https://arxiv.org/abs/2512.22096)): "We utilized the Wan2.2-5B … as the pre-trained model." Also: "We first conducted foundation model training with the following configuration: video resolution of 704$\times$1280, frame rate of 16 FPS, batch size of 40, and the Adam optimizer with a learning rate of 1e-5. … Subsequently, we conducted Self-Forcing with TSCM training under identical hyperparameters, except the number of iterations was reduced to 600." The method section has fake and real models with a "distribution matching gradient". It does not say whether the fake score had its own lr: NOT VERIFIED.

**Apollo World** (driving; [arXiv 2611.36445](https://arxiv.org/abs/2611.36445)): "A frozen real-score model (the teacher) and a trainable fake-score model (the critic), both initialized from Stage I … The fake-score model is updated by flow matching on detached rollouts to track the current generator, alternating with the generator updates." Also: "with gradients kept at a randomly selected denoising step." The DMD target is normalised by `mean|z̃ − ẑ_real|`. No lr or batch is given: NOT VERIFIED.

**Krea Realtime 14B** ([blog](https://www.krea.ai/blog/krea-realtime-14b); the [repo](https://github.com/krea-ai/realtime-video/tree/acf4b7b) is inference only): "We pretrain the model for 3k steps using 128 H100 GPUs" (causal ODE stage). Also: "4x 14B models (a real score model, a critic score model, a student model, and an exponential moving average model)" and "even using FSDP (ZeRO-3) sharding across 64 H100 GPUs." DMD lr, ratio, batch and steps: NOT VERIFIED.

**BlockVid / BIFE** ([arXiv 2511.22973](https://arxiv.org/abs/2511.22973)): "We employ AdamW and stepwise decay schedule for all stages of training. The initial learning rate is $1 \times 10^{-4}$, then reduced to $5 \times 10^{-5}$, with the weight decay set to $1 \times 10^{-4}$." Also: "The full training process takes approximately 30 hours on 32 NVIDIA H20 GPUs". 1e-4 is 50× every other DMD generator lr. Whether this applies to full-parameter DMD or only to their Block Forcing tuning is NOT VERIFIED; I treat it as an outlier [judgement].

**Checked and not applicable (no DMD self-forcing hyperparameters):**
- Deep Forcing ([2512.05081](https://arxiv.org/abs/2512.05081), "Training-Free") and Infinity-RoPE ([2511.20649](https://arxiv.org/abs/2511.20649), "training-free"): no training.
- StreamDiT ([2507.03745](https://arxiv.org/abs/2507.03745)): multistep distillation, not DMD; "64 NVIDIA H100 GPUs for 10K iterations".
- Hunyuan-GameCraft ([2506.17201](https://arxiv.org/abs/2506.17201)): "we adopt the Phased Consistency Model (PCM)".
- Yume v1 ([2507.17744](https://arxiv.org/abs/2507.17744)): adversarial distillation to 14 steps.
- LIVE ([2602.03747](https://arxiv.org/abs/2602.03747)): its own objective, 774M model, lr 4e-5, batch 64.
- Not investigated (time): MAGI-1, InfinityStar, GameFactory, Genie-Envisioner, AAPT action variant (the GAN report covers AAPT). "Infinite Forcing" does not exist under that name.

### 1.3 How "iterations" are counted (matters for comparing to our 200 steps)

Self Forcing, [trainer/distillation.py @ 33593df L315–327](https://github.com/guandeh17/Self-Forcing/blob/33593df/trainer/distillation.py#L315): `TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0` … `if TRAIN_GENERATOR: … self.generator_optimizer.step()` / `if self.generator_ema is not None: self.generator_ema.update(self.model.generator)` … `self.critic_optimizer.step()` … `self.step += 1`. So **600 iterations = 600 critic steps = 120 generator steps**. The EMA (0.99) is created at iteration 200 and updated **only on generator steps**, so 80 EMA updates happen in a 600-iteration run.

The Self Forcing README says: "Our training run uses 600 iterations … using 64 H100 GPUs. By implementing gradient accumulation, it should be possible to reproduce the results in less than 16 hours using 8 H100 GPUs." To reproduce on fewer GPUs, the authors keep batch 64 through accumulation rather than shrinking it.

Our "outer step" follows the same convention: per the Dec GAN report, the generator updates every 5th outer step, so 200 outer steps = 40 G updates.

### 1.4 Precision and 8-bit optimisers

- No DMD or self-forcing codebase uses an 8-bit optimiser. I grepped `Adam8bit|AdamW8bit|bnb.optim|PagedAdam` across Self-Forcing, Causal-Forcing, LongLive, RollingForcing, CausVid, DMD2, minWM, Reward-Forcing, FastVideo and LightX2V and found 0 files. Reward-Forcing lists `bitsandbytes` in requirements.txt but never imports an 8-bit optimiser.
- The only 8-bit use is Yume's fine-tune / adversarial-distillation script, [fastvideo/distill_model.py @ 111c3fa L598](https://github.com/stdstu12/YUME/blob/111c3fa/fastvideo/distill_model.py#L598): `optimizer = bnb.optim.Adam8bit(params_to_optimize, lr=args.learning_rate, betas=(0.9, 0.999), …)`. Its discriminator uses `bnb.optim.Adam8bit(… betas=(0, 0.999) …)`, and [scripts/finetune/finetune.sh](https://github.com/stdstu12/YUME/blob/111c3fa/scripts/finetune/finetune.sh) sets `--learning_rate=1e-5 --discriminator_learning_rate=1e-5 --mixed_precision="bf16"` with 8 GPUs × `--train_batch_size=1`. The FSDP utility notes "we use float32 for fsdp but autocast during training", which means fp32 parameters with 8-bit optimiser state. That matches our post-fix setup.
- Self Forcing family masters: `MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32 …)` ([utils/distributed.py L25–30](https://github.com/guandeh17/Self-Forcing/blob/33593df/utils/distributed.py#L25)), with models loaded by `WanModel.from_pretrained(...)` and no dtype argument, and the optimiser is `torch.optim.AdamW`. So the sharded parameters and AdamW state are fp32 and compute is bf16 [inference from code: FSDP1 keeps flat parameters in the loaded dtype]. minWM is the same in FSDP2 form.

---

## 2. What the evidence says about each question

### (a) Generator lr
- **Evidence:** 2e-6 is the mode for 1.3B causal students, in T2V and in the one fully open action-conditioned recipe (minWM Action2V). The action-conditioned spread runs from 1e-7 (Matrix-Game 3.0, 5B, after cold start) and 1e-6 (WorldPlay) through 2e-6 (minWM) to 6e-6 (Matrix-Game 2.0 1.8B, MagicWorld). The only DMD-family generator lr ≥ 1e-5 is Yume-1.5 (5B, Adam, batch 40, 600 iterations, fake lr not stated); BlockVid is an unclear outlier.
- **Our 1e-5** is 5× the mode and 1.7× the highest well-specified action-conditioned value. Our earlier runs used bf16 parameters with 8-bit AdamW and no fp32 masters, and about 72% of weights received no update. **None of those runs tested 1e-5 for real.**

### (b) Fake lr and ratio
- **Evidence:** fake lr = gen lr / 5 with ratio 5 appears in Self Forcing, Causal Forcing, Reward Forcing, Self Forcing++, minWM Action2V and WorldPlay. Causal-rCM uses the same lrs with ratio 6. Matrix-Game 3.0 goes from /5 to 1:1 at 1e-7. CausVid is 1:1 at 2e-6. FastVideo DMD2 has fake = 4× gen (8e-6 against 2e-6).
- **Our fake 1e-5 at ratio 5** gives 5 updates at 1e-5 per generator step. That is 25× the canonical fake lr and 2.5× the largest found (FastVideo's 8e-6, which comes from a bidirectional DMD2 recipe at batch 4). Like the generator, it was never really tested.
- **Judgement:** with the fake initialised from the teacher, a high fake lr lets it chase rollout noise. The "real − fake" direction then comes from a critic that has over-fit the last few batches. The /5 rule exists to keep the fake slow and smooth relative to the student.

### (c) Global batch
- **Evidence:** the same 2e-6 / 4e-7 is used at batch 64 (Self Forcing, Causal Forcing, Causal-rCM, Reward Forcing, WorldPlay, LongLive) and at batch 8 (Self Forcing++, FastVideo SF). Rolling Forcing's config says 64 and its paper says 8. Nobody rescales lr with batch in this family. Self Forcing's README keeps 64 through gradient accumulation on 8 GPUs. Causal Forcing's README says a smaller batch needs more steps, and a larger batch fewer steps before dynamics degrade.
- **Judgement on scaling:** the DMD gradient is normalised per sample by `mean|x − x_real|`, and Adam normalises by √v. So the size of each update is set by the lr, and batch mostly sets gradient noise. Under Adam's square-root heuristic, the lr matching 2e-6 at batch 64 would be 1.4e-6 at 32 and 0.7e-6 at 8. Under the linear rule it would be 1e-6 and 2.5e-7. No video DMD paper follows either rule, so **batch 32 needs no lr change.**
- **Should we drop to 8?** It is defensible (Self Forcing++, FastVideo). But it gives 4× the gradient variance with β1 = 0, so there is no momentum to average it out, and our extra stochastic losses (GAN, action-critic, CARN) add variance on top [judgement]. Expect roughly 2–4× more generator updates for the same progress, which Causal Forcing's README supports qualitatively. With a fixed 200-step stationary budget, batch 8 would leave the stage under-trained. Keep 32 for the stationary stage. Batch 8 is a reasonable choice for the rolling stage if nodes are scarce, with the same lr and more steps.

### (d) Steps
- **Evidence (T2V, batch 64):**

  | Work | Iterations | Generator updates | Note |
  |---|---|---|---|
  | Self Forcing | 600 | 120 | |
  | Reward Forcing | 600 | 120 | |
  | LongLive init | 700 | 140 | |
  | Causal Forcing | 750 | 150 | |
  | Causal Forcing++ | 1K | 200 | |
  | Causal-rCM | — | — | about 1k stable for 4-step frame-wise, about 3k for 1–2-step |

  Causal Forcing's README: "no more than 1K steps" at batch 64.
- **Evidence (action / world models):**

  | Work | DMD iterations | Note |
  |---|---|---|
  | RELIC | 550 | progressive 5 → 10 → 20 s |
  | WorldPlay | 2K | progressive length, batch 64 |
  | Matrix-Game 3.0 | 600 cold start (GT context) + 2,400 multi-segment | k ~ U[1, 6] |
  | Matrix-Game 2.0 | 4K | |
  | MagicWorld | 10K | |
  | minWM Action2V | ceiling 10K | |

  **Matrix-Game 3.0's two stages map directly onto our stationary → rolling plan**, and it *lowers* the lr when it moves to self-generated multi-segment context.
- **Our stationary stage** of 200 outer steps is 40 G updates. Cumulative generator lr × updates:

  | Run | Cumulative lr × G-updates |
  |---|---|
  | Self Forcing | 2.4e-4 |
  | Causal Forcing | 3.0e-4 |
  | WorldPlay | 4e-4, if it counts like Self Forcing |
  | Ours at 1e-5 | 4e-4, in 5× larger steps |
  | Ours at 2e-6 | 8e-5, about one third of Self Forcing |
  | Ours at 6e-6 | 2.4e-4, equal to Self Forcing |

  [arithmetic; a crude proxy, judgement]

### (e) EMA
- **Evidence:** decay 0.99 from iteration 200 in Self Forcing, Causal Forcing, Reward Forcing, Self Forcing++ ("EMA version performs better") and minWM Action2V. It is updated only on generator steps.
- **Judgement:** inside a 200-outer-step stationary stage, an EMA starting at 200 never exists. Starting it earlier is pointless: 0.99²⁰ ≈ 0.82, so the EMA would mostly be the snapshot. Evaluate raw stationary weights. Create the EMA at cumulative outer step 200, which is the start of the rolling stage and exactly the Self Forcing convention when counted cumulatively.

### (f) Action-conditioned / world-model specifics
- **Actions are trained, not frozen.** The minWM Action2V code trains the full student, including the PRoPE `prope_o` projection. Matrix-Game 2.0 says "The student generator takes corresponding actions as input" in ODE initialisation, but it never says whether the action modules are frozen in DMD (NOT VERIFIED). LingBot conditions both real and fake scores on actions. **No source found freezes the action modules during DMD.** Our trainable action projections are in line with this.
- **The fake score is initialised from the teacher** in LingBot, Matrix-Game 3.0 (teacher, critic and student all from base), minWM (fake from SFT = teacher), Apollo World and Self Forcing. We match this.
- **Lower lr in the action-conditioned works:** Matrix-Game 3.0 at 5e-7 → 1e-7 for 5B, and WorldPlay at 1e-6 / 2e-7. Matrix-Game 2.0 / MagicWorld at 6e-6 is the high end. Action-conditioned distillation does not call for a higher lr than T2V [evidence; why is judgement].
- **Progressive rollout-length curricula** are near-universal in long-horizon world-model DMD: RELIC 5 → 10 → 20 s, WorldPlay "gradually increases the maximum length", and Matrix-Game 3.0's cold start followed by k ~ U[1, 6] segments. Our random-depth rolling stage up to 160 chunks should start shallow and grow.
- **Action distribution in self-forcing is a design choice.** Matrix-Game 2.0: "self-forcing is a data-free training method, allowing for manual design of the action sequence distribution". GameCraft balanced directions during base training ("stratified sampling … to balance directional representation"). Both support our direction-balanced sampler. Neither measures its effect on DMD.
- **A GAN on top of DMD for world models:** LingBot uses an APT-style head on the fake score with **no R1/R2** and says DMD alone left a quality gap. This is relevant to the separate GAN report.
- **Initialisation caveat.** Causal Forcing and Causal Forcing++ find that DMD from a *multi-step* AR-diffusion initialisation is weak ("grid-like or waxy/greasy") and that a few-step initialisation (causal ODE or CD) matters. If v14e is not already few-step, this is a bigger risk than any lr choice. Matrix-Game 2.0, MagicWorld, minWM and Krea all run an ODE or CD stage before DMD.

### (g) 8-bit optimisers
See section 1.4. **No DMD or self-forcing recipe uses one.** The only one found (Yume) runs bnb `Adam8bit` over fp32 FSDP parameters, which is our post-fix configuration. Our use of 8-bit AdamW with fp32 masters has no direct DMD precedent, but no evidence against it either. The bug that mattered was bf16 masters, now fixed.

---

## 3. How our setup differs, and what each difference implies

| Our setting | Literature | Implication | Basis |
|---|---|---|---|
| Gen lr 1e-5, fp32 masters (newly effective) | 2e-6 mode; ≤6e-6 action-conditioned except Yume-1.5 | Lower it; prior "stable at 1e-5" runs do not count | evidence + bug history |
| Fake lr 1e-5 × 5 updates | 4e-7 (/5) mode; max 8e-6 | Lower to about gen/5 | evidence |
| Batch 32 | 8–64, lr not rescaled | No lr change; 32 is fine | evidence |
| Stationary 200 outer = 40 G-updates | 110–200 G-updates (T2V); 600-iteration cold start (MG3.0) | Short; either raise lr moderately or add steps | evidence + arithmetic |
| Rolling to 160 chunks, random depth | Progressive length curricula; MG3.0 lowers lr in the multi-segment stage | Curriculum on max depth; lower lr in rolling | evidence |
| 4 rungs {1000, 625, 357, 208} | [1000, 750, 500, 250] warped with shift 5 (≈ t = 1, 0.9375, 0.8333, 0.625); MG2.0 uses 3 | Equivalent family; no change | evidence (Causal Forcing paper lists the warped values) |
| Teacher = causal, clean context, action-conditioned | Mostly bidirectional teachers (Causal Forcing FAQ: "bidirectional diffusion models are typically stronger"); LingBot and MG3.0 use their own world-model teachers | No recipe change; teacher quality caps the student | evidence + judgement |
| Extra losses (action critic 3.0 / 1.0, pixel GAN 0.3, CARN) | DMD-only, or DMD + GAN head (LingBot, DMD2) | More gradient sources mean more variance; another reason not to push the lr | judgement |
| 8-bit AdamW, fp32 masters | fp32 AdamW everywhere; 8-bit only in Yume (fp32 params) | Fine; keep fp32 masters | evidence (absence) |
| EMA: unspecified for stationary | 0.99 from iteration 200, G-step updates | EMA from rolling start | evidence + judgement |

---

## 4. Recommended config

| Item | Stationary stage (fixed real context) | Rolling stage (self-rollout) | Evidence vs judgement |
|---|---|---|---|
| Gen lr | **5e-6** (or 2e-6 if extended to about 600 outer steps) | **2e-6** | 2e-6 = literature mode (evidence). 5e-6 for the 40-G-update stage is judgement, bounded by MG2.0 / MagicWorld 6e-6 (evidence) and chosen to bring cumulative lr × updates near Self Forcing's (arithmetic). |
| Fake lr | **1e-6** (gen / 5) | **4e-7** (gen / 5) | /5 rule (evidence); scaling it with gen lr in the stationary stage is judgement |
| Ratio | 5 | 5 | evidence |
| Betas, wd | (0, 0.999), 0.01 | same | evidence |
| Clip | 10 (gen and fake) | 10 | evidence |
| Global batch | 32 (1 window per GPU) | 32; 8 acceptable if nodes are scarce, same lr, ~2–4× more steps | evidence (8–64 without lr rescale) + judgement on step multiplier |
| Steps | 200 outer (protocol); 600 outer if the budget allows (Self Forcing / Reward Forcing scale) | ~1–2K outer, stop on plateau or dynamics loss (Causal Forcing: ≤1K at bs 64; MG3.0 2.4K; WorldPlay 2K) | evidence ranges; choice is judgement |
| Rollout depth | — | Progressive max depth (e.g. 7 → 20 → 40 → 80 → 160 chunks over the stage), random depth ≤ current max | curricula are evidence (RELIC, WorldPlay, MG3.0); schedule is judgement |
| EMA | none; evaluate raw weights | 0.99 per G-update, created at rolling start (cumulative outer step 200) | evidence (0.99 @ 200) + judgement (placement) |
| Precision / optimiser | bnb 8-bit AdamW, **fp32 masters** (keep the fix) | same | no counter-evidence; 8-bit has no DMD precedent |
| Action projections | trainable, same optimiser | trainable | evidence (minWM trains all; none freeze) |
| Fake init | from teacher | carry over | evidence |

**Checks before committing node time** (judgement): (i) Confirm whether v14e is a few-step model. If it is a multi-step AR model, the Causal Forcing++ results suggest a short causal CD or ODE stage would help more than any lr change. (ii) In the first stationary run, log the per-parameter update ratio |Δθ|/|θ| for the generator, the fake score and the action projections. With fp32 masters the nominal lr is now real, so this ratio is the direct check that 5e-6 is not over-stepping, and that the action projections move at all. (iii) If the 5e-6 stationary stage shows motion-dynamics loss or texture "waxiness", fall back to 2e-6 / 4e-7 and extend the stage.

**What is evidence and what is judgement:**

*Evidence:* every lr, ratio, batch, step and EMA value in section 1 with a quote, plus the absence of 8-bit optimisers and of frozen action modules.

*Judgement:*
- the choice of 5e-6 / 1e-6 for the short stationary stage;
- the √-batch argument;
- the 2–4× step multiplier for batch 8;
- the depth-curriculum schedule;
- EMA placement;
- the claim that extra losses add variance;
- the reading of MG3.0's "updated for 5 steps per iteration" as a ratio.
