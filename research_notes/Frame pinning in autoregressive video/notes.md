# Raw notes: frame pinning / attention sinks in AR video diffusion (2026-12-14)

Legend: VERIFIED = quoted from paper text (arXiv HTML, latest version) or read in official code. UNVERIFIED = not found / not stated / my inference.
Sources were fetched with curl from arxiv.org/html/<id> (Self-Forcing++ from the PDF via pdftotext). Code: shallow clones.
- guandeh17/Self-Forcing @ 33593df (2025-09-11)
- NVlabs/LongLive @ f17d764 (2026-12-09), subfolders LongLive1.0, LongLive2.0
- TencentARC/RollingForcing @ a1477d0 (2025-10-31)

---------------------------------------------------------------------
## StreamingLLM (Xiao et al., arXiv 2309.17453)
- Sec 1: "StreamingLLM simply keeps the attention sink tokens' KV (with just 4 initial tokens sufficing) together with the sliding window's KV". VERIFIED
- Sec 3.2 (positions): "StreamingLLM focuses on positions within the cache rather than those in the original text ... if the current cache has tokens [0, 1, 2, 3, 6, 7, 8] and is in the process of decoding the 9th token, the positions assigned are [0, 1, 2, 3, 4, 5, 6, 7]". So sinks are re-indexed so they sit next to the window. VERIFIED
- Sec 1 / 3.3: "an extra learnable token at the beginning of all training samples can serve as a designated attention sink" -> a sink trained in from the start needs only 1 token. VERIFIED
- Table 1 caption: replacing the 4 initial tokens with "\n" tokens gives comparable perplexity -> the sink works by position and attention normalisation, not by content (LLM case). VERIFIED

## Self-Forcing (Huang et al., arXiv 2506.08009v2)
- Sec 3.4: rolling KV cache, "Inspired by research in large language models Xiao et al. (2024)". VERIFIED
- Sec 3.4: "the first latent frame has different statistical properties than other frames: it only encodes the first image without performing temporal compression. The model, having always seen the first frame as the image latent during training, fails to generalize when the image latent is no longer visible in the rolling KV cache scenario." VERIFIED
- Fix: "during training, we restrict the attention window so the model cannot attend to the first chunk when denoising the final chunk, thereby simulating the conditions encountered during long video generation." So Self-Forcing trains *against* a pinned first chunk, not with one. VERIFIED
- App. B: naive baseline "trained such that every chunk always attends to the first chunk ... exhibits visual artifacts when extrapolating videos beyond the training context length" (qualitative only, Fig 7). VERIFIED
- Code: wan/modules/causal_model.py has `sink_size=0` default; docstring "we keep the first `sink_size` frames unchanged when rolling the KV cache". Keys are roped with `causal_rope_apply(..., start_frame=current_start_frame)` *before* being written to the cache -> sink keys keep their original absolute temporal positions. `max_attention_size = local_attn_size * 1560`, so sink counts inside the local window budget. Released configs set no sink / local_attn_size (global attention). VERIFIED (code)
- Location in code of the training-time "cannot attend to first chunk" restriction: not found by grep. UNVERIFIED (code).

## Self-Forcing++ (Cui et al., arXiv 2510.02283; PDF)
- Sec 3.2: student rolls out N >> T frames; "We then uniformly sample a contiguous window of length T from the generated sequence, and compute the distributional discrepancy between the student and teacher models within this window." Teacher sees only that window. VERIFIED
- Sec 3.2: Self-Forcing's mismatch "is partially mitigated by masking the first latent frame"; SF++ uses "a rolling KV cache during both training and inference ... requiring neither the recomputation of overlapping frames nor latent frame masking." VERIFIED
- Sec 7: "Unlike LongLive, however, our simplified design avoids reliance on attention sink frames to counter error accumulation, which was shown to be a key design of LongLive." VERIFIED
- Note: LoL (2601.16914) Table 1 evaluates "LongLive and Self-Forcing++ with attention sink frames" -> SF++ checkpoints were run with sinks there (at inference). Whether the SF++ release uses a sink by default: UNVERIFIED.

## LongLive (Yang et al., arXiv 2509.22622)
- Sec 3.3 "Frame Sink": "Prior work reported that attention-sink tokens alone do not prevent long-rollout collapse in video models (Huang et al., 2025). In contrast, we empirically find that attention sinks become effective once long-rollout collapse is addressed via streaming long tuning." VERIFIED
- "we fix the first frame chunk of the video as global sink tokens; these tokens are permanently retained in the KV cache and concatenated to every attention block's keys and values". VERIFIED
- Training: "We also maintain S sink tokens (the first two frames) that are never evicted" (Sec 3.3) vs App.: "the chunk size is 3 latent frames, the local attention window is 9 frames, and the first chunk (3 latent frames) serves as the sink". Internal inconsistency (2 vs 3); configs say sink_size: 3, local_attn_size: 12 (=9 local + 3 sink) in longlive_train_init.yaml, longlive_train_long.yaml and all inference configs. VERIFIED (code)
- "We integrate short-window attention and the frame sink into streaming tuning to align train-test behavior" and "The sinks stabilize identity and scene semantics, allowing us to train with the same shortened window used at inference." -> sink used IN TRAINING (both DMD init and streaming long tuning). VERIFIED
- Sec 4.5 ablation (10 s videos, VBench-Long background/subject consistency, Fig 7): "the 9-local + 3-sink setting achieves consistency close to a 21-frame window"; Fig 5 caption: Window 21 vs Window 12 vs "Window 9 + Sink 3". Numbers are only in the figure. VERIFIED (claim), numbers not extracted.
- Efficiency: "reducing end-to-end compute time by 28% and peak memory by 17%". VERIFIED
- RoPE (LongLive1.0/wan/modules/causal_model.py): keys roped at absolute `start_frame=current_start_frame` then cached -> sink keeps absolute position 0..2. VERIFIED (code). An inference-only variant `causal_model_infinity.py` (enabled by `use_infinite_attention: true` in configs/longlive_inference_infinity.yaml) stores UN-ROPED K and applies `block_relativistic_rope` with `cache_relative_indices = torch.arange(0, num_cache_frames)` -> sink + window re-indexed contiguously from 0. VERIFIED (code)
- Teacher context (LongLive1.0/model/streaming_training.py): DMD gets `full_chunk = cat([previous_frames, generated_new_frames])`, `frames_to_save = full_chunk[:, -self.chunk_size:]` ("save the last 21 frames"), then `_process_first_frame_encoding` decodes and re-encodes the window's first frame as an image latent; `gradient_mask` only on new frames. `_compute_kl_grad` calls `self.real_score(noisy_image_or_video=..., conditional_dict=..., timestep=...)` with no KV/context. => teacher (Wan2.1-T2V-14B) sees only the trailing 21-latent window, NOT the sink frames (once the rollout is longer than 21 latents). VERIFIED (code)
- LongLive 2.0 (same repo, LongLive2.0/configs): train_dmd.yaml and train_i2v_dmd.yaml have `inference: sink_size: 0` under the comment "The distillation loop generates video trajectories, then computes DMD losses."; inference_i2v.yaml has `sink_size: 8`, `multi_shot_sink: true`, local_attn_size 32. => newer release appears to distil without a sink and add an 8-frame sink only at I2V inference. Config VERIFIED; that the DMD rollout reads this block: read in pipeline/causal_diffusion_inference.py (`section_get(args, "inference", "sink_size", ...)`) but the training call path was not fully traced -> partly UNVERIFIED. No paper for 2.0 read.

## Rolling Forcing (Liu et al., arXiv 2509.25161)
- Sec 3.3: "we cache the KV states of the initial L_glo generated frames as global context, analogous to attention sink tokens"; "The cache sizes L_tem and L_glo are chosen such that the total attention window size matches that of the bidirectional teacher model, i.e., L_tem+L_glo+L_win=L_bidirectional." VERIFIED
- RoPE: "directly caching the initial frames leads to spilling problems ... their relative distance to the initial cached frames grows, eventually exceeding the trained range of RoPE and producing unnatural artifacts. ... we cache the key states of the global context frames before applying the RoPE transformation. During generation, we dynamically apply RoPE to these cached key states at the effective indices i-L_tem-L_glo : i-L_tem-1, treating them as being positioned immediately before the temporal context frames". VERIFIED
- App. D "Dynamic RoPE" options: (1) immediately preceding temporal context [adopted]; (2) fixed at 0:L_glo-1; (3) overlapping temporal context; (4) within the denoising window; (5) after the denoising window. "option 2 produces strong 'jumping' artifacts due to relative positions exceeding the trained offset range ... Option 3 introduces flickering, as the model confuses global and temporal contexts. Option 4 collapses into static outputs, since the generated frames are forced to replicate the global context. Option 5 induces unnatural motion ... only option 1 yields consistent videos". Fig 7: "Fixed RoPE indices produce strong 'jumping' artifacts, where the video abruptly resets to the initial frame during streaming." VERIFIED (qualitative)
- App. A: "L_tem=3, L_glo=3, and L_win=15 latent frames. When updating the KV cache ... the attention window attends only to recent frames, excluding the global context." VERIFIED
- Training / teacher: "the number of generated frames N is randomly sampled between 21 ... and 27 latent frames. The DMD loss is computed on the last 21 frames ... we decode frames 0:N-21 to RGB and re-encode the (N-21)-th frame". Teacher sees the last 21 latents; with N in [21,27] the sink frames 0..2 fall inside the teacher window only when N-21 <= 2 (my arithmetic). VERIFIED (text) / derivation mine.
- Code (RollingForcing/wan/modules/causal_model.py): `sink_tokens = 1 * self.block_length # we keep the first block in the cache`; "first block is not roped in the cache"; anchor roped at `rope_start_frame = current_start_frame - working_cache_frame_length - 3`. Same module used by the training pipeline -> sink IN TRAINING. VERIFIED (code)
- Table 2 ablation (VBench; Temp/Subj/Back/Mot/Aes/Img, Drift): w/o attention sink 97.53/83.22/87.99/98.56/58.99/67.30, Drift 4.63; full 97.61/92.80/93.71/98.70/62.39/70.75, Drift 0.01. VERIFIED
- Text: "removing the global context frame (w/o attention sink) results in noticeable drift". VERIFIED

## Deep Forcing (Yi et al., arXiv 2512.05081; ICML 2026)
- Abstract: "naively applying StreamingLLM-style attention sinks to video diffusion leads to fidelity degradation and motion stagnation"; "Deep Sink dedicates half of the sliding window to persistent sink tokens and re-aligns their temporal RoPE phase to the current timeline". Training-free on Self Forcing. VERIFIED
- Sec 4.2 RoPE: large temporal discrepancies cause "(1) flickering, (2) fidelity degradation, and (3) roll-back, where previously sinked frames are regenerated"; fix: K_sink(time) <- K_sink(time) * exp(i w_t Delta_sink), Delta_sink = s_tail - s_sink. VERIFIED
- Settings: "sink size S=10, budget N=16, and recent R=4". VERIFIED
- Sink depth (Fig 5, App B): "as the sink frame size increases, Overall Consistency improves and Aesthetic Quality Drift decreases"; App B: sink 0 collapse by frame 690; "excessively large sinks (Sink 18) exhibit repetitive generation where early frames are over-preserved"; "optimal sink range of 10-15 frames (40-60% of the sliding window)". VERIFIED
- App A "Tale of Three Sinks" (training-free on SF): "LongLive applies attention sinks to the first 3 frames without RoPE adjustment ... fidelity degradation appears at frame 800, followed by flickering artifacts at frame 801, and culminating in roll-back behavior at frame 802 ... These issues also occur in LongLive, which was explicitly trained on long videos using this attention sink mechanism (Fig. 1)." Rolling Forcing-style sink "still exhibits severe fidelity degradation at frames 800-801". VERIFIED
- Sec 5.2: "our method also excels in dynamic degree, producing more dynamic motions than trained methods ... We attribute this to our training-free approach, which avoids the potential motion constraints introduced when models are explicitly trained to anchor with attention sinks." (author attribution, not an ablation) VERIFIED
- Table 1 (30 s): Dynamic Degree RF 30.71, LongLive 45.55, CausVid 47.21, Self Forcing 36.62, Deep Forcing 57.56; Subject Cons. 98.12 / 97.97 / 97.92 / 97.34 / 97.34. (60 s): DD 31.35 / 43.49 / 46.44 / 31.98 / 57.19. VERIFIED
- Table 3 Visual Stability: CausVid 42.84, Self Forcing 43.94 (no sink training), Rolling Forcing 72.6, LongLive 78.58 (sink training), Deep Forcing 75.44 (no training). VERIFIED
- Table 4: SF 36.62 DD / 20.50 OC; +Deep Sink 48.58 / 20.54; +PC 57.56 / 20.54. VERIFIED

## Infinity-RoPE (Yesiltepe et al., arXiv 2511.20649; CVPR 2026)
- Training-free; "3D-RoPE restricts autoregressive diffusion transformers to a fixed horizon of 1024 latent frames". VERIFIED
- Sec 3: base model "is trained only on short temporal horizons, so it never adapts to RoPE indices beyond those seen during training ... the model enters unseen positional regimes and attention quality degrades even though the RoPE formulation itself remains valid." VERIFIED
- Block-Relativistic RoPE: cache re-anchored relative to window onset f0; beyond f_limit, earliest frames' temporal coords collapsed "to a shared minimum index, effectively anchoring them as temporally invariant yet semantically influential memories". VERIFIED
- KV Flush: "all cached tokens are flushed except two anchors, the global sink latent frame and the last generated latent frame". VERIFIED
- Sec 4.4/App: attention = diagonal band + "persistent early-time sink column"; "all tokens that lie within the active KV window share a consistent local RoPE coordinate frame: their relative temporal indices stay within the range seen during pretraining (the teacher horizon)". VERIFIED

## LoL: Longer than Longer (Cui et al., arXiv 2601.16914)
- Abstract: sinks "often induce a critical failure mode we term sink-collapse: the generated content repeatedly reverts to the sink frame, resulting in abrupt scene resets and cyclic motion patterns"; root cause "conflict between the periodic structure of RoPE and the multi-head attention". VERIFIED
- Sec 1: "both methods [LongLive, Self-Forcing++] collapse at exact latent frame index 132 and 201". Fig 3: "KV cache size = 12, with 3 sink tokens". VERIFIED
- Fix: multi-head RoPE jitter (sigma 0.8); sigma 0.1 insufficient; "further increasing sigma can also mitigate the problem but at the cost of reduced motion or quality". Sec 4.3.2: changing RoPE base only shifts collapse. VERIFIED
- Table 1 (100 s, LongLive): PE Sink-Collapse Max/Avg 73.06/30.54, DD 34.62; LoL 16.67/3.93, DD 35.27. PI 4.97/2.27 but DD 0.35 (frozen). Self-Forcing++: PE 68.07/34.11; LoL 22.70/6.12. Metric = max drop of normalized L2 distance to sink frames (from RIFLEx No-Repeat). VERIFIED

## FLEX "Train Short, Inference Long" (arXiv 2602.14027)
- "naive reference-frame pinning can introduce abrupt scene transitions or repetitive playback." VERIFIED
- "Inference-only Attention Sink retains a few initial frames at their native temporal indices, operating with frequency-aware RoPE modulation"; L_sink=3 on Self Forcing, window 9. Sec 3.3: sinks alone or with YaRN "remain insufficient to prevent color and structural drift". VERIFIED

## MemRoPE (arXiv 2603.12513)
- Keys stored without RoPE; "contiguous block-relative indices are assigned to the full sequence ... indices never exceed the training range"; sink gets lowest indices [0..S-1]. Critique: static sinks "are frozen at generation start and cannot reflect later changes in scene content or subject identity". VERIFIED

## FreqForcing (arXiv 2607.27110)
- Self-Forcing + sink with indices aligned like Rolling Forcing: sink "partially mitigates" colour drift; attention-output energy still grows; "Sink tokens help stabilize outputs ... However, this implicit constraint remains insufficient to prevent error accumulation." VERIFIED

## MagicWorld (arXiv 2511.18886)
- Sec 4.1: "The chunk size of latent frames, the local attention window size, and the sink size are set to 3, 9, and 3, respectively." (DMD stage; ODE init 10k + DMD 10k steps, lr 6e-6). VERIFIED. Whether the sink is active in the DMD rollout and its RoPE handling: not stated. UNVERIFIED.
- History cache: "When updating the history cache, we keep the first-frame latent fixed and only update the remaining entries." VERIFIED
- No sink ablation found. Teacher context not described. UNVERIFIED

## Matrix-Game 2.0 (arXiv 2508.13009)
- Sec 4: "To address potential training-inference gap in image-to-video scenarios where the first frame may be excluded during long video inference, we constrain the KV-cache window size. This forces the model to rely more on its learned priors ... also improving robustness by making initial frames invisible to subsequent latent frames during training." -> opposite of pinning. VERIFIED

## Matrix-Game 3.0 (arXiv 2604.08995)
- Sec 3.2: "For inference, we optionally retain the first latent in the sequence as a persistent sink latent. This latent provides a stable global anchor for coarse scene style and appearance statistics". -> inference-only, optional. VERIFIED
- RoPE: inject "the original frame index of each memory, history, and prediction latent into the temporal rotary construction"; head-wise perturbed RoPE base (from LoL) "during both training and inference". VERIFIED
- DMD teacher: s_data(x_t^current, t, x^past, c, M) — teacher and critic get the same past frames and memory as the student (Eq. 8); "feed the resulting segment to the teacher and critic". VERIFIED. Whether the optional sink latent is part of M in training: UNVERIFIED (text says inference).

## WorldPlay / HY-World 1.5 (arXiv 2512.14614)
- App (impl.): "we observe that preserving the first chunk as attention sink enhances long-term consistency and further mitigates error accumulation" (chunk = 4 latents). VERIFIED; ablation numbers for the sink: none found.
- Temporal Reframing: "We discard the absolute temporal indices, and dynamically re-assign new positional encodings to all context frames, establishing a fixed, small relative distance to the current". Table 6: RoPE PSNR 14.03 / SSIM 0.358 / LPIPS 0.534 vs Reframed RoPE 16.27 / 0.425 / 0.495 (long-term). VERIFIED
- Context Forcing (Sec 3.4): teacher = memory-augmented bidirectional model, "structure its context by masking x_{j:j+3} from student's memory context", p_data(x_{j:j+3}|x_{0:j-1}) = p_beta(x_{j:j+3} | C_{j:j+3} - x_{j:j+3}). VERIFIED
- Ablation (Fig 8, Sec 4.3): misaligned teacher/student context -> "collapsed results"; memory-less teacher -> "distribution mismatch, which hinders long-horizon video generation and significantly compromises long-term consistency"; self-rolled historical chunks as context "may cause the bidirectional diffusion model to provide inaccurate score estimation ... introduces artifacts"; "We obtain historical chunks by sampling from real videos, which yields superior results". Alg. 1 line 8: "Sample context x_{0:j-1} ~ D". VERIFIED (qualitative)
- Teacher memory context trained with noise U[0,0.2] on context. VERIFIED

## FramePack (Zhang & Agrawala, arXiv 2504.12626)
- Anti-drifting = endpoint planning / inverted sampling toward the user's first frame: "All generations ... keep the direction to approximate the high-quality user input". Ablation: inverted anti-drifting "achieves the best results in all drifting metrics" but "has a relatively small dynamic range". VERIFIED. Trained (not distillation). RoPE: "skipping the blank phases (indices) in the time dimension". VERIFIED

## Hunyuan-GameCraft (arXiv 2506.17201)
- Sec 4.2: "autoregressive video extension shows improved consistency and generation quality when the head condition contains more information, while interactive performance decreases accordingly ... stronger historical priors naturally couple the predicted next clip with the given history, which limits responsiveness to changed action inputs." VERIFIED. No sink; hybrid history (mask indicator).

## Other works checked
- CausVid (2412.07772): sliding-window inference "taking the final frames of the previous 10-second segment as context"; no sink found. VERIFIED (grep "sink" = 0).
- MAGI-1 (2505.13211): "by setting the KV range to 8 for all chunks, each newly generated chunk depends only on the preceding 8 seconds"; up to 5% noise on clean chunks. No pinning found. VERIFIED
- SkyReels-V2 (2504.13074): diffusion forcing; "previously generated frames are marked with slight noise level" for long rollouts; no sink found. VERIFIED
- StreamDiT (2507.03745): moving buffer with window attention; no sink/anchor terms found (grep). VERIFIED (absence only)
- Yume (2507.17744): "a chunk-based autoregressive generation framework with a modified FramePack memory module"; no pinned sink found. VERIFIED (absence only)
- Self-Forcing++ code, MagicWorld code, Matrix-Game code: not inspected. UNVERIFIED.
