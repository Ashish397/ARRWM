# Frame pinning in autoregressive video (2026-12-14)

**V** means VERIFIED: the claim is quoted from the paper or read in the official code. **U** means UNVERIFIED or my own inference. The quotes, line and file locations, and commit hashes are in `research_notes/Frame pinning in autoregressive video/notes.md`.

## Per-work table

| Work | What is pinned | Train or inference | RoPE of the sink | Teacher context | Effect | Citation |
|---|---|---|---|---|---|---|
| StreamingLLM | 4 initial tokens. 1 learnable token if added in pre-training | Inference | Positions within the cache, so the sink sits next to the window **V** | n/a | Restores perplexity **V** | 2309.17453 §3.2–3.3 |
| Self-Forcing | Nothing. Training hides the first chunk from the last chunk **V** | Code `sink_size=0` | Absolute positions, roped before caching **V**(code) | 21-frame clip | Always attending to the first chunk → extrapolation artifacts **V** | 2506.08009 §3.4, App. B |
| Self-Forcing++ | None ("avoids reliance on attention sink frames") **V** | — | Absolute positions, rolling cache | A random T-window of a long rollout **V** | — | 2510.02283 §3.2, §7 |
| LongLive | First chunk, 3 latents **V** | **Trained**, local 9 + sink 3 **V**. LongLive 2.0 repo: DMD `sink_size: 0`, I2V inference 8 **V**(config) | Absolute **V**(code). Inference "infinity" mode re-indexes from 0 **V** | Last 21 latents, first one re-encoded. **No sink** in the teacher window **V**(code) | 9+3 ≈ the 21-frame window in consistency. Sinks "become effective once long-rollout collapse is addressed" **V** | 2509.22622 §3.3, §4.5 |
| Rolling Forcing | First 3 generated latents | **Trained V**(code) | Raw keys re-roped **immediately before the recent window V** | Last 21 of N∈[21,27] latents. Contains the sink only if N≤23 (my arithmetic) | Without sink: Subj 83.22 vs 92.80, Drift 4.63 vs 0.01 **V** | 2509.25161 §3.3, App. D, Tab. 2 |
| Deep Forcing | 10 frames (40–60% of the window) | Inference (on Self-Forcing) | Phase-shifted next to the tail **V** | n/a | Dynamic degree 57.56 vs SF 36.62 / RF 30.71 / LongLive 45.55. Sink 18 → "repetitive generation" **V** | 2512.05081 §4.2, App. A–B |
| Infinity-RoPE | Global sink frame (KV Flush keeps sink + last frame) | Inference | Block-relative, within the teacher horizon **V** | n/a | Stable sink column past 1024 frames **V** | 2511.20649 §4 |
| LoL | Critique of sinks with 3 latents | Inference fix | Head-wise RoPE jitter **V** | n/a | **Sink collapse** ("reverts to the sink frame") at latents 132 and 201. LongLive max/avg 73.06/30.54 → 16.67/3.93 **V** | 2601.16914 §1, Tab. 1 |
| FLEX, MemRoPE, FreqForcing | 3 initial latents / sink + memory | Inference | Native / block-relative / RF-style **V** | n/a | Sinks alone "insufficient". Naive pinning → resets and repetition **V** | 2602.14027, 2603.12513, 2607.27110 |
| MagicWorld | Sink 3, local 9, chunk 3. First-frame latent fixed in the history cache **V** | Listed under DMD settings. Active in the rollout? **U** | U | U | No ablation | 2511.18886 §4.1 |
| Matrix-Game 2.0 | None. Initial frames made invisible during training **V** | — | — | Self-Forcing | — | 2508.13009 §4 |
| Matrix-Game 3.0 | First latent, optional **V** | Inference only **V** | True frame index + perturbed base **V** | Teacher and critic get the student's x_past and memory **V** | Anchors "coarse scene style" | 2604.08995 §3.2, Eq. 8 |
| WorldPlay | First chunk (4 latents) **V** | Used in training. No ablation **U** | "Temporal reframing": PSNR 14.03 → 16.27 **V** | **Context Forcing**: the teacher gets the student's context, sampled from **real** video **V** | Misaligned context → "collapsed results". Self-rolled context → artifacts **V** | 2512.14614 §3.3–3.4, §4.3 |
| FramePack | The user's first frame as an anti-drift endpoint | Trained | Blank indices skipped **V** | n/a | Best drift but "relatively small dynamic range" **V** | 2504.12626 §4.1 |
| GameCraft | History head | Trained | — | — | More history "limits responsiveness to changed action inputs" **V** | 2506.17201 §4.2 |
| CausVid, MAGI-1, SkyReels-V2, StreamDiT, Yume | No pinning **V** | — | — | — | — | notes |

## Implications for training with 3 pinned seed chunks

**1. RoPE.** Fix one RoPE layout and use it in the DMD rollout, the critic, the GAN and at inference.
- Re-index the sink so it sits directly before the 21-latent recent window. Rolling Forcing App. D, Deep Forcing, StreamingLLM, MemRoPE and WorldPlay all favour this **V**.
- Absolute indices 0..8 produced:
  - "jumping" resets to the initial frame **V**;
  - roll-back, even in trained LongLive **V**;
  - sink collapse **V**.
- If we train with absolute indices on short rollouts, the large seed-to-query distances appear for the first time at test time **U**.
- Do not let the sink overlap the recent or current frames: that gave static copying and flicker **V**.
- The span 9 + 21 + 3 = 33 latents is larger than Wan2.1's 21. Indices never seen in training degrade attention **V**. Rolling Forcing sized the total to the teacher length **V**.

**2. Teacher context.**
- In LongLive and Rolling Forcing the teacher never sees the sink **V**. DMD then grades only local plausibility, and the seed identity is held only by the student's attention.
- In WorldPlay and Matrix-Game 3.0 the teacher and critic get the student's context **V**. WorldPlay found real context works better than self-rolled context **V**.
- Our seed is real, so prefill the 9 seed latents into the teacher with the student's RoPE layout. Whether our teacher can use clean context at those offsets is untested **U**.
- Give the real score, fake score and GAN the same context. Mismatched contexts bias the score difference **U**.

**3. Risks.**
- **Copying the seed or low motion.** The evidence is mixed: LongLive 45.55 vs Self-Forcing 36.62 dynamic degree, while FramePack lost dynamic range **V**.
- **Snap-back or sink collapse** **V**.
- **Weaker command response** **V**.
- **A stale seed after the robot moves** (MemRoPE's critique) **V**.

**4. What to monitor** (in fixed time blocks, compared against no pin and inference-only pin):
- distance from each chunk to the seed (LoL metric). Sudden drops mean snap-back;
- optical-flow magnitude compared with real rides;
- command-following;
- identity at 1×, 2× and 4× the training length;
- attention mass on the sink per head. Watch for all heads peaking together;
- drift between the first and last segments.
