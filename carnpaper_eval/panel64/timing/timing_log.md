# Timing log (one RTX 5090, batch 1). Steady-state RTF = generated video seconds / wall seconds, after warm-up,
# timed span = denoising + cache updates + conditioning + decode to RGB.

## Ours (flagship j9578458 step 800, lean copy; bf16, 4 steps, kv 7 chunks, sink 0, 3 seed chunks, Wan VAE, 832x480, 16 fps)
2026-12-19 08:44 UTC  compile off, decode on the same stream : 60 frames (3.75 s video) per 11.08 s -> RTF 0.338; gen 1.73 s/chunk, decode 0.48 s/chunk; peak 27.7 GB
2026-12-19 08:50 UTC  compile off, decode on a second stream  : 5.44 fps end to end -> RTF 0.340; peak 27.7 GB
2026-12-19 08:48 UTC  compile reduce-overhead                 : FAILS (CUDA-graph capture vs the persistent KV cache), as in BENCH_REPORT.md (Aug-31)
Earlier bench (interactive/BENCH_REPORT.md, 2026-08-31, older checkpoint): 4 steps Wan VAE 6.19 fps (0.39); 4 steps tiny decoder 7.2 fps (0.45);
  max-autotune-no-cudagraphs gives no gain at 4 steps; real time (16 fps) only at 1 step + tiny decoder.
=> Ours does NOT reach 0.50 in its evaluation configuration. The "0.62" in proposal_v2/v3 was wrong: the 60-s figure (139 s) was
   denoising only, without decoding.

## Consequence for rule R1 (recorded about 08:52 UTC, BEFORE any external model is timed)
The absolute bar of 0.50 would exclude our own model. Recommended replacement, pending the PI's decision:
  R1' = steady-state RTF >= half of ours measured the same way (ours 0.34 -> bar 0.17), peak <= 32 GB.
External timings go ahead regardless (the table is printed under any bar).

## YUME on one 5090, first attempt (stopped 10:17 UTC, not a valid timing)
Configuration: `--t5_cpu --use_cpu_offload`, 17 two-second segments. After 15 minutes only 3 segments were done: denoising took 23.7 s, 4.8 s and 5.0 s
per segment, but the vendor loop re-encodes the caption (and the empty caption) with the T5 text encoder on the CPU before every segment, which takes
minutes each time. Prompt encoding is outside the timed span, and the caption is identical for every segment of a held command, so the fair test caches
the text embedding (output-preserving). To redo with a caching wrapper; denoising alone is about 5 s per 2-s segment (0.40) before decode.

## YUME on one 5090, pilot run with cached text embedding (11:07 UTC)
31 two-second segments under the pilot command schedule: denoising 24.0 s for the first segment, then 4.9-5.3 s per segment, flat to segment 31
(denoise-only 0.38-0.41 of real time; decode not yet separated). GPU memory 30.7-31.3 GB. Host memory: the process held about 49 GB resident plus
about 32 GB shared (T5 on CPU + CPU offload), which pushed the 94 GB machine into memory pressure; the harness then stopped all my background shells
(this run before it saved its video, the queued Matrix-Game reruns, and the weights download). YUME on this machine needs a lower-host-memory path
(e.g. text embeddings precomputed in a separate process) before it is run again.

## YUME host-memory diagnosis and low-memory path (2026-12-19 20:00-20:25 UTC; all tests under systemd-run MemoryMax caps)
Where the ~80 GB of host memory went in the vendor single-GPU configuration (`--t5_cpu --use_cpu_offload`):
 1. FSDP wrapper: weights are rounded to bf16, then FSDP mixed precision (master_weight_type default fp32) runs the forward on an fp32 copy.
    With CPUOffload both copies are PINNED on the host (stack: torch/distributed/fsdp/_flat_param.py init_flat_param_attributes); about 31 GB.
    Without the offload flag the copies sit on the GPU and the VAE decode runs out of GPU memory (the 720p decode alone needs most of the card).
 2. T5 text encoder on the CPU (11 GB) re-run for every segment.
 3. Float copies of every decoded frame (video_all, model_input_de, the final torch.cat and post-processing): tens of GB at 60 s.
Pilot copy (pilot/yume_sample_5b_pilot.py, vendor files untouched), switches:
 YUME_TE_CACHE  text embeddings from pilot/yume_text_embed.py (T5 on the GPU in a short separate process); generation never loads T5
 YUME_LOWMEM=1  8-bit frames per segment (same per-pixel conversion as the vendor's final conversion); the unused model_input_de copy is not grown
 YUME_NO_FSDP=bf16 + YUME_SWAP=1  no FSDP; bf16 weights on the GPU; one pinned bf16 host master packed in exact 1-GiB blocks (PyTorch rounds
   each pinned request up to a power of two, so per-tensor pinning nearly doubled it); the GPU copy is dropped for the VAE decode and re-uploaded.
Numerics: first-segment latent, same seed, fp32-forward (= vendor FSDP numerics) vs bf16-forward: relative RMS difference 1.0 %, max |diff| 0.43
 on std 0.93. Not bit-identical to the vendor run; to be disclosed. fp32 weights do not fit on the GPU next to the decode.
Short test (5 segments): host peak anon+pinned 30.7 GB for a few seconds while loading (21 GB fp32 load + 10.3 GB pinned), then about 10.5 GB;
 GPU peak 30.0 GB; denoising 3.7-4.6 s per segment. Each segment is 29 frames (1.8125 s at 16 fps), not 32: decode of 8 latents gives 29 frames.

## YUME split timing on the 5090 (2026-12-19 20:50 UTC; 10 segments, low-memory path, 704x1280, 4 Euler steps)
Per segment of 29 frames (1.8125 s of video at 16 fps), steady state (segments 2-9):
  denoise 4.6-4.8 s (grows slowly: 4.36 -> 5.07 s over 10 segments) | VAE decode 6.77 s | GPU->CPU 0.18 s | 8-bit conversion 0.58 s |
  weight re-upload 0.48 s (pilot path only) | wall per segment 13.0-13.25 s
=> steady-state RTF 0.138 as run; 0.150 without the two pilot-only costs (re-upload, per-segment conversion); 0.158 counting denoise + decode alone.
   Peak GPU 31.1 GB (60-s run), host about 10.5 GB steady. YUME at its native 720p is BELOW the 0.2 bar on any accounting; the decode is the vendor's own.

## Matrix-Game 2.0 and YUME turn rates under the pilot schedule (same day)
MG2 mouse 0.03, four seeds pooled: L -1317, R +831, FL -1269, FR +1043 (L/R mean 1074; ours steer 0.75 = 1064). Left about 1.6x right.
  On ego4d-fe3d59ac the response dies after about 24 s (R +2, L -2, FR +10 in later segments). Single seed: 0.0125 -> 3 (dead zone), 0.025 -> 628, 0.035 -> 1392, 0.1 -> 3928.
YUME turn number 4, one seed: L -1107, R +1609, FL -1960, FR +1820.

## ABot-World-0-5B-LF on the 5090 (2026-12-19 21:00 UTC; bf16, taew2_2 streaming decoder, 704x1280, 12 fps export, 4 steps)
60-s rollouts on four seeds: generation 1.64 s + decode 0.11-0.22 s per block of 12 frames (1.0 s of video) -> steady-state RTF 0.54-0.57;
peak GPU 26.0 GB allocated (26.9 GB on the card); host peak 25 GB with the text embedding precomputed in a separate process.
The full Wan2.2 VAE decoder runs out of GPU memory on the 5090 (30.98 GB in use, 880 MB request fails) -> taew2_2 only, the vendor's streaming default.
The vendor's fp8 GEMM kernels are not used (bf16, quant_type none).
Turn rates, four seeds pooled: L -2101, R +1741, FL -1146, FR +914 (L/R mean 1921 = 1.8x ours at steer 0.75; forward-turns 1030 vs ours 885);
forward throttle 313 (ours 918). Keys are binary (8-key vector), so there is no magnitude setting.
On spatialvid-sample13 the later turn segments have the wrong sign or no turn (L +160, L +306, FL +1051, R -67).

## DreamX-World 5B, instrumented 60-s run (2026-12-19 22:43 UTC, RTX 5090)
- Run: pilot/out/dreamx_timing2, sekai-walk-02, 243 latent frames -> 969 frames (60.56 s at 16 fps), vendor defaults (1.5 deg/frame), low-memory decode wrapper (generator moved to CPU, VAE decoded 2 latent frames at a time).
- inference total 313.4 s (denoise + decode), of which decode 171.1 s; remaining 142.3 s = denoise (81 it x ~1.59 s = ~128 s) + moving the generator off the GPU for the decode (~14 s).
- Speed: 60.56 / 313.4 = 0.193 video s per wall s as run; 0.20 if the generator off-load is excluded (128 + 171 = 299 s); denoise alone 0.47; Wan2.2 VAE decode alone 0.35 (5.7 frames/s at 704x1280).
- Peak GPU 18.3 GB allocated during inference (27.4 GB card at peak). Host: 53.6 GB peak during load (text encoder fp32 + generator fp32 + checkpoint dict), ~15 GB afterwards.
- The vendor builds a full-resolution Plücker embedding for all frames on the CPU (> 50 GB host) and discards it; the wrapper skips it. Output check: all 969 frames pixel-identical to the earlier run made with the embedding (pilot/out/dreamx_base).

## SANA-WM streaming 2.6B (2026-12-20 04:08 UTC, RTX 5090)
- Env sana_wm_eval (torch 2.9.1+cu128, Transformer Engine 2.16.1 built from source), `--stage1_precision fp4 --refiner_precision fp4 --offload_text_encoder`, vendor action string, default speeds (translation 0.025, rotation 0.6 deg/frame), Pi3X-estimated intrinsics, prompt "A first-person view of an outdoor environment."
- Refiner attention window: vendor default 11 and 9 run out of GPU memory at the first refiner block (31.2 GiB in use: 26.2 torch + ~4.3 non-torch), also with --offload_vae and --no_compile. Window 7 runs a full 60 s. Window 2 runs (0.87x steady on a 9-s probe).
- 60-s runs at window 7, four seeds (pilot/out/sana_base_kv7): 960 frames in 115.2-115.9 s stream wall (0.52x), vendor "steady_realtime" 0.587-0.588 (excludes the first chunk); end to end incl. load and compile warm-up 169-173 s. Peak GPU 25.9 GB torch-allocated, card at 31.3 GB. Host peak 36.6 GB.
- Turns (verify_sana.csv): L -1125, R +848, FL -1305, FR +835 (L/R mean 986, FL/FR 1070; ours 1064 / 885); 32 of 32 turn segments the commanded way. Forward throttle reading 165 (ours 918).
- Looks: realistic but drifts; large pale blob artefacts and invented pedestrians appear on three of four seeds; a small pseudo-text overlay in the bottom-left corner on the Sekai seed.
