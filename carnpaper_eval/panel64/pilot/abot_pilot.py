"""ABot-World-0-5B-LF under the pilot random-command schedule (one key set per block, from sched.cmd_at).
Imports the unchanged project runner (code_release/baselines/abot_runner.py) for its setup, stubs and vendor imports, and
replaces only the generation loop (the runner holds one key set for the whole rollout).
env: ABOT_ROOT, ABOT_OUT, ABOT_VAE (wan2.2|taew2_2), ABOT_SECONDS (60), ABOT_SEED (42), PILOT_CTX, PILOT_SEED_PNG, ABOT_PROMPT"""
import os, sys, time, json, importlib.util
P = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, P)
import sched
if os.environ.get("PILOT_TRACE_EVERY"):
    import faulthandler; faulthandler.dump_traceback_later(float(os.environ["PILOT_TRACE_EVERY"]), repeat=True)
spec = importlib.util.spec_from_file_location("abot_runner", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import numpy as np, torch
if os.environ.get("ABOT_TE_CACHE"):     # text embedding precomputed by abot_text_embed.py; T5 is never built in this process
    import pipeline.causal_inference as _ci
    _emb = torch.load(os.environ["ABOT_TE_CACHE"], map_location="cpu")
    class _StubTE(torch.nn.Module):
        def __init__(self, *a, **k):
            super().__init__(); self.register_buffer("_anchor", torch.zeros(1))
        @property
        def device(self): return self._anchor.device
        def forward(self, text_prompts, device=None):
            assert list(text_prompts) == [_emb["prompt"]], "prompt differs from the precomputed embedding"
            return {"prompt_embeds": _emb["prompt_embeds"].to(device if device is not None else self.device, dtype=torch.bfloat16)}
    assert hasattr(_ci, "WanTextEncoder"); _ci.WanTextEncoder = _StubTE
from PIL import Image
CID = os.environ["PILOT_CTX"]; PNG = os.environ["PILOT_SEED_PNG"]; SECONDS = float(os.environ.get("ABOT_SECONDS", "60"))
FPS = m.VIDEO_FPS; FIRST = 9; PER = 12
KEYS = {"F": "W", "R": "L", "L": "J", "FR": "WL", "FL": "WJ", "N": ""}      # same mapping as the runner's CMD (J/L = view yaw)
blocks = int(np.ceil((SECONDS * FPS - FIRST) / PER)) + 1
os.makedirs(m.OUT, exist_ok=True); os.makedirs(m.NO_REF_DIR, exist_ok=True)
outp = os.path.join(m.OUT, f"abot_{CID}_S.mp4")
t0 = time.time()
pipe, config, device = m.get_pipeline(vae_type=m.VAE, use_fp8_gemm=False, quant_type="none")
pipe.torch_dtype = torch.bfloat16
nfb = int(pipe.num_frame_per_block)
venc = pipe.encoder if pipe.encoder is not None else pipe.vae
up = getattr(venc, "upsampling_factor", 16)
latent_shape = (1, nfb, venc.z_dim, m.STREAM_HEIGHT // up, m.STREAM_WIDTH // up)
print(f"[abot-pilot] ready in {time.time()-t0:.0f}s latent_shape={latent_shape} blocks={blocks} fps={FPS} vae={m.VAE}", flush=True)
ctx_png = os.path.join(m.OUT, f"_ctx_{CID}.png"); Image.open(PNG).convert("RGB").save(ctx_png)
torch.manual_seed(m.SEED); torch.cuda.manual_seed_all(m.SEED); np.random.seed(m.SEED)
pipe.set_prompts([m.PROMPT], device=device)
REF = os.environ.get("ABOT_REF_DIR", m.NO_REF_DIR); print(f"[abot-pilot] ref_dir={REF}", flush=True)
pipe.set_ref_latent_mask_from_exists_paths(ref_dir=REF, device=device)
pipe.reset_stream(1, dtype=torch.bfloat16, device=device, initial_latent=None)
frames, cmds, tg, td = [], [], [], []
torch.cuda.reset_peak_memory_stats(); t1 = time.time()
for b in range(blocks):
    start = 0 if b == 0 else FIRST + (b - 1) * PER
    c = sched.cmd_at(CID, start / FPS); cmds.append(c)
    keys = {k: (k in KEYS[c]) for k in m.KEY_ORDER}
    noise = torch.randn(latent_shape, device=device, dtype=torch.bfloat16)
    if b == 0:
        pipe.set_first_frame_latent(ctx_png, height=m.STREAM_HEIGHT, width=m.STREAM_WIDTH, device=device)
    torch.cuda.synchronize(); a = time.time()
    pipe.set_act(keys, height=m.STREAM_HEIGHT, width=m.STREAM_WIDTH, num_frames=nfb, device=device)
    lat = pipe.generate_next_block(noise)
    torch.cuda.synchronize(); g = time.time()
    if lat is None: continue
    fr = m.decode_block_to_frames(pipe, lat)
    torch.cuda.synchronize(); d = time.time()
    frames.extend(fr); tg.append(g - a); td.append(d - g)
dt = time.time() - t1
v = np.stack(frames); m.write_video(outp, torch.from_numpy(v), fps=FPS)
ss = slice(5, None)   # steady state: skip the first blocks
per = np.median(np.array(tg[ss]) + np.array(td[ss])); rtf = (PER / FPS) / per
info = {"context": CID, "frames": int(v.shape[0]), "size": [int(v.shape[2]), int(v.shape[1])], "fps": FPS, "blocks": blocks, "commands": cmds,
        "vae": m.VAE, "wall_s": dt, "gen_s_per_block_median": float(np.median(tg[ss])), "decode_s_per_block_median": float(np.median(td[ss])),
        "steady_state_rtf": float(rtf), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30, "seed": m.SEED, "prompt": m.PROMPT}
json.dump(info, open(outp + ".json", "w"), indent=1)
print("[abot-pilot] DONE " + json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in info.items() if k != "commands"}), flush=True)
