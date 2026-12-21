"""Run DreamX-World-5B autoregressive inference with a low-memory VAE decode.

The vendor pipeline decodes all latent frames in one call and concatenates the
full pixel video on the GPU (489 frames at 704x1280) with the 5B generator and
its KV caches still resident, which OOMs on a 32 GB card (28 GB is already
allocated when decode starts). This wrapper patches the pipeline's inference()
so that, at decode time, the generator is moved to CPU and the caches are
dropped, and the VAE runs its cached (streaming) decoder in small temporal
chunks with each chunk moved to CPU. The vendor main() is otherwise unchanged.
Run from third_party/DreamX-World with the same CLI as inference_ar_forcing.py.
"""
import ctypes
import gc
import os
import sys

import torch

CHUNK = int(os.environ.get("DX_DECODE_CHUNK", "2"))   # latent frames per decode chunk

import pipeline.pipeline_causal_camera as pcc  # noqa: E402


def _trim_host_memory() -> None:
    """Return dead checkpoint/model staging allocations to the node.

    DreamX constructs the 5B module in fp32, loads a 20-GB safetensors state
    dict, and only then casts the live pipeline to bf16.  Python drops the
    temporary objects, but glibc can retain their arenas.  That retained RSS
    is harmless for one worker and wasteful for the released one-worker-per-
    GPU layout, where four workers share a node.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _streaming_decode(vae, latent: torch.Tensor) -> torch.Tensor:
    zs = latent.permute(0, 2, 1, 3, 4)                  # [b, c, t, h, w]
    device, dtype = latent.device, latent.dtype
    scale = [vae.mean.to(device=device, dtype=dtype),
             1.0 / vae.std.to(device=device, dtype=dtype)]
    outs = []
    with torch.autocast(device_type=device.type, dtype=dtype):
        for u in zs:                                     # u: [c, t, h, w]
            vae.model.clear_cache()                      # one upfront clear; stream through cached_decode
            parts = []
            t_total = u.shape[1]
            for s in range(0, t_total, CHUNK):
                part = vae.model.cached_decode(u[:, s:s + CHUNK].unsqueeze(0), scale)
                parts.append(part.float().clamp_(-1, 1).squeeze(0).cpu())
                del part
                torch.cuda.empty_cache()
            vae.model.clear_cache()
            outs.append(torch.cat(parts, dim=1))         # [c, T, H, W] on CPU
    output = torch.stack(outs, dim=0)
    return output.permute(0, 2, 1, 3, 4)                 # [b, T, c, H, W]


_orig_inference = pcc.CausalCameraInferencePipeline.inference


def _inference_lowmem(self, *args, **kwargs):
    vae = self.vae

    def decode_to_pixel(latent, use_cache=False):
        free0 = torch.cuda.mem_get_info()[0] / 2**30
        self.generator.to("cpu")
        self.kv_cache1 = None
        if hasattr(self, "crossattn_cache"):
            self.crossattn_cache = None
        torch.cuda.empty_cache()
        free1 = torch.cuda.mem_get_info()[0] / 2**30
        print(f"[dreamx_ar_lowmem] decode: freed generator+caches, free VRAM {free0:.1f} -> {free1:.1f} GB; "
              f"streaming {latent.shape[1]} latent frames in chunks of {CHUNK}", flush=True)
        try:
            return _streaming_decode(vae, latent)
        finally:
            # bring the generator back for the next item in the JSON list
            self.generator.to(latent.device)
            torch.cuda.empty_cache()
            _trim_host_memory()

    vae.decode_to_pixel = decode_to_pixel                # instance attribute shadows the class method
    try:
        return _orig_inference(self, *args, **kwargs)
    finally:
        del vae.decode_to_pixel


pcc.CausalCameraInferencePipeline.inference = _inference_lowmem
print(f"[dreamx_ar_lowmem] low-memory decode patched (chunk={CHUNK} latent frames)", flush=True)

import inference_ar_forcing  # noqa: E402

# Release the checkpoint/state-dict staging arenas as soon as the vendor
# loader returns.  This does not change model weights or inference; it keeps
# four independent GPU workers within a single node's host-memory budget.
_orig_load_pipeline = inference_ar_forcing.load_pipeline


def _load_pipeline_and_trim(*args, **kwargs):
    pipeline = _orig_load_pipeline(*args, **kwargs)
    _trim_host_memory()
    return pipeline


inference_ar_forcing.load_pipeline = _load_pipeline_and_trim

if __name__ == "__main__":
    sys.exit(inference_ar_forcing.main())
