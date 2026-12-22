"""Encode the ABot-World prompt once in a short separate process (vendor WanTextEncoder, bf16 on the GPU as in the vendor loader),
so the generation process does not hold T5 in host memory while it builds the generator.
usage (cwd = ABot root): python abot_text_embed.py <out.pt> ; env ABOT_PROMPT"""
import os, sys, torch
sys.path.insert(0, os.getcwd())
from omegaconf import OmegaConf
from utils.wan_wrapper import WanTextEncoder
cfg = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load("configs/long_forcing_dmd.yaml"))
prompt = os.environ["ABOT_PROMPT"]
te = WanTextEncoder(tokenizer_path=cfg.text_encoder_kwargs.tokenizer_path, encoder_pth_path=cfg.text_encoder_kwargs.encoder_pth_path)
te = te.to(dtype=torch.bfloat16).to("cuda")
with torch.no_grad():
    out = te(text_prompts=[prompt], device=torch.device("cuda"))
torch.save({"prompt": prompt, "prompt_embeds": out["prompt_embeds"].detach().cpu()}, sys.argv[1])
print("ABOT_TEXT_DONE", tuple(out["prompt_embeds"].shape), out["prompt_embeds"].dtype, flush=True)
