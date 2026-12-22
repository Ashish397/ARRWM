import sys, os, time
sys.path.insert(0, "/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/score")
import torch
from PIL import Image
from common import frames, LEAD
p = [l.split() for l in open("/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/score/collide/test_s04.tsv")][0]
t0 = time.time(); fr = [Image.fromarray(f).resize((448, 256), Image.BICUBIC) for t, f in frames(p[3], LEAD[p[1]], fps=1.0)]; print("decode", time.time() - t0, len(fr), flush=True)
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
MID = "Qwen/Qwen3-VL-8B-Instruct"
for fast in (False, True):
    proc = AutoProcessor.from_pretrained(MID, use_fast=fast); proc.tokenizer.padding_side = "left"
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "yes or no?"}]}]
    pr = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    t0 = time.time(); x = proc(text=[pr] * 8, images=fr[:16], return_tensors="pt", padding=True); print("proc fast", fast, time.time() - t0, x["input_ids"].shape, flush=True)
m = Qwen3VLForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
print("attn", m.config._attn_implementation, flush=True)
x = x.to("cuda")
with torch.no_grad():
    for i in range(3):
        torch.cuda.synchronize(); t0 = time.time(); m(**x); torch.cuda.synchronize(); print("fwd", time.time() - t0, flush=True)
