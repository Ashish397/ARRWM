"""Collision check, VLM part. For every second t of a video (t=0 at the first generated frame, via score/common.frames at 1 fps),
Qwen3-VL-8B sees frames t-1 and t and is asked whether the camera is hitting / pressed against / about to hit / passing through a
solid obstacle directly ahead. Score = P(yes) from the first-token logits (yes vs no). Skips finished videos.
usage: coll_vlm.py <out_dir> <manifest.tsv> [...]        manifest lines: <group> <model key> <name> <path>
output: <out_dir>/<group>/<name>.vlm.csv  (t, p_yes)"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from PIL import Image
from common import frames, LEAD
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
MID = "Qwen/Qwen3-VL-8B-Instruct"
Q = ("These are two frames, one second apart, from a forward-facing camera on a person or small robot moving through a scene. "
     "Answer yes if, in the second frame, the camera has hit, is pressed against, is less than about half a metre from, or is passing "
     "through a solid obstacle directly ahead (for example a wall, door, car, fence, pole, tree trunk or a person), so that it could not "
     "keep moving forward. Answer no otherwise. Answer with one word: yes or no.")
proc = AutoProcessor.from_pretrained(MID); proc.tokenizer.padding_side = "left"
model = Qwen3VLForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
tok = proc.tokenizer; YES = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]; NO = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": Q}]}]
prompt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
BS = 8
@torch.no_grad()
def score(pairs):
    out = []
    for i in range(0, len(pairs), BS):
        ch = pairs[i:i + BS]
        x = proc(text=[prompt] * len(ch), images=[im for p in ch for im in p], return_tensors="pt", padding=True).to("cuda")
        lg = model(**x).logits[:, -1].float()
        y = torch.logsumexp(lg[:, YES], 1); n = torch.logsumexp(lg[:, NO], 1)
        out += torch.sigmoid(y - n).tolist()
    return out
od = sys.argv[1]
for man in sys.argv[2:]:
    for line in open(man):
        if not line.strip() or line.startswith("#"): continue
        grp, key, name, path = line.split(); o = f"{od}/{grp}/{name}.vlm.csv"
        if os.path.exists(o): continue
        os.makedirs(os.path.dirname(o), exist_ok=True); t0 = time.time()
        fr = [(t, Image.fromarray(f).resize((448, 256), Image.BICUBIC)) for t, f in frames(path, LEAD[key], fps=1.0)]
        pairs = [(fr[k - 1][1], fr[k][1]) for k in range(1, len(fr))]
        p = score(pairs)
        with open(o + ".tmp", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["t", "p_yes"]); w.writerows([(round(fr[k][0], 2), round(p[k - 1], 4)) for k in range(1, len(fr))])
        os.replace(o + ".tmp", o)
        print(f"VLM {grp} {name} n={len(p)} max={max(p):.2f} {time.time()-t0:.0f}s", flush=True)
