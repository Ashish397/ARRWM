"""Encode the YUME pilot captions once, in a short separate process, so the generation process never loads T5.
usage (cwd = vendor YUME root): python yume_text_embed.py <out.pt>
env: YUME_MODEL_DIR, YUME_SCENE_PROMPT, YUME_ACTION_PREFIX, YUME_TURN_NUMS (comma list, default "4")
Captions are built exactly as in yume_sample_5b_pilot.py; the generation-side stub raises on any caption not found here."""
import os, sys, torch
from wan23.configs import WAN_CONFIGS
from wan23.modules.t5 import T5EncoderModel

cfg = WAN_CONFIGS["ti2v-5B"]; ck = os.environ.get("YUME_MODEL_DIR", "./Yume-5B-720P")
response = os.environ.get("YUME_SCENE_PROMPT", ""); prefix = os.environ.get("YUME_ACTION_PREFIX", "")
vocab_k = {"W": "The viewpoint moves forward (W).", "None": "The viewpoint remains still (·)."}
vocab_c = {"→": "Camera turns right (→).", "←": "Camera turns left (←).", "·": "Camera remains still (·)."}
texts = [cfg.sample_neg_prompt]
for tn in os.environ.get("YUME_TURN_NUMS", "4").split(","):
    sp = {"F": ("W", "·", "4", "0", "0"), "FR": ("W", "→", "4", tn, tn), "R": ("None", "→", "0", tn, tn),
          "L": ("None", "←", "0", tn, tn), "FL": ("W", "←", "4", tn, tn), "N": ("None", "·", "0", "0", "0")}
    for k, m, d, t, r in sp.values():
        c = (prefix + vocab_k[k] + vocab_c[m] + "Actual distance moved:" + d + " at 100 meters per second. Angular change rate (turn speed):"
             + t + ". View rotation speed:" + r + ". " + response)
        if os.environ.get("YUME_VOCAB") == "paper1":         # must stay identical to yume_sample_5b_pilot.py
            vk = {"W": "Person moves forward (W).", "None": "Person stands still (·)."}
            vc = {"→": "Camera turns right (→).", "←": "Camera turns left (←).", "·": "Camera remains still (·)."}
            c = ("This video depicts a city walk scene with a first-person view (FPV)." + vk[k] + vc[m] + "Actual distance moved:" + d
                 + " at 100 meters per second. Angular change rate (turn speed):" + t + ". View rotation speed:" + r + ". " + response)
        if os.environ.get("YUME_VOCAB") == "vendor":         # must stay identical to yume_sample_5b_pilot.py
            vk = {"W": "The camera pushes forward (W).", "None": "The camera's movement direction remains stationary (·)."}
            vc = {"→": "The camera pans to the right (→).", "←": "The camera pans to the left (←).", "·": "The rotation direction of the camera remains stationary (·)."}
            c = ("First-person perspective. " + vk[k] + " " + vc[m] + " Actual distance moved:" + d
                 + " at 100 meters per second. Angular change rate (turn speed):" + t + ". View rotation speed:" + r + "." + response)
        if c not in texts: texts.append(c)
dev = torch.device("cuda")
te = T5EncoderModel(text_len=cfg.text_len, dtype=cfg.t5_dtype, device=dev,
                    checkpoint_path=os.path.join(ck, cfg.t5_checkpoint), tokenizer_path=os.path.join(ck, cfg.t5_tokenizer))
out = {}
with torch.no_grad():
    for t in texts:
        out[t] = te([t], dev)[0].detach().float().cpu()
torch.save(out, sys.argv[1])
print(f"TEXT_EMBED_DONE {len(out)} captions -> {sys.argv[1]}; shapes {[tuple(v.shape) for v in out.values()][:3]}", flush=True)
