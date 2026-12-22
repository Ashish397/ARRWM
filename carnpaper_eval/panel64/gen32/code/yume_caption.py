"""YUME per-image caption, as paper 1's production job ran it (sbatch/yume_full.sbatch: sample_5b.py with no --prompt):
InternVL3-2B-Instruct is asked the vendor's image-only question about the seed image, do_sample=True, max_new_tokens=1024.
The image preprocessing below is copied verbatim from the vendor sampler (lines 86-160 of yume_sample_5b_pilot.py).
usage: yume_caption.py <captioner dir> <out.json> <context id>=<seed png> [...]     (skips contexts already in the json)"""
import hashlib, json, os, sys
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

QUESTION = '<image>\nWe want to generate a video using this image. Please generate a prompt word for the video of this image. Don\'t split it into points; just write a paragraph directly'
path, outp = sys.argv[1], sys.argv[2]
out = json.load(open(outp)) if os.path.exists(outp) else {}
todo = [a.split("=", 1) for a in sys.argv[3:]]
todo = [(c, p) for c, p in todo if c not in out]
if todo:
    try:
        model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=True, trust_remote_code=True).eval().cuda()
    except Exception as e:                                   # flash-attn not installed: same weights, standard attention
        print("use_flash_attn=True failed:", repr(e)[:200], "-> use_flash_attn=False", flush=True)
        model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=False, trust_remote_code=True).eval().cuda()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    for c, png in todo:
        # same per-image seeding rule as the sampler (base seed 43 + sha256(video id)); the sampler's id is the image's base name
        vid = os.environ.get("YUME_VID_FMT", "ctx-{c}").format(c=c)
        s = (43 + int.from_bytes(hashlib.sha256(vid.encode()).digest()[:4], "big")) % (2**31 - 1)
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        px = load_image(png, max_num=12).to(torch.bfloat16).cuda()
        resp = model.chat(tok, px, QUESTION, dict(max_new_tokens=1024, do_sample=True))
        out[c] = {"caption": resp, "seed_png": png, "seed": s, "question": QUESTION, "model": os.path.abspath(path)}
        print(f"CAPTION {c}: {resp}", flush=True)
        json.dump(out, open(outp + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(outp + ".tmp", outp)
print(f"CAPTIONS_DONE {len(out)} in {outp}", flush=True)
