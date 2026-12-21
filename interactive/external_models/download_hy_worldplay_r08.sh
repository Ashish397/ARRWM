#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WP="$ROOT/third_party/HY-WorldPlay/weights"
BASE="$WP/HunyuanVideo-1.5"
FLASH="$HOME/miniconda3/envs/flash/bin"

mkdir -p "$WP" "$BASE/text_encoder" "$BASE/vision_encoder"

# Use only the released four-step distilled autoregressive action checkpoint.
hf download tencent/HY-WorldPlay --local-dir "$WP" --include 'ar_distilled_action_model/*'

# The action checkpoint is a complete transformer state dict. The local loader
# constructs it directly, so only the base configuration, VAE and scheduler are
# required from HunyuanVideo (not a second copy of all transformer weights).
hf download tencent/HunyuanVideo-1.5 --local-dir "$BASE" \
  --include 'vae/*' 'scheduler/*' 'transformer/480p_i2v/config.json'

hf download google/byt5-small --local-dir "$BASE/text_encoder/byt5-small"

GLYPH="$BASE/text_encoder/Glyph-SDXL-v2"
mkdir -p "$GLYPH/checkpoints" "$GLYPH/assets"
for rel in \
  checkpoints/byt5_model.pt \
  assets/color_idx.json \
  assets/multilingual_10-lang_idx.json
do
  curl --fail --location --retry 5 --continue-at - \
    --output "$GLYPH/$rel" \
    "https://modelscope.cn/models/AI-ModelScope/Glyph-SDXL-v2/resolve/master/$rel"
done

# FLUX Redux packages this same public SigLIP SO400M vision tower under the
# two subfolders expected by HunyuanVideo. Saving it in that layout avoids
# downloading the rest of the gated Redux repository.
SIGLIP_RAW="$WP/_siglip_raw"
SIGLIP_OUT="$BASE/vision_encoder/siglip"
hf download google/siglip-so400m-patch14-384 --local-dir "$SIGLIP_RAW"
SIGLIP_RAW="$SIGLIP_RAW" SIGLIP_OUT="$SIGLIP_OUT" "$FLASH/python" - <<'PY'
import os
from transformers import SiglipImageProcessor, SiglipVisionModel

source = os.environ["SIGLIP_RAW"]
target = os.environ["SIGLIP_OUT"]
SiglipVisionModel.from_pretrained(source).save_pretrained(
    os.path.join(target, "image_encoder"), safe_serialization=True
)
SiglipImageProcessor.from_pretrained(source).save_pretrained(
    os.path.join(target, "feature_extractor")
)
PY

echo "HY-WorldPlay dependencies ready under $WP"
touch "$WP/.r08_download_complete"
