export HF_HOME=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/hf HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python
$PY - <<PYEOF
from huggingface_hub import snapshot_download
for r,v in [("PekingU/rtdetr_r50vd","df939e661d8c52e80608d1ec566561aabd25a4e7"),("timm/vit_small_patch14_dinov2.lvd142m","4610ca143709d58a633b6397a74412c2c3842454"),("Qwen/Qwen3-VL-8B-Instruct","0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")]:
    p=snapshot_download(r,revision=v); print("OK",r,p,flush=True)
PYEOF
echo DL_DONE
