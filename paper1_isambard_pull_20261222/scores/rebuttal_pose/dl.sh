source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/venv/bin/activate
export HF_HOME=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/hf
python - <<"PY"
from huggingface_hub import snapshot_download, hf_hub_download
for r in ["yyfz233/Pi3X","facebook/VGGT-1B"]:
    print(snapshot_download(r), flush=True)
print(hf_hub_download("LiheYoung/Depth-Anything","checkpoints/depth_anything_vitl14.pth",repo_type="space"), flush=True)
PY
