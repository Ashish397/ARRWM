"""Isambard copy of the Ego4D recorded-action extraction (Dec-10). Recipe = grids/eval/panel32_seed_bundles.py pca_action
(CoTracker3 offline 10x10 -> pca_raw -> tanh/PCA_SCALES; dims 0/1), on each later 12-frame chunk of the panel source video
sampled like the panel stream (20 fps from the first target timestamp, scale-to-cover + centre-crop 832x480)."""
import json, subprocess, sys, numpy as np, torch
from pathlib import Path
L = json.load(open(sys.argv[1])); SRC = Path(sys.argv[2]); OUT = sys.argv[3]
PCA_SCALES = np.asarray([93.7, 57.7, 22.5, 21.2, 18.1, 14.5, 12.6, 10.8], dtype=np.float64)
blob = torch.load('/scratch/u6ye/as1748.u6ye/ARRWM/code_release/preprocessing/checkpoints/pca_basis.pt', map_location='cpu', weights_only=False)
mean = torch.as_tensor(np.asarray(blob['pca_mean']), device='cuda', dtype=torch.float32)
comp = torch.as_tensor(np.asarray(blob['pca_comp']).T, device='cuda', dtype=torch.float32)
scales = torch.as_tensor(PCA_SCALES, device='cuda', dtype=torch.float32)
cot = torch.hub.load('/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/torch_home/hub/facebookresearch_co-tracker_main', 'cotracker3_offline', source='local').to('cuda').eval()
def pca_action(frames):
    video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).unsqueeze(0).to('cuda', dtype=torch.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type='cuda', enabled=True):
        tracks, visibility = cot(video, grid_size=10)
    motion = (tracks[:, 1:] - tracks[:, :-1]).mean(dim=1).squeeze(0)
    raw = (motion[:, :2].reshape(1, 200).float() - mean) @ comp
    return torch.tanh(raw[:, :8] / scales)[0][:2].float().cpu().tolist()
seeds = {r['context_id']: r['bundle'] for r in json.load(open('/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/bundles/panel32_seed_bundles_isb.json'))['rows']}
out, info = {}, {}
for cid, v in L.items():
    nfr = 33 + 12 * 80
    cmd = ['ffmpeg', '-loglevel', 'error', '-ss', f"{v['t0']:.4f}", '-i', str(SRC / v['file']), '-vf',
           'fps=20,scale=832:480:force_original_aspect_ratio=increase,crop=832:480', '-frames:v', str(nfr), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    fr = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(-1, 480, 832, 3)
    acts = [pca_action(fr[33 + 12 * (c - 3): 33 + 12 * (c - 2)]) for c in range(3, 83) if 33 + 12 * (c - 2) <= len(fr)]
    sd = [pca_action(fr[s:e]) for s, e in ((0, 9), (9, 21), (21, 33))]
    bs = torch.load(seeds[cid], map_location='cpu', weights_only=False)['seed_actions'].numpy().tolist()
    out[cid] = acts; info[cid] = dict(n=len(acts), seed_recomputed=np.round(sd, 3).tolist(), seed_bundle=np.round(bs, 3).tolist())
    print(cid, info[cid], flush=True)
json.dump({'actions': out, 'info': info}, open(OUT, 'w'))
