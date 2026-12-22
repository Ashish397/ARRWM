#!/usr/bin/env python3
"""Camera-pose estimation on generated rollouts (rebuttal C1). Inference only.

For each video: drop the model's context frames, resample the generated frames in time to a fixed rate
(megasam 16 fps; pi3x / vggt 8 fps), run the estimator, and save per-frame camera-to-world poses (OpenCV:
x right, y down, z forward) plus the per-frame median depth in the same units, to raw/<est>/<key>.npz.
Decoding to verdicts happens separately (pose_decode.py, CPU).

Usage: pose_run.py --est {pi3x,vggt,megasam} --list videos.csv --shard I --nshard N --root /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

FPS_T = {'megasam': 16.0, 'pi3x': 8.0, 'vggt': 8.0}
FF_W = 518  # feed-forward input width (VGGT convention; height a multiple of 14)


def load_frames(path, ctx, f_t):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    frames = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= ctx:
            frames.append(f[..., ::-1])  # RGB
        i += 1
    cap.release()
    G = len(frames)
    if G < 2:
        raise RuntimeError(f'only {G} generated frames')
    dur = (G - 1) / fps
    n = int(np.floor(dur * f_t + 1e-6)) + 1
    idx = [min(G - 1, int(round(k / f_t * fps))) for k in range(n)]
    t = np.arange(n) / f_t
    return [frames[j] for j in idx], t, fps, G


def to_ff_tensor(frames):
    h, w = frames[0].shape[:2]
    H = int(round(h * FF_W / w / 14.0)) * 14
    out = [cv2.resize(f, (FF_W, H), interpolation=cv2.INTER_AREA) for f in frames]
    x = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255.0
    return x


class Pi3XEst:
    def __init__(self, root):
        sys.path.insert(0, str(root / 'src/Pi3'))
        from pi3.models.pi3x import Pi3X
        self.m = Pi3X.from_pretrained('yyfz233/Pi3X').eval()
        self.m.disable_multimodal()
        self.m = self.m.cuda()

    @torch.no_grad()
    def __call__(self, frames):
        x = to_ff_tensor(frames).cuda()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            r = self.m(x[None])
        c2w = r['camera_poses'][0].float().cpu().numpy()
        z = r['local_points'][0, ..., 2].float()
        dmed = torch.stack([zz[zz > 0].median() if (zz > 0).any() else zz.new_tensor(float('nan')) for zz in z])
        return dict(c2w=c2w, dmed=dmed.cpu().numpy(), H=x.shape[-2], W=x.shape[-1])


class VGGTEst:
    def __init__(self, root):
        sys.path.insert(0, str(root / 'src/vggt'))
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        self.p2e = pose_encoding_to_extri_intri
        self.m = VGGT.from_pretrained('facebook/VGGT-1B').eval().cuda()

    @torch.no_grad()
    def __call__(self, frames):
        x = to_ff_tensor(frames).cuda()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            r = self.m(x)
        ext, intr = self.p2e(r['pose_enc'].float(), x.shape[-2:])
        w2c = np.tile(np.eye(4), (ext.shape[1], 1, 1))
        w2c[:, :3, :4] = ext[0].cpu().numpy()
        c2w = np.linalg.inv(w2c)
        d = r['depth'][0, ..., 0].float()
        dmed = torch.stack([dd[dd > 0].median() if (dd > 0).any() else dd.new_tensor(float('nan')) for dd in d])
        return dict(c2w=c2w, dmed=dmed.cpu().numpy(), focal=intr[0, :, 0, 0].cpu().numpy(), H=x.shape[-2], W=x.shape[-1])


class MegaSaMEst:
    """Upstream MegaSaM camera tracking (DROID-style BA + mono-depth prior, focal optimised by its own rule).
    Deviation from upstream: no UniDepth (xformers/aarch64); the Depth-Anything disparity is used unaligned
    (scale 1, shift 0, normalised as upstream) and the focal is initialised at a fixed 70 deg horizontal FOV."""
    FOV0 = 70.0

    def __init__(self, root):
        ms = root / 'src/mega-sam'
        sys.path.insert(0, str(ms / 'base/droid_slam'))
        sys.path.insert(0, str(ms / 'Depth-Anything'))
        from depth_anything.dpt import DPT_DINOv2
        from depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize
        from torchvision.transforms import Compose
        cwd = os.getcwd()
        os.chdir(root / 'torch_home/hub/..')  # DPT_DINOv2(localhub=True) loads 'torchhub/facebookresearch_dinov2_main'
        if not Path('torchhub').exists():
            os.symlink('hub', 'torchhub')
        self.da = DPT_DINOv2(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024], localhub=True)
        os.chdir(cwd)
        ck = next((root / 'hf/hub/spaces--LiheYoung--Depth-Anything/snapshots').glob('*/checkpoints/depth_anything_vitl14.pth'))
        self.da.load_state_dict(torch.load(ck, map_location='cpu'), strict=True)
        self.da = self.da.cuda().eval()
        self.tf = Compose([Resize(width=768, height=768, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                                  resize_method='upper_bound', image_interpolation_method=cv2.INTER_CUBIC),
                           NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), PrepareForNet()])
        self.weights = str(ms / 'checkpoints/megasam_final.pth')

    @torch.no_grad()
    def disp(self, f):
        h, w = f.shape[:2]
        im = torch.from_numpy(self.tf({'image': f / 255.0})['image']).unsqueeze(0).cuda()
        d = self.da(im)
        d = torch.nn.functional.interpolate(d[None], (h, w), mode='bilinear', align_corners=False)[0, 0]
        return d.float().cpu().numpy()

    def __call__(self, frames):
        from droid import Droid
        import torch.nn.functional as F
        h0, w0 = frames[0].shape[:2]
        h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
        small = [cv2.resize(f, (w1, h1), interpolation=cv2.INTER_AREA) for f in frames]
        disps = [cv2.resize(self.disp(f), (w1, h1), interpolation=cv2.INTER_NEAREST_EXACT) for f in small]
        norm = np.percentile(np.array(disps), 98) / 2.0
        ff = w1 / (2 * np.tan(np.radians(self.FOV0 / 2)))
        K = torch.as_tensor([ff, ff, w1 / 2.0, h1 / 2.0]).float()
        hc, wc = h1 - h1 % 8, w1 - w1 % 8

        def stream():
            for t, (im, dp) in enumerate(zip(small, disps)):
                depth = np.clip(1.0 / ((1.0 / norm) * dp), 1e-4, 1e4)
                depth[depth < 1e-2] = 0.0
                img = torch.as_tensor(np.ascontiguousarray(im[..., ::-1]))[:hc, :wc].permute(2, 0, 1)  # BGR like cv2.imread
                d = torch.as_tensor(depth)[:hc, :wc].float()
                yield t, img[None], d, K.clone(), torch.ones_like(d)

        args = argparse.Namespace(weights=self.weights, buffer=len(frames) + 8, image_size=[hc, wc], disable_vis=True,
                                  beta=0.3, filter_thresh=2.0, warmup=8, keyframe_thresh=2.0, frontend_thresh=12.0,
                                  frontend_window=25, frontend_radius=2, frontend_nms=1, stereo=False, depth=False,
                                  upsample=False, backend_thresh=16.0, backend_radius=2, backend_nms=3)
        droid = Droid(args)
        for t, img, d, intr, m in stream():
            droid.track(t, img, d, intrinsics=intr, mask=m)
        droid.track_final(t, img, d, intrinsics=intr, mask=m)
        traj, depth_est, _ = droid.terminate(stream(), _opt_intr=True, full_ba=True, scene_name=None)
        from lietorch import SE3
        c2w = SE3(torch.as_tensor(traj).float()).inv().matrix().double().numpy()
        dmed = np.array([np.median(dd[dd > 0]) if (dd > 0).any() else np.nan for dd in depth_est])
        focal = float(droid.video.intrinsics[0, 0].item() * 8.0)
        n_kf = int(droid.video.counter.value)
        del droid
        torch.cuda.empty_cache()
        if c2w.shape[0] != len(frames):
            raise RuntimeError(f'megasam returned {c2w.shape[0]} poses for {len(frames)} frames')
        return dict(c2w=c2w, dmed=dmed, focal=focal, n_kf=n_kf, H=hc, W=wc)


EST = {'pi3x': Pi3XEst, 'vggt': VGGTEst, 'megasam': MegaSaMEst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--est', required=True, choices=list(EST))
    ap.add_argument('--list', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--root', default='/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose')
    ap.add_argument('--deadline', type=float, default=0, help='unix time; stop starting new videos after it')
    a = ap.parse_args()
    root = Path(a.root)
    out = root / 'out/raw' / a.est
    out.mkdir(parents=True, exist_ok=True)
    rows = [l.strip().split(',') for l in open(a.list) if l.strip() and not l.startswith('model,')]
    rows = rows[a.shard::a.nshard]
    t0 = time.time()
    est = EST[a.est](root)
    print(f'[{a.est} shard {a.shard}/{a.nshard}] {len(rows)} videos, model load {time.time() - t0:.1f}s', flush=True)
    for i, (model, w, d, path, ctx) in enumerate(rows):
        if a.deadline and time.time() > a.deadline:
            print('deadline reached, stopping', flush=True)
            break
        key = f'{model}_r{int(w):02d}_{d}'
        fn = out / f'{key}.npz'
        if fn.exists():
            continue
        t1 = time.time()
        meta = dict(model=model, window=int(w), dir=d, path=path, ctx=int(ctx), f_t=FPS_T[a.est])
        try:
            frames, t, fps, G = load_frames(path, int(ctx), FPS_T[a.est])
            meta.update(fps=fps, gen_frames=G, n_frames=len(frames))
            r = est(frames)
            meta.update(r)
            meta['status'] = 'ok'
            meta['t'] = t
        except Exception as e:  # noqa: BLE001 - every failure is recorded, never dropped
            meta['status'] = 'crash'
            meta['err'] = (type(e).__name__ + ': ' + str(e))[:300]
            traceback.print_exc()
            torch.cuda.empty_cache()
        meta['runtime'] = time.time() - t1
        np.savez(fn, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in meta.items()})
        print(f'{i + 1}/{len(rows)} {key} {meta["status"]} {meta["runtime"]:.1f}s', flush=True)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
