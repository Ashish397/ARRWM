"""Minimal pixel GAN for Paper 2: frozen-VGG orderless critic + R3GAN losses.

Replaces the overbuilt LADD pixel-GAN path (surrogate decoder, linear G
loss, RMS cap, mean/contrast projection, tiling, latent augmentation,
finite-difference R1) with a standard relativistic GAN.

Discriminator (feature design KEPT from ``model/ladd_pixel_features.py``):
  crop [-1, 1] -> clamp -> [0, 1] -> 'dcstd' (per-image DC removal + std
  normalisation) -> ImageNet normalisation -> frozen VGG16 relu1_2 / relu2_2
  at 3 scales (full, x2, x4 via the same [1,3,3,1]/8 anti-aliased stride-2
  downsample) -> ``LaddPixelStatHead`` (orderless [mean, std, covariance
  sketch] per tap -> LayerNorm -> Linear -> MLP) -> one logit per crop.
  Only the readout head is trainable.

Losses (R3GAN, Huang et al. 2024), real/fake paired by row:
  D:  mean softplus(D(fake) - D(real)) + R1 + R2
      R1 = gamma/2 * mean_i( ||grad_x D(real_i)||^2 )   (squared norm summed over C,H,W -- R3GAN's convention)
      R2 = gamma/2 * mean_i( ||grad_x D(fake_i)||^2 )
      exact autograd gradients w.r.t. the crops fed to D; ||.||^2 sums over
      channels and pixels, then divides by the number of PIXELS h*w.
  G:  mean softplus(D(real) - D(fake)); gradient reaches the fake pixels
      only (D params detached via ``functional_call``; real side no_grad).

No augmentation of any kind: crops are plain slices at locations shared by
each real/fake pair.

Dec-12 (user: "both DINO and VGG on the pixel GAN"): optional second frozen trunk, DINOv2 ViT-S/14
(``dino_enabled``). It sees the SAME crops (ImageNet-normalised [0,1] RGB, no dcstd so colour and contrast are
visible), cropped -- not resized -- to multiples of 14, and returns patch-token maps from a few blocks. A
spectral-norm conv head per block gives per-position logits, averaged -> one logit per crop.
Dec-13: the DINO branch is trained exactly like the VGG branch -- relativistic loss + exact R1 + R2 w.r.t. the crop
pixels (gradients through the frozen ViT), gamma ``dino_gamma`` (default = ``gamma``). Run 3 used a hinge loss here
instead: the DINO head met the hinge margin on every crop by step ~100 and then never updated again (zero D gradient
for 300+ steps) while the generator kept pushing against the now-fixed judge (constant -D(fake) gradient). The
relativistic loss has no dead zone, and R2 bounds the input gradient at the fakes -- i.e. exactly the generator's
gradient -- which addresses the Dec-12 review's concern (an unregularised RpGAN DINO gradient grew to ~20x VGG's).
Losses: D = VGG (RpGAN + R1 + R2) + DINO (RpGAN + R1 + R2); G = VGG RpGAN + dino_weight * DINO RpGAN.
Dec-13 (user: no precedent found for DINO + VGG together in diffusion distillation -> DINO only): ``vgg_enabled=False``
builds no VGG trunk or head at all; D = DINO (RpGAN + R1 + R2), G = dino_weight * DINO RpGAN.
With ``dino_enabled=False`` (default) everything is byte-identical to the VGG-only critic.
Dec-14 (user: unconditional D pulls every ride to the dataset scene mix -- parks in run 1, building panels in trees in
run 1d): ``cond_enabled`` adds a projection term on the patch head conditioned on a frozen pooled-VGG embedding of the
ride's REAL seed frames (+ scaled time since the seed), zero-initialised, plus a mismatched-context negative on every
row (D only). Design + review: scratchpad conddisc/PLAN.md; lit review ARRWM/reports/Conditional discriminators for
faithful rollouts.md. With ``cond_enabled=False`` (default) the code path is the old one (tested bit-identical).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from model.ladd_pixel_features import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    LaddPixelStatHead,
    _VGGTrunk,
)

__all__ = ["PixelGAN"]

DINO_LAYERS = (2, 5, 8, 11)          # ViT-S/14 has 12 blocks: features after blocks 3, 6, 9, 12


class _DinoTrunk(nn.Module):
    """Frozen DINOv2 ViT-S/14 (local hub repo + local weights; never downloads). ``[N, 3, h, w]`` ImageNet-normalised
    -> list of ``[N, 384, h/14, w/14]`` patch-token maps (final LayerNorm applied, as ``get_intermediate_layers``)."""

    def __init__(self, repo_dir: str, weights_path: str, layers: Sequence[int] = DINO_LAYERS):
        super().__init__()
        if not repo_dir or not weights_path:
            raise ValueError("PixelGAN DINO trunk needs dino_repo and dino_weights (local paths; no download)")
        net = torch.hub.load(str(repo_dir), "dinov2_vits14", source="local", pretrained=False)
        sd = torch.load(str(weights_path), map_location="cpu")
        net.load_state_dict(sd, strict=True)
        self.net = net
        self.layers = [int(i) for i in layers]
        self.patch = 14
        self.channels = int(net.embed_dim)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        hh, ww = (h // self.patch) * self.patch, (w // self.patch) * self.patch
        if (hh, ww) != (h, w):                       # centre crop to multiples of 14 (no resampling blur)
            t, l = (h - hh) // 2, (w - ww) // 2
            x = x[..., t:t + hh, l:l + ww]
        return list(self.net.get_intermediate_layers(x, n=self.layers, reshape=True, norm=True))


def _sdpa_math(enabled: bool):
    """Context: restrict scaled_dot_product_attention to the math kernel (double-backward capable) when enabled."""
    import contextlib
    if not enabled:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.MATH])


class DinoDHead(nn.Module):
    """Spectral-norm conv head per DINO block: 1x1 -> LReLU -> 3x3 -> LReLU -> 1x1 per-position logits, averaged over
    positions and blocks -> ``[N, 1]``. No batch statistics."""

    def __init__(self, channels: int, n_layers: int, dim: int = 256):
        super().__init__()
        if int(n_layers) < 1:
            raise ValueError("DinoDHead: need at least one DINO block (pixel_gan_dino_layers is empty)")
        sn = nn.utils.parametrizations.spectral_norm
        self.blocks = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(channels, dim, 1)), nn.LeakyReLU(0.2),
                          sn(nn.Conv2d(dim, dim, 3, padding=1)), nn.LeakyReLU(0.2),
                          sn(nn.Conv2d(dim, 1, 1)))
            for _ in range(int(n_layers))])

    def forward(self, maps: Sequence[torch.Tensor]) -> torch.Tensor:
        acc = 0.0
        for blk, m in zip(self.blocks, maps):
            acc = acc + blk(m.float()).mean(dim=(1, 2, 3))
        return (acc / float(len(self.blocks))).view(-1, 1)

VGG_TAPS = ("relu1_2", "relu2_2")


def dcstd(x: torch.Tensor, midpoint: float = 0.5, target_std: float = 0.2) -> torch.Tensor:
    """Same maths as ``LaddPixelFeatureSource._filter_input`` for
    ``input_filter='dcstd'`` (in [0, 1] units, midpoint 0.5, std 0.2):
    remove the per-image per-channel spatial mean, divide by the image's own
    std over all channels and pixels (unbiased, clamped at 1e-3), rescale."""
    xc = x - x.mean(dim=(-2, -1), keepdim=True)
    sd = xc.flatten(1).std(dim=1).clamp_min(1.0e-3).view(-1, 1, 1, 1)
    return xc / sd * target_std + midpoint


def downsample2x(x: torch.Tensor) -> torch.Tensor:
    """Same anti-aliased 2x downsample as the LADD multiscale path:
    separable [1,3,3,1]/8 blur, stride 2, reflect padding 1."""
    c = int(x.shape[1])
    k = x.new_tensor([1.0, 3.0, 3.0, 1.0]) / 8.0
    k = (k[:, None] * k[None, :]).view(1, 1, 4, 4).expand(c, 1, 4, 4)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k, stride=2, groups=c)


class PixelDHead(nn.Module):
    """Trainable discriminator head on frozen multi-scale VGG maps (ordered scale-major, tap-minor).

    * stat branch: ``LaddPixelStatHead`` (orderless mean / std / covariance sketch per map -> MLP -> 1 logit).
    * patch branch (optional, ``patch_taps``): per tap, GroupNorm -> conv3x3 -> LeakyReLU -> conv3x3 -> LeakyReLU
      -> conv1x1 -> per-position logits, averaged over positions and over (scale, tap). Weights are shared across
      scales (one conv stack per tap). Unlike the stat branch it keeps the spatial layout.
    Output: ``[N, 1]`` = stat + patch. No batch statistics anywhere (per-sample R1/R2 stay exact)."""

    def __init__(self, tap_channels: Sequence[int], tap_names: Sequence[str], scales: int, *, stat_proj: int = 32,
                 stat_hidden: int = 128, patch_taps: Sequence[str] = (), patch_dim: int = 256,
                 cond_ctx_dim: int = 0):
        super().__init__()
        self.n_taps = len(tap_channels)
        self.tap_names = list(tap_names)
        self.scales = int(scales)
        self.stat = LaddPixelStatHead(
            [int(c) for c in tap_channels] * self.scales, proj_dim=int(stat_proj), hidden_dim=int(stat_hidden),
            centered=True, signed_sqrt=True, seed=20260826,
        )
        bad = [t for t in patch_taps if t not in self.tap_names]
        if bad:
            raise ValueError(f"PixelDHead: patch taps {bad} are not VGG taps {self.tap_names}")
        self.patch_tap_idx = [self.tap_names.index(t) for t in patch_taps]
        convs = []
        for ti in self.patch_tap_idx:
            c = int(tap_channels[ti])
            convs.append(nn.Sequential(
                nn.GroupNorm(math.gcd(32, c), c), nn.Conv2d(c, patch_dim, 3, padding=1), nn.LeakyReLU(0.2),
                nn.Conv2d(patch_dim, patch_dim, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(patch_dim, 1, 1),
            ))
        self.patch = nn.ModuleList(convs)
        # Dec-14 CONDITIONAL term (cond_ctx_dim > 0; review of scratchpad PLAN.md): projection discriminator (Miyato &
        # Koyama 2018) on the patch branch. c = mapper([LayerNorm(v_ctx) ; offset]) (64-d), v_ctx = frozen pooled-VGG
        # embedding of the ride's REAL seed frames, offset = scaled time since the seed. Per patch tap t:
        # cond_t = <P_t GAP(h_t), c> / 8 with h_t the 256-d features before the final 1x1 conv (mean over positions of a
        # per-position projection == projection of the pooled features). P_t is ZERO-initialised, so at init
        # D(x|c) == the unconditional D exactly. Built under fork_rng so the global RNG stream is unchanged.
        self.cond_enabled = int(cond_ctx_dim) > 0
        if self.cond_enabled:
            if not len(self.patch):
                raise ValueError("PixelDHead: the conditional term needs patch taps (pixel_gan_patch_taps)")
            self.cond_dim = 64
            with torch.random.fork_rng(devices=[]):
                self.cond_norm = nn.LayerNorm(int(cond_ctx_dim))
                self.cond_mapper = nn.Sequential(nn.Linear(int(cond_ctx_dim) + 1, 256), nn.SiLU(),
                                                 nn.Linear(256, self.cond_dim))
                self.cond_proj = nn.ModuleList([nn.Linear(int(patch_dim), self.cond_dim) for _ in self.patch_tap_idx])
                for p_ in self.cond_proj:
                    nn.init.zeros_(p_.weight)
                    nn.init.zeros_(p_.bias)

    def cond_code(self, v_ctx: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """``v_ctx`` [N, Dc] (detached), ``offset`` [N] (scaled scalar) -> c [N, 64]."""
        x = torch.cat([self.cond_norm(v_ctx.float()), offset.float().view(-1, 1)], dim=1)
        return self.cond_mapper(x)

    def cond_logit(self, pooled: Sequence[torch.Tensor], c: torch.Tensor) -> torch.Tensor:
        """``pooled``: per (scale, patch tap) [N, patch_dim] pooled patch features (ordered scale-major) -> [N]."""
        acc = 0.0
        k_n = len(self.patch_tap_idx)
        for j, hp in enumerate(pooled):
            acc = acc + (self.cond_proj[j % k_n](hp) * c).sum(dim=1)
        return acc / (float(len(pooled)) * math.sqrt(float(self.cond_dim)))

    def forward(self, maps, cond: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, return_pooled: bool = False):
        out = self.stat(maps)
        if not self.cond_enabled:
            if len(self.patch):
                acc = 0.0
                for s_ in range(self.scales):
                    for k, ti in enumerate(self.patch_tap_idx):
                        acc = acc + self.patch[k](maps[s_ * self.n_taps + ti]).float().mean(dim=(1, 2, 3))
                out = out + (acc / float(self.scales * len(self.patch_tap_idx))).view(-1, 1)
            return out
        if cond is None:
            raise ValueError("PixelDHead: conditional head called without a condition")
        acc, pooled = 0.0, []
        for s_ in range(self.scales):
            for k, ti in enumerate(self.patch_tap_idx):
                h = self.patch[k][:-1](maps[s_ * self.n_taps + ti])          # same modules/keys as patch[k]
                acc = acc + self.patch[k][-1](h).float().mean(dim=(1, 2, 3))
                pooled.append(h.float().mean(dim=(2, 3)))
        out = out + (acc / float(self.scales * len(self.patch_tap_idx))).view(-1, 1)
        c = self.cond_code(*cond)
        out = out + self.cond_logit(pooled, c).view(-1, 1)
        if return_pooled:
            return out, pooled
        return out


class PixelGAN(nn.Module):
    def __init__(
        self,
        *,
        vgg_weights: Optional[str] = None,
        scales: int = 3,
        crop_hw: Tuple[int, int] = (192, 256),
        crops_per_image: int = 4,
        frames_per_clip: int = 5,
        gamma: float = 1.0,
        device: Optional[torch.device] = None,
        feature_extractor: Optional[nn.Module] = None,
        vgg_taps: Sequence[str] = VGG_TAPS,
        stat_proj: int = 32,
        stat_hidden: int = 128,
        patch_taps: Sequence[str] = (),
        patch_dim: int = 256,
        dino_enabled: bool = False,
        dino_repo: Optional[str] = None,
        dino_weights: Optional[str] = None,
        dino_layers: Sequence[int] = DINO_LAYERS,
        dino_head_dim: int = 256,
        dino_weight: float = 1.0,
        dino_gamma: Optional[float] = None,
        dino_trunk: Optional[nn.Module] = None,
        vgg_enabled: bool = True,
        cond_enabled: bool = False,
    ):
        """``feature_extractor`` is a test hook: any module mapping
        ``[N, 3, h, w] -> list of [N, C_l, h_l, w_l]`` with a
        ``tap_channels`` attribute. Default: frozen ImageNet VGG16 at
        relu1_2 + relu2_2, loaded from ``vgg_weights`` or the torch-hub
        cache (never downloads, never random-inits)."""
        super().__init__()
        if int(scales) < 1:
            raise ValueError(f"PixelGAN: scales must be >= 1; got {scales!r}.")
        self.scales = int(scales)
        self.crop_hw = (int(crop_hw[0]), int(crop_hw[1]))
        # every scale's input must be even so the stride-2 VGG tap is exact
        m = 2 ** self.scales
        if self.crop_hw[0] % m or self.crop_hw[1] % m:
            raise ValueError(f"PixelGAN: crop_hw {self.crop_hw} must be divisible by 2**scales = {m}.")
        self.crops_per_image = int(crops_per_image)
        self.frames_per_clip = int(frames_per_clip)
        self.gamma = float(gamma)

        self.vgg_enabled = bool(vgg_enabled)
        if not self.vgg_enabled and not bool(dino_enabled):
            raise ValueError("PixelGAN: vgg_enabled=False needs dino_enabled=True (no discriminator otherwise)")
        if bool(cond_enabled) and (not self.vgg_enabled or bool(dino_enabled) or not list(patch_taps)):
            raise ValueError("PixelGAN: cond_enabled needs the VGG branch with patch taps and no DINO branch")
        self.cond_enabled = False
        self.features = None
        self.head = None
        if self.vgg_enabled:
            if feature_extractor is None:
                feature_extractor = _VGGTrunk(tuple(vgg_taps), weights_path=str(vgg_weights or ""), pretrained=True)
            self.features = feature_extractor
            self.features.requires_grad_(False)
            self.features.eval()

            # 2026-12-11 (user: "more capacity"): configurable VGG taps (default still relu1_2+relu2_2), a wider
            # orderless statistics head, and an optional SPATIAL patch head on the deeper taps (sees layout, not
            # only statistics). D logit = stat logit + patch logit. Defaults reproduce the old head exactly.
            tap_names = list(getattr(self.features, "tap_names", list(vgg_taps)))
            # Dec-14 conditional D: context embedding = global-average-pooled DEEPEST VGG tap at every scale (same frozen
            # trunk and input normalisation as D), concatenated over scales.
            self.cond_enabled = bool(cond_enabled)
            self.n_taps = len(tap_names)
            if self.cond_enabled and int(self.features.tap_channels[-1]) != max(int(c_) for c_ in self.features.tap_channels):
                raise ValueError("PixelGAN cond: the context tap is the LAST VGG tap; it must be the deepest (order taps shallow->deep)")
            self.ctx_dim = self.scales * int(self.features.tap_channels[-1]) if self.cond_enabled else 0
            self.head = PixelDHead(
                [int(c) for c in self.features.tap_channels], tap_names, self.scales,
                stat_proj=int(stat_proj), stat_hidden=int(stat_hidden),
                patch_taps=[t for t in patch_taps], patch_dim=int(patch_dim),
                cond_ctx_dim=self.ctx_dim,
            )
        self.register_buffer("_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        # Dec-12: optional frozen DINOv2 trunk + spectral-norm head (``dino_trunk`` is a test hook like
        # ``feature_extractor``: any module mapping [N,3,h,w] -> list of [N,C,h',w'] with a ``channels`` attribute).
        self.dino_enabled = bool(dino_enabled)
        self.dino_weight = float(dino_weight)
        self.dino_gamma = float(gamma if dino_gamma is None else dino_gamma)
        self.dino = None
        self.dino_head = None
        if self.dino_enabled:
            if dino_trunk is None:
                dino_trunk = _DinoTrunk(str(dino_repo or ""), str(dino_weights or ""), dino_layers)
            self.dino = dino_trunk
            self.dino.requires_grad_(False)
            self.dino.eval()
            self.dino_head = DinoDHead(int(self.dino.channels), len(list(dino_layers)), dim=int(dino_head_dim))
        if device is not None:
            self.to(device)

    # ------------------------------------------------------------------
    def head_parameters(self):
        if self.dino_head is None:
            return self.head.parameters()
        if self.head is None:
            return list(self.dino_head.parameters())
        return list(self.head.parameters()) + list(self.dino_head.parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        if self.features is not None:
            self.features.eval()  # frozen VGG pinned to eval forever
        if self.dino is not None:
            self.dino.eval()  # frozen DINO pinned to eval forever
        return self

    # -- data ------------------------------------------------------------
    def frame_indices(self, n_frames: int) -> List[int]:
        """``frames_per_clip`` evenly spaced frame indices (all frames if fewer)."""
        n = min(self.frames_per_clip, int(n_frames))
        if n <= 1:
            return [0]
        return sorted(set(torch.linspace(0, n_frames - 1, n).round().long().tolist()))

    def crop_plan(self, b: int, f: int, h: int, w: int, generator: torch.Generator,
                  frames: Optional[Sequence[int]] = None) -> List[Tuple[int, int, int, int]]:
        """``[(clip, frame, top, left)]``: K random crop corners per selected
        (clip, frame). The same plan is applied to real and fake."""
        ch, cw = self.crop_hw
        if ch > h or cw > w:
            raise ValueError(f"PixelGAN: crop {self.crop_hw} larger than frame {(h, w)}.")
        frames = self.frame_indices(f) if frames is None else [int(i) for i in frames]
        n = b * len(frames) * self.crops_per_image
        dev = generator.device
        ys = torch.randint(0, h - ch + 1, (n,), generator=generator, device=dev).tolist()
        xs = torch.randint(0, w - cw + 1, (n,), generator=generator, device=dev).tolist()
        plan, i = [], 0
        for bi in range(b):
            for fi in frames:
                for _ in range(self.crops_per_image):
                    plan.append((bi, fi, ys[i], xs[i]))
                    i += 1
        return plan

    def sample_crops(self, real: torch.Tensor, fake: torch.Tensor, generator: torch.Generator,
                     frames: Optional[Sequence[int]] = None, return_plan: bool = False):
        """``real``/``fake``: ``[B, F, 3, H, W]`` in [-1, 1], row i paired with
        row i. Returns ``(real_crops, fake_crops)``, each ``[N, 3, h, w]``,
        N = B * frames * K, cut at identical locations. Crops are slices
        (views) stacked into one batch; the fake side keeps its graph."""
        if real.shape != fake.shape or real.dim() != 5 or int(real.shape[2]) != 3:
            raise ValueError(f"PixelGAN.sample_crops: need matching [B, F, 3, H, W]; got {tuple(real.shape)} / {tuple(fake.shape)}.")
        b, f, _, h, w = (int(s) for s in real.shape)
        ch, cw = self.crop_hw
        plan = self.crop_plan(b, f, h, w, generator, frames=frames)
        rc = torch.stack([real[bi, fi, :, y:y + ch, x:x + cw] for bi, fi, y, x in plan])
        fc = torch.stack([fake[bi, fi, :, y:y + ch, x:x + cw] for bi, fi, y, x in plan])
        if return_plan:
            return rc, fc, plan
        return rc, fc

    # -- discriminator ---------------------------------------------------
    def _feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = (x.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        x = dcstd(x)
        x = (x - self._mean) / self._std
        maps = list(self.features(x))
        for _ in range(1, self.scales):
            x = downsample2x(x)
            maps += list(self.features(x))
        return maps

    def logits(self, x: torch.Tensor, head_params: Optional[Dict[str, torch.Tensor]] = None,
               cond: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, extras: bool = False):
        """``[N, 3, h, w]`` in [-1, 1] -> ``[N]``. fp32, autocast off. ``cond`` = (v_ctx [N, ctx_dim], offset [N]) for the
        conditional head; ``extras`` also returns (pooled patch features, detached context-space vector of x)."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            maps = self._feature_maps(x)
            if not self.cond_enabled:
                if head_params is None:
                    out = self.head(maps)
                else:
                    out = functional_call(self.head, head_params, (maps,))
                return out.reshape(-1)
            kw = {"cond": cond, "return_pooled": True}
            if head_params is None:
                out, pooled = self.head(maps, **kw)
            else:
                out, pooled = functional_call(self.head, head_params, (maps,), kw)
            if extras:
                return out.reshape(-1), pooled, self._ctx_vec(maps).detach()
        return out.reshape(-1)

    # -- conditional D (Dec-14) -------------------------------------------
    def _ctx_vec(self, maps: Sequence[torch.Tensor]) -> torch.Tensor:
        """Pooled deepest tap at every scale -> [N, ctx_dim]."""
        return torch.cat([maps[s_ * self.n_taps + self.n_taps - 1].float().mean(dim=(2, 3))
                          for s_ in range(self.scales)], dim=1)

    @torch.no_grad()
    def context_embedding(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames`` [B, F, 3, H, W] in [-1, 1] (real seed frames, decoded with true context) -> v_ctx [B, ctx_dim]:
        the same frozen-VGG path as D (dcstd, ImageNet norm, all scales), pooled deepest tap, mean over frames.
        One frame at a time, fp32 (memory)."""
        b, f = int(frames.shape[0]), int(frames.shape[1])
        out = []
        with torch.autocast(device_type=frames.device.type, enabled=False):
            for bi in range(b):
                acc = 0.0
                for fi in range(f):
                    acc = acc + self._ctx_vec(self._feature_maps(frames[bi, fi:fi + 1]))
                out.append(acc / float(f))
        return torch.cat(out, dim=0)

    def dino_logits(self, x: torch.Tensor, double_backward: bool = False) -> torch.Tensor:
        """``[N, 3, h, w]`` in [-1, 1] -> ``[N]`` DINO-branch logits. fp32, autocast off.
        ``double_backward``: the R1/R2 pass differentiates through the ViT twice; the fused SDPA kernels (flash /
        memory-efficient) have no double backward, so attention runs on the plain math kernel (same function)."""
        with torch.autocast(device_type=x.device.type, enabled=False), _sdpa_math(double_backward):
            x = (x.float().clamp(-1.0, 1.0) + 1.0) * 0.5
            x = (x - self._mean) / self._std
            out = self.dino_head(self.dino(x))
        return out.reshape(-1)

    def _grad_penalty(self, grad: torch.Tensor, gamma: Optional[float] = None) -> torch.Tensor:
        # R3GAN convention (brownvc/R3GAN Trainer.py): ||grad||^2 SUMMED over channels and pixels per image, then
        # (gamma/2) x batch mean. No division by resolution, so gamma means the same as in the paper.
        g = self.gamma if gamma is None else float(gamma)
        return 0.5 * g * grad.float().pow(2).flatten(1).sum(1).mean()

    def d_loss(self, real_crops: torch.Tensor, fake_crops: torch.Tensor,
               cond: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
               cond_wrong: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, mis_weight: float = 1.0,
               wrong_same_group: Optional[torch.Tensor] = None):
        """Relativistic D loss + R1 (real) + R2 (fake), exact gradients.
        Inputs are detached here, so no gradient reaches the generator.
        Conditional D (Dec-14): real and fake of a row share ``cond``. ``cond_wrong`` (another ride's context, same
        offset) adds the mismatch term mis_weight * softplus(D(real|wrong) - D(real|own)) on EVERY row; the
        unconditional logits cancel exactly, so it is computed from the conditional parts only (no extra VGG pass)."""
        if real_crops.shape != fake_crops.shape:
            raise ValueError("PixelGAN.d_loss: real/fake crops must be paired (same shape).")
        if self.cond_enabled and cond is None:
            raise ValueError("PixelGAN.d_loss: conditional D needs cond")
        vgg_logs = {}
        loss = real_crops.new_zeros((), dtype=torch.float32)
        if self.head is not None:
            real = real_crops.detach().requires_grad_(True)
            fake = fake_crops.detach().requires_grad_(True)
            if self.cond_enabled:
                d_real, pooled_r, vec_r = self.logits(real, cond=cond, extras=True)
                d_fake, _, vec_f = self.logits(fake, cond=cond, extras=True)
            else:
                d_real = self.logits(real)
                d_fake = self.logits(fake)
            adv = F.softplus(d_fake - d_real).mean()
            # each logit depends only on its own crop, so grad of the sum gives
            # the per-crop input gradients
            g_real, g_fake = torch.autograd.grad(d_real.sum() + d_fake.sum(), (real, fake), create_graph=True)
            r1 = self._grad_penalty(g_real)
            r2 = self._grad_penalty(g_fake)
            loss = adv + r1 + r2
            vgg_logs = {"d_real": d_real.detach().mean().item(), "d_fake": d_fake.detach().mean().item(),
                        "d_adv": adv.detach().item(), "r1": r1.detach().item(), "r2": r2.detach().item()}
            if self.cond_enabled:
              with torch.autocast(device_type=real.device.type, enabled=False):
                c_own = self.head.cond_code(*cond)
                cl_own = self.head.cond_logit(pooled_r, c_own)
                vgg_logs["cond_abs"] = cl_own.detach().abs().mean().item()
                vgg_logs["uncond_abs"] = (d_real.detach() - cl_own.detach()).abs().mean().item()
                # copy trip-wire: how much closer (cosine, context space) the fakes sit to the seed than the reals do
                v = cond[0].float()
                hug = F.cosine_similarity(vec_f, v, dim=1) - F.cosine_similarity(vec_r, v, dim=1)
                vgg_logs["ctx_hug_gap"] = hug.mean().item()
                if cond_wrong is not None:
                    cl_wrong = self.head.cond_logit(pooled_r, self.head.cond_code(*cond_wrong))
                    mis = F.softplus(cl_wrong - cl_own).mean()
                    loss = loss + float(mis_weight) * mis
                    right = (cl_own.detach() > cl_wrong.detach()).float()
                    vgg_logs["cond_mis"] = mis.detach().item()
                    vgg_logs["cond_acc"] = right.mean().item()
                    sg = (wrong_same_group if wrong_same_group is not None
                          else torch.zeros_like(right)).float().to(right.device)
                    vgg_logs["cond_acc_within_sum"] = (right * sg).sum().item()      # trainer: sum / n
                    vgg_logs["cond_within_n"] = sg.sum().item()
                    vgg_logs["cond_acc_cross_sum"] = (right * (1 - sg)).sum().item()
                    vgg_logs["cond_cross_n"] = (1 - sg).sum().item()
                    vgg_logs["cond_mis_valid"] = 1.0
                else:          # no partner (first step only): accuracy keys omitted (validity is step-wide)
                    for k_ in ("cond_within_n", "cond_cross_n", "cond_mis_valid"):
                        vgg_logs[k_] = 0.0
        dino_logs = {}
        if self.dino_head is not None:
            # one ViT call for real + fake (one power-iteration step, same sigma for both halves); R1/R2 exactly as the
            # VGG branch: per-crop input gradients through the frozen ViT (each logit depends only on its own crop)
            n = int(real_crops.shape[0])
            xin = torch.cat([real_crops.detach(), fake_crops.detach()], dim=0).requires_grad_(True)
            dd = self.dino_logits(xin, double_backward=True)
            dd_real, dd_fake = dd[:n], dd[n:]
            adv_dino = F.softplus(dd_fake - dd_real).mean()
            (g_dd,) = torch.autograd.grad(dd.sum(), xin, create_graph=True)
            r1_dino = self._grad_penalty(g_dd[:n], self.dino_gamma)
            r2_dino = self._grad_penalty(g_dd[n:], self.dino_gamma)
            loss = loss + adv_dino + r1_dino + r2_dino
            dino_logs = {"dino_d_real": dd_real.detach().mean().item(), "dino_d_fake": dd_fake.detach().mean().item(),
                         "dino_d_adv": adv_dino.detach().item(), "dino_r1": r1_dino.detach().item(),
                         "dino_r2": r2_dino.detach().item()}
        logs = {"d_loss": loss.detach().item(), **vgg_logs, **dino_logs}
        return loss, logs

    # -- generator -------------------------------------------------------
    def g_loss(self, real_crops: torch.Tensor, fake_crops: torch.Tensor,
               cond: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        """Relativistic G loss. Gradient flows into ``fake_crops`` only. Conditional D: both sides use ``cond``."""
        if real_crops.shape != fake_crops.shape:
            raise ValueError("PixelGAN.g_loss: real/fake crops must be paired (same shape).")
        if self.cond_enabled and cond is None:
            raise ValueError("PixelGAN.g_loss: conditional D needs cond")
        self._last_g_parts = None
        logs = {}
        loss = None
        if self.head is not None:
            frozen = {k: v.detach() for k, v in self.head.named_parameters()}
            ckw = {"cond": cond} if self.cond_enabled else {}
            with torch.no_grad():
                d_real = self.logits(real_crops.detach(), frozen, **ckw)
            d_fake = self.logits(fake_crops, frozen, **ckw)
            loss = F.softplus(d_real - d_fake).mean()
            logs = {
                "g_loss": loss.detach().item(),
                "d_real": d_real.mean().item(),
                "d_fake": d_fake.detach().mean().item(),
            }
        if self.dino_head is not None:
            # D params frozen for the generator pass via requires_grad (spectral-norm parametrisations + eval mode, so
            # the power iteration is not advanced by the G pass); gradient reaches the fake pixels only.
            prev = [p.requires_grad for p in self.dino_head.parameters()]
            was_training = self.dino_head.training
            self.dino_head.requires_grad_(False)
            self.dino_head.eval()
            try:
                with torch.no_grad():
                    dd_real = self.dino_logits(real_crops.detach())
                dd_fake = self.dino_logits(fake_crops)
            finally:
                for p, r in zip(self.dino_head.parameters(), prev):
                    p.requires_grad_(r)
                self.dino_head.train(was_training)
            g_dino = F.softplus(dd_real - dd_fake).mean()                             # relativistic, as VGG
            logs.update({"dino_g_loss": g_dino.detach().item(),
                         "dino_g_d_real": dd_real.mean().item(), "dino_g_d_fake": dd_fake.detach().mean().item()})
            if loss is None:                                   # DINO only (vgg_enabled=False)
                loss = self.dino_weight * g_dino
            else:
                logs["g_loss_vgg"] = loss.detach().item()
                # per-branch weighted terms (graph-carrying) for the trainer's gradient telemetry
                self._last_g_parts = {"vgg": loss, "dino": self.dino_weight * g_dino}
                loss = loss + self.dino_weight * g_dino
            logs["g_loss"] = loss.detach().item()
        return loss, logs
