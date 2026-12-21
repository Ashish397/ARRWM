"""ForwardNoiser — learned 1-step causal-AR-noise (CARN) increment.

Trained to map rollout-1 chunks (CARN level n) to rollout-2 chunks (CARN
level n+1) at the same temporal position. At inference time it's applied
iteratively to GT chunks to synthesize "GT noised to CARN level k", which
the online real_score's aux-teacher pass consumes as its input
distribution. This replaces the v21 alt-head's failed
"alt(noise(GT)) ≈ GT" application path (causal_AR_dir_rms=0 across v21-v28).

Design notes
------------
- Dedicated network (NOT sharing fake_score's backbone). Backbone shared
  with fake_score is trained as a STUDENT-DISTRIBUTION DENOISER; feeding
  it clean GT for forward-noising is OOD and the alt-head projection
  can't override the backbone's prior. A separate small net avoids the
  distributional fight entirely.

- CARN-step conditioning via FiLM (scale + shift per block). The forward
  noiser knows what step it's noising up FROM, so it can learn step-
  dependent drift (probably non-linear over training).

- 3D ConvNet (NOT a transformer) because: (1) the task is highly local
  (local AR-noise increment), (2) much smaller param count than a
  transformer of equivalent receptive field, (3) factorized spatial+
  temporal kernels keep compute manageable.

- Default capacity (~30M params) at hidden_dim=512, 4 blocks. Adjustable
  via config.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SinusoidalEmbedding(nn.Module):
    """Sinusoidal positional embedding for an integer step value."""

    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(
                f"_SinusoidalEmbedding dim must be even; got {dim}."
            )
        self.dim = dim

    def forward(self, step: torch.Tensor) -> torch.Tensor:
        # step: [B] long; returns [B, dim].
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half, device=step.device, dtype=torch.float32)
            / half
        )
        args = step.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class _CARNStepConditioning(nn.Module):
    """Map CARN-step int → per-block FiLM (scale, shift) modulation."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.embed = _SinusoidalEmbedding(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
        )

    def forward(self, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(step)
        # The sinusoidal embedding always returns fp32 for numerical
        # stability of the sin/cos math. The MLP's dtype may have been
        # set externally (e.g. trainer cast to bf16 to match the rest
        # of the model). Cast emb to match the MLP's input dtype so
        # matmul doesn't fail with mixed-precision tensors.
        mlp_dtype = self.mlp[0].weight.dtype
        if emb.dtype != mlp_dtype:
            emb = emb.to(dtype=mlp_dtype)
        out = self.mlp(emb)
        scale, shift = out.chunk(2, dim=-1)
        return scale, shift


class _ResBlock3D(nn.Module):
    """Factorized 3D residual block: spatial 1x3x3 conv + temporal 3x1x1
    conv + FiLM modulation. Smaller than a full 3x3x3 block, with
    comparable receptive field for local AR-noise increment learning."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv_spatial = nn.Conv3d(
            channels, channels, kernel_size=(1, 3, 3),
            padding=(0, 1, 1),
        )
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv_temporal = nn.Conv3d(
            channels, channels, kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
        )
        self.norm3 = nn.GroupNorm(8, channels)
        self.conv_out = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, C, F, H, W]
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv_spatial(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv_temporal(h)
        # FiLM modulation. scale/shift: [B, C]; broadcast across F,H,W.
        h = self.norm3(h)
        s = scale.view(scale.shape[0], scale.shape[1], 1, 1, 1)
        b = shift.view(shift.shape[0], shift.shape[1], 1, 1, 1)
        h = h * (1.0 + s) + b
        h = F.silu(h)
        h = self.conv_out(h)
        return x + h


class ForwardNoiser(nn.Module):
    """Learned one-step CARN forward-noiser.

    Args:
        latent_channels: number of input/output latent channels (16 for
            Wan2.1 VAE latents).
        hidden_dim: internal feature dimension. Default 512.
        num_blocks: number of residual blocks. Default 4.
        max_carn_step: max CARN step value the conditioning embedding
            supports. Default 16 (covers rollouts up to 16 AR steps).

    Input:  ``[B, F, C, H, W]`` latents at CARN level n + ``carn_step``
            int (the n that the input represents).
    Output: ``[B, F, C, H, W]`` latents at CARN level n+1.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        max_carn_step: int = 16,
    ):
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.max_carn_step = int(max_carn_step)
        self.in_proj = nn.Conv3d(
            self.latent_channels, self.hidden_dim, kernel_size=1,
        )
        # Independent CARN conditioning per block (each block gets its
        # own scale/shift). Cheap (just embeddings).
        self.carn_cond = nn.ModuleList([
            _CARNStepConditioning(dim=128, hidden_dim=self.hidden_dim)
            for _ in range(self.num_blocks)
        ])
        self.blocks = nn.ModuleList([
            _ResBlock3D(channels=self.hidden_dim)
            for _ in range(self.num_blocks)
        ])
        self.out_norm = nn.GroupNorm(8, self.hidden_dim)
        self.out_proj = nn.Conv3d(
            self.hidden_dim, self.latent_channels, kernel_size=1,
        )
        # Zero-init the output projection so at init the noiser is the
        # identity (no noise added). This makes early-training behaviour
        # well-conditioned: F(x, 0) ≈ x.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        x: torch.Tensor,
        carn_step: torch.Tensor,
        residual: bool = True,
    ) -> torch.Tensor:
        """Apply 1-step CARN forward noising.

        Args:
            x: ``[B, F, C, H, W]`` latents at CARN level n.
            carn_step: ``[B]`` long tensor of CARN level n (= the step
                BEING noised up FROM; output is at n+1).
            residual: when True (default) returns ``x + delta`` where
                ``delta`` is the learned increment. With zero-init
                ``out_proj`` and ``residual=True``, the noiser starts as
                identity. When False, returns ``delta`` only (the raw
                increment; useful for diagnostics).
        """
        if x.dim() != 5:
            raise ValueError(
                f"ForwardNoiser expects 5D input [B,F,C,H,W]; got {x.shape}"
            )
        if carn_step.dim() != 1 or carn_step.shape[0] != x.shape[0]:
            raise ValueError(
                f"carn_step must be [B] matching x.shape[0]={x.shape[0]}; "
                f"got {carn_step.shape}"
            )
        # Clamp carn_step to embedding range.
        carn_step = carn_step.clamp(0, self.max_carn_step)
        # Match input dtype to module dtype at the boundary so Conv3d
        # bias / weight matmuls don't fail under mixed precision. The
        # rest of the model runs in bf16; the trainer casts this module
        # to bf16 during DDP wrap. Cast input accordingly, do the work,
        # then cast the residual back to the input dtype.
        in_dtype = x.dtype
        module_dtype = self.in_proj.weight.dtype
        x_cast = x.to(dtype=module_dtype) if in_dtype != module_dtype else x
        # Reshape to [B, C, F, H, W] for 3D convs.
        h = x_cast.permute(0, 2, 1, 3, 4).contiguous()
        h = self.in_proj(h)
        _ckpt = bool(getattr(self, "grad_checkpoint", False)) and torch.is_grad_enabled()
        for i, block in enumerate(self.blocks):
            scale, shift = self.carn_cond[i](carn_step)
            if _ckpt:
                # 2026-12-11 memory: recompute the block in backward (GroupNorm/conv/SiLU, no RNG -> exact).
                from torch.utils.checkpoint import checkpoint as _cp
                h = _cp(block, h, scale, shift, use_reentrant=False)
            else:
                h = block(h, scale, shift)
        h = self.out_norm(h)
        h = F.silu(h)
        delta = self.out_proj(h)
        # Back to [B, F, C, H, W] and to input dtype for residual add.
        delta = delta.permute(0, 2, 1, 3, 4).contiguous()
        if delta.dtype != in_dtype:
            delta = delta.to(dtype=in_dtype)
        if residual:
            return x + delta
        return delta


class StatsCARN(nn.Module):
    """CARN v2 reverse operator (2026-12-07, opt-in ``reverse_noiser_arch=stats``).

    Learns the per-step causal drift of the latent STATISTICS (one extra self-generated chunk in the history:
    rollout entered with 2 real seed chunks vs 3) and removes it. Per frame it reads the per-channel spatial mean
    mu and log-std of the chunk and predicts a per-channel log-scale s, a per-channel shift b and a channel-mixing
    matrix dA (colour), then applies

        y = mu + b + exp(s) * ((I + dA) @ (x - mu))          (per pixel, channels mixed by I + dA)

    It has no spatial convolutions and no normalisation layers, so it can change level, contrast and colour but
    cannot blur or redraw texture (which is left to the GAN / DMD). Level-free by design: the same per-step
    correction is applied at every rollout depth. The last layer is zero-initialised, so it starts as the identity.

    Same call signature as :class:`ForwardNoiser`: ``forward(x [B,F,C,H,W], carn_step [B], residual)`` returns
    ``x + delta`` (residual=True) or ``delta``.
    """

    def __init__(self, latent_channels: int = 16, hidden_dim: int = 256, max_carn_step: int = 16,
                 spatial_grid=None, spatial_hidden: int = 128):
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.max_carn_step = int(max_carn_step)
        C = self.latent_channels
        self.stats_mlp = nn.Sequential(
            nn.Linear(2 * C, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, 2 * C + C * C),
        )
        nn.init.zeros_(self.stats_mlp[-1].weight)
        nn.init.zeros_(self.stats_mlp[-1].bias)
        # 2026-12-08 (opt-in, spatial_grid=None -> module and outputs identical to the global-only StatsCARN): coarse
        # SPATIAL power. The frame is pooled into a gh x gw grid of regions; per region a shared MLP reads the region's
        # per-channel mean / log-std (plus the frame's global stats and the region position) and predicts a per-channel
        # local log-scale and shift. These fields are bilinearly upsampled (smooth, no edges) and applied about the
        # smoothed local mean:  y <- y + b(x) + (exp(s(x)) - 1) * (y - m_local(x)).  Still pointwise affine with smooth
        # coefficients: it can change local brightness / contrast (haze, darkening that varies over the frame) but cannot
        # move, blur or redraw texture. Zero-initialised last layer -> identity at init.
        self.spatial_grid = None
        if spatial_grid is not None:
            gh, gw = int(spatial_grid[0]), int(spatial_grid[1])
            if gh < 1 or gw < 1:
                raise ValueError(f"StatsCARN spatial_grid must be positive; got {spatial_grid}")
            self.spatial_grid = (gh, gw)
            self.register_buffer("spatial_grid_hw", torch.tensor([gh, gw], dtype=torch.long), persistent=True)
            self.spatial_mlp = nn.Sequential(
                nn.Linear(4 * C + 2, int(spatial_hidden)), nn.SiLU(),
                nn.Linear(int(spatial_hidden), int(spatial_hidden)), nn.SiLU(),
                nn.Linear(int(spatial_hidden), 2 * C),
            )
            nn.init.zeros_(self.spatial_mlp[-1].weight)
            nn.init.zeros_(self.spatial_mlp[-1].bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, carn_step: torch.Tensor, residual: bool = True) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError(f"StatsCARN expects 5D input [B,F,C,H,W]; got {x.shape}")
        in_dtype = x.dtype
        p_dtype = self.stats_mlp[0].weight.dtype
        xf = x.float()
        B, Fr, C, H, W = xf.shape
        mu = xf.mean(dim=(-2, -1), keepdim=True)                       # [B,F,C,1,1]
        xc = xf - mu
        logsd = torch.log(xc.square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)) * 0.5
        feats = torch.cat([mu.flatten(2), logsd.flatten(2)], dim=-1)  # [B,F,2C]
        out = self.stats_mlp(feats.to(p_dtype)).float()                 # [B,F,2C+C*C]
        s = out[..., :C].view(B, Fr, C, 1, 1)
        b = out[..., C:2 * C].view(B, Fr, C, 1, 1)
        dA = out[..., 2 * C:].view(B, Fr, C, C)
        mixed = xc + torch.einsum("bfij,bfjhw->bfihw", dA, xc)
        y = mu + b + torch.exp(s) * mixed
        if self.spatial_grid is not None:
            y = self._spatial(y)
        delta = (y - xf).to(in_dtype)
        if residual:
            return x + delta
        return delta

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The spatial MLP's shapes do not depend on the grid, so a strict load would silently accept weights trained
        # at another grid: refuse it (the buffer carries the grid the weights were trained at).
        key = prefix + "spatial_grid_hw"
        if self.spatial_grid is not None and key in state_dict:
            g = tuple(int(v) for v in state_dict[key].tolist())
            if g != tuple(self.spatial_grid):
                raise ValueError(f"StatsCARN spatial grid mismatch: module {self.spatial_grid}, weights {g}")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _spatial(self, y: torch.Tensor) -> torch.Tensor:
        """Coarse local level / contrast correction (see __init__). ``y`` fp32 [B,F,C,H,W] -> same shape."""
        import torch.nn.functional as _F
        gh, gw = self.spatial_grid
        B, Fr, C, H, W = y.shape
        p_dtype = self.spatial_mlp[0].weight.dtype
        yr = y.reshape(B * Fr, C, H, W)
        m_r = _F.adaptive_avg_pool2d(yr, (gh, gw))                             # [N,C,gh,gw]
        v_r = (_F.adaptive_avg_pool2d(yr.square(), (gh, gw)) - m_r.square()).clamp_min(1e-8)
        ls_r = 0.5 * torch.log(v_r)
        gm = yr.mean(dim=(-2, -1))                                             # [N,C]
        gls = 0.5 * torch.log(yr.var(dim=(-2, -1), unbiased=False).clamp_min(1e-8))
        N = B * Fr
        ry = torch.linspace(-1.0, 1.0, gh, device=y.device)
        rx = torch.linspace(-1.0, 1.0, gw, device=y.device)
        pos = torch.stack(torch.meshgrid(ry, rx, indexing="ij"), dim=-1).reshape(1, gh * gw, 2).expand(N, -1, -1)
        feats = torch.cat([
            m_r.flatten(2).transpose(1, 2), ls_r.flatten(2).transpose(1, 2),     # region stats [N,R,C] x2
            gm[:, None, :].expand(-1, gh * gw, -1), gls[:, None, :].expand(-1, gh * gw, -1),
            pos,
        ], dim=-1)                                                              # [N,R,4C+2]
        out = self.spatial_mlp(feats.to(p_dtype)).float()                      # [N,R,2C]
        s_r = out[..., :C].transpose(1, 2).reshape(N, C, gh, gw)
        b_r = out[..., C:].transpose(1, 2).reshape(N, C, gh, gw)
        up = lambda t: _F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)  # noqa: E731
        s_u, b_u, m_u = up(s_r), up(b_r), up(m_r)
        y2 = yr + b_u + (torch.exp(s_u) - 1.0) * (yr - m_u)
        return y2.reshape(B, Fr, C, H, W)


def _region_stats(x: torch.Tensor, grid):
    """Per-(frame, channel, region) mean and log-std of fp32 [B,F,C,H,W] on a gh x gw grid."""
    import torch.nn.functional as _F
    B, Fr, C, H, W = x.shape
    xr = x.reshape(B * Fr, C, H, W)
    m = _F.adaptive_avg_pool2d(xr, grid)
    v = (_F.adaptive_avg_pool2d(xr.square(), grid) - m.square()).clamp_min(1e-8)
    return m, 0.5 * torch.log(v)


def carn_stats_loss(pred: torch.Tensor, target: torch.Tensor, cov_weight: float = 1.0,
                    spatial_grid=None, spatial_weight: float = 0.0) -> torch.Tensor:
    """Pose-robust CARN v2 loss (2026-12-07): match per-(frame, channel) spatial mean and log-std, and the per-frame
    channel covariance (correlation of the centred, std-normalised channels) between ``pred`` and ``target``
    ([B,F,C,H,W]). Ignores WHERE content is, so a pose / content difference between the 2- and 3-chunk-entry
    rollouts does not teach the corrector to blur."""
    p, t = pred.float(), target.float()
    mp, mt = p.mean(dim=(-2, -1)), t.mean(dim=(-2, -1))
    pc, tc = p - mp[..., None, None], t - mt[..., None, None]
    vp, vt = pc.square().mean(dim=(-2, -1)).clamp_min(1e-8), tc.square().mean(dim=(-2, -1)).clamp_min(1e-8)
    l_mean = (mp - mt).square().mean()
    l_std = (0.5 * torch.log(vp) - 0.5 * torch.log(vt)).square().mean()
    loss = l_mean + l_std
    if cov_weight > 0:
        pn = (pc / vp.sqrt()[..., None, None]).flatten(-2)             # [B,F,C,HW]
        tn = (tc / vt.sqrt()[..., None, None]).flatten(-2)
        cp = torch.einsum("bfik,bfjk->bfij", pn, pn) / pn.shape[-1]
        ct = torch.einsum("bfik,bfjk->bfij", tn, tn) / tn.shape[-1]
        loss = loss + float(cov_weight) * (cp - ct).square().mean()
    if spatial_grid is not None and float(spatial_weight) > 0:
        # 2026-12-08 (opt-in): coarse REGION statistics (gh x gw grid of local mean / log-std), so a spatial CARN learns
        # where in the frame the level / contrast drift is. Regions are large (~15x17 latent px), so a small pose
        # difference between the 2- and 3-chunk-entry rollouts barely moves them.
        gp = (int(spatial_grid[0]), int(spatial_grid[1]))
        mp_r, lp_r = _region_stats(p, gp)
        mt_r, lt_r = _region_stats(t, gp)
        loss = loss + float(spatial_weight) * ((mp_r - mt_r).square().mean() + (lp_r - lt_r).square().mean())
    return loss
