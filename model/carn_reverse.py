"""ReverseNoiserMS -- multi-scale CARN reverse noiser G (paper 2, 2026-12-10).

Drop-in replacement for the ``ForwardNoiser`` used as the CARN reverse
noiser G (drifted chunk -> clean). ``ForwardNoiser`` sees ~9 latent pixels,
so it cannot undo global or structured drift (exposure, colour cast,
contrast, slight zoom). This module adds

1. a per-frame spatial U-Net over (H, W) (``levels`` resolutions, 2x
   down-sampling per level: 60x104 -> 30x52 -> 15x26 for levels=3) built
   from the SAME ``_ResBlock3D`` blocks as ``ForwardNoiser`` (spatial 1x3x3
   conv + temporal 3x1x1 conv + per-block carn_step FiLM from
   ``_CARNStepConditioning``), with skip connections. Frames are treated
   exactly as in ``ForwardNoiser``: the only mixing across time is the
   temporal 3x1x1 conv inside each block; down/up-sampling is spatial only.
2. a GLOBAL statistics path: per-frame, per-channel mean and log-std of the
   input plus a sinusoidal carn_step embedding -> MLP -> per-channel
   log-scale ``s`` and shift ``b``, applied to the U-Net output ``y`` about
   its own per-frame channel mean:
       out = y + b + (exp(s) - 1) * (y - mean_hw(y))
   so level (b) and contrast (s) corrections are one-shot.

The U-Net output conv (``out_proj``) and the stats MLP's last layer are
zero-initialised, so the module starts as the EXACT identity
(``forward(x, step) == x`` bit-for-bit with residual=True).

Width schedule: level l has width interpolated linearly from hidden_dim/2
(full resolution) to hidden_dim (coarsest level), rounded to a multiple of 8
(GroupNorm(8)). Every U-Net stage (encoder level l, decoder level l < L-1)
has ``max(1, num_blocks // 2)`` blocks, i.e. 2L-1 stages.

Same call signature as :class:`model.forward_noiser.ForwardNoiser`:
``forward(x [B,F,C,H,W], carn_step [B] long, residual=True)`` returns
``x + delta`` (residual=True) or ``delta``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.forward_noiser import (
    _CARNStepConditioning,
    _ResBlock3D,
    _SinusoidalEmbedding,
)


def _level_widths(hidden_dim: int, levels: int) -> list[int]:
    if levels == 1:
        return [int(hidden_dim)]
    out = []
    for l in range(levels):
        frac = 0.5 + 0.5 * l / (levels - 1)
        out.append(max(8, int(round(hidden_dim * frac / 8.0)) * 8))
    return out


class _Stage(nn.Module):
    """A run of ``_ResBlock3D`` blocks, each with its own carn_step FiLM."""

    def __init__(self, channels: int, n_blocks: int):
        super().__init__()
        self.cond = nn.ModuleList([
            _CARNStepConditioning(dim=128, hidden_dim=channels) for _ in range(n_blocks)
        ])
        self.blocks = nn.ModuleList([_ResBlock3D(channels=channels) for _ in range(n_blocks)])

    def forward(self, h: torch.Tensor, carn_step: torch.Tensor) -> torch.Tensor:
        _ckpt = bool(getattr(self, "grad_checkpoint", False)) and torch.is_grad_enabled()
        for cond, block in zip(self.cond, self.blocks):
            scale, shift = cond(carn_step)
            if _ckpt:
                # 2026-12-11 memory: recompute the block in backward (GroupNorm/conv/SiLU, no RNG -> exact).
                from torch.utils.checkpoint import checkpoint as _cp
                h = _cp(block, h, scale, shift, use_reentrant=False)
            else:
                h = block(h, scale, shift)
        return h


class ReverseNoiserMS(nn.Module):
    """Multi-scale U-Net + global-statistics CARN reverse noiser.

    Args:
        latent_channels: input/output latent channels (16 for Wan2.1 VAE).
        hidden_dim: width of the coarsest level (full resolution uses
            hidden_dim/2). Default 512.
        num_blocks: ``max(1, num_blocks // 2)`` residual blocks per U-Net
            stage. Default 4 (-> 2 per stage, 10 blocks for levels=3).
        max_carn_step: max CARN step for the conditioning. Default 16.
        levels: number of spatial resolutions. Default 3.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        max_carn_step: int = 16,
        levels: int = 3,
    ):
        super().__init__()
        if int(levels) < 1:
            raise ValueError(f"levels must be >= 1; got {levels}")
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.max_carn_step = int(max_carn_step)
        self.levels = int(levels)
        self.blocks_per_stage = max(1, self.num_blocks // 2)
        C = self.latent_channels
        w = _level_widths(self.hidden_dim, self.levels)
        self.widths = w
        L = self.levels

        self.in_proj = nn.Conv3d(C, w[0], kernel_size=1)
        self.enc = nn.ModuleList([_Stage(w[l], self.blocks_per_stage) for l in range(L)])
        # Spatial-only stride-2 down-sampling (frames untouched); output size ceil(H/2).
        self.down = nn.ModuleList([
            nn.Conv3d(w[l], w[l + 1], kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            for l in range(L - 1)
        ])
        # Up path: nearest-upsample to the skip's exact (F, H, W) (handles odd sizes), 1x3x3 conv,
        # concat skip, 1x1 fuse.
        self.up = nn.ModuleList([
            nn.Conv3d(w[l + 1], w[l], kernel_size=(1, 3, 3), padding=(0, 1, 1)) for l in range(L - 1)
        ])
        self.fuse = nn.ModuleList([nn.Conv3d(2 * w[l], w[l], kernel_size=1) for l in range(L - 1)])
        self.dec = nn.ModuleList([_Stage(w[l], self.blocks_per_stage) for l in range(L - 1)])
        self.out_norm = nn.GroupNorm(8, w[0])
        self.out_proj = nn.Conv3d(w[0], C, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Global statistics path: [mean, log-std] per channel + step embedding -> (log-scale, shift).
        self.stats_embed = _SinusoidalEmbedding(128)
        self.stats_mlp = nn.Sequential(
            nn.Linear(2 * C + 128, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, 2 * C),
        )
        nn.init.zeros_(self.stats_mlp[-1].weight)
        nn.init.zeros_(self.stats_mlp[-1].bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _unet(self, h: torch.Tensor, carn_step: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(h)
        skips = []
        L = self.levels
        for l in range(L):
            h = self.enc[l](h, carn_step)
            if l < L - 1:
                skips.append(h)
                h = self.down[l](h)
        for l in reversed(range(L - 1)):
            skip = skips[l]
            h = F.interpolate(h, size=skip.shape[-3:], mode="nearest")
            h = self.up[l](h)
            h = self.fuse[l](torch.cat([h, skip], dim=1))
            h = self.dec[l](h, carn_step)
        h = F.silu(self.out_norm(h))
        return self.out_proj(h)

    def forward(
        self,
        x: torch.Tensor,
        carn_step: torch.Tensor,
        residual: bool = True,
    ) -> torch.Tensor:
        """Apply one CARN reverse (de-drift) step.

        Args:
            x: ``[B, F, C, H, W]`` drifted latents.
            carn_step: ``[B]`` long tensor, the CARN level (same semantics as
                ``ForwardNoiser``).
            residual: True (default) returns ``x + delta``; False returns
                ``delta`` only. Identity at init with residual=True.
        """
        if x.dim() != 5:
            raise ValueError(f"ReverseNoiserMS expects 5D input [B,F,C,H,W]; got {x.shape}")
        if carn_step.dim() != 1 or carn_step.shape[0] != x.shape[0]:
            raise ValueError(
                f"carn_step must be [B] matching x.shape[0]={x.shape[0]}; got {carn_step.shape}"
            )
        carn_step = carn_step.clamp(0, self.max_carn_step)
        in_dtype = x.dtype
        module_dtype = self.in_proj.weight.dtype
        B, Fr, C, H, W = x.shape

        # U-Net delta (module dtype), back to [B, F, C, H, W] fp32.
        x_cast = x.to(dtype=module_dtype) if in_dtype != module_dtype else x
        h = x_cast.permute(0, 2, 1, 3, 4).contiguous()
        d_u = self._unet(h, carn_step).permute(0, 2, 1, 3, 4).float()

        # Global stats path (fp32 statistics; MLP in its own dtype).
        xf = x.float()
        mu = xf.mean(dim=(-2, -1))                                              # [B,F,C]
        logsd = 0.5 * torch.log((xf - mu[..., None, None]).square().mean(dim=(-2, -1)).clamp_min(1e-8))
        emb = self.stats_embed(carn_step)                                       # [B,128] fp32
        feats = torch.cat([mu, logsd, emb[:, None, :].expand(B, Fr, -1)], dim=-1)
        p_dtype = self.stats_mlp[0].weight.dtype
        out = self.stats_mlp(feats.to(p_dtype)).float()                         # [B,F,2C]
        s = out[..., :C, None, None]
        b = out[..., C:, None, None]

        # out = y + b + (exp(s)-1) * (y - mean(y)), y = x + d_u  ->  delta = d_u + b + expm1(s) * (y - mean(y)).
        # Written as a delta so that zero-init gives delta == 0 exactly.
        y = xf + d_u
        yc = y - y.mean(dim=(-2, -1), keepdim=True)
        delta = d_u + b + torch.expm1(s) * yc
        delta = delta.to(dtype=in_dtype)
        if residual:
            return x + delta
        return delta
