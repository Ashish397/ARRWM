# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
import types
from pathlib import Path
from omegaconf import OmegaConf
from typing import List, Optional, Union
import torch
from torch import nn

from utils.scheduler import SchedulerInterface, FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.model import WanModel, RegisterTokens, GanAttentionBlock
from wan.modules.vae import _video_vae
from wan.modules.t5 import umt5_xxl
from wan.modules.causal_model import CausalWanModel

# Load default config to get wan_model_path
default_config_path = Path(__file__).parent.parent / "configs" / "default_config.yaml"
_default_config = OmegaConf.load(default_config_path)
_default_wan_model_path = _default_config.get("wan_model_path", "/scratch/u6ej/as1748.u6ej/frodobots")
# Ensure path ends with a slash
if not _default_wan_model_path.endswith("/"):
    _default_wan_model_path = _default_wan_model_path + "/"

class ResidualMLPBlock(nn.Module):
    """Residual block for classification head with dropout."""
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.linear(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x + residual  # Residual connection


def build_cls_pred_branch(
    input_dim: int,
    hidden_dim: int,
    num_class: int,
    num_layers: int,
    dropout: float,
) -> nn.Sequential:
    """The One-Forcing / Self-Forcing discriminator MLP head.

    Extracted VERBATIM from ``WanDiffusionWrapper.adding_cls_branch`` (it
    was inline there) so a second consumer — the LADD ``ladd_readout=
    "register"`` head in ``model/ladd_disc.py`` — gets the *same* shape,
    the same layer order and therefore the same parameter-init RNG
    consumption, instead of a re-typed near-copy that could drift.
    ``adding_cls_branch`` now calls this and is unchanged in behaviour.

    ``num_layers <= 1`` is the PAPER SHAPE (One-Forcing,
    ``one_forcing/utils/wan_wrapper.py``:224-229):
    ``LayerNorm / Linear / SiLU / [Dropout] / Linear`` and nothing else.
    ``num_layers >= 2`` is the historical (heavier) shape:
    ``num_layers - 1`` ``ResidualMLPBlock``s plus a trailing
    ``LayerNorm + Linear``. The two are NOT a continuum — ``2`` is
    strictly heavier than the paper, not equal to it.
    """
    layers = []

    # Initial projection and normalization
    layers.append(nn.LayerNorm(input_dim))
    layers.append(nn.Linear(input_dim, hidden_dim))
    layers.append(nn.SiLU())
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))

    if num_layers <= 1:
        layers.append(nn.Linear(hidden_dim, num_class))
    else:
        # Residual blocks
        for _ in range(num_layers - 1):  # -1 because we have final layer
            layers.append(ResidualMLPBlock(hidden_dim, dropout=dropout))

        # Final output layer (no residual connection)
        layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.Linear(hidden_dim, num_class))

    return nn.Sequential(*layers)


class WanTextEncoder(torch.nn.Module):
    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        model_root: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()

        self.model_name = model_name or "Wan2.1-T2V-1.3B"
        self.model_root = Path(model_root) if model_root is not None else Path(_default_wan_model_path) / self.model_name
        weights_path = self.model_root / "models_t5_umt5-xxl-enc-bf16.pth"
        tokenizer_path = self.model_root / "google" / "umt5-xxl"

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(
            torch.load(
                str(weights_path),
                map_location='cpu',
                weights_only=False,
            )
        )
        
        # Move text encoder to GPU if available
        if torch.cuda.is_available():
            self.text_encoder = self.text_encoder.cuda()

        self.tokenizer = HuggingfaceTokenizer(
            name=str(tokenizer_path),
            seq_len=512,
            clean='whitespace',
        )

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(
            text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)
        # ids = ids.to(torch.device('cpu'))
        # mask = mask.to(torch.device('cpu'))
        for u, v in zip(context, seq_lens):
            u[v:] = 0.0  # set padding to 0.0

        return {
            "prompt_embeds": context
        }


class WanVAEWrapper(torch.nn.Module):
    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        model_root: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        self.model_name = model_name or "Wan2.1-T2V-1.3B"
        self.model_root = Path(model_root) if model_root is not None else Path(_default_wan_model_path) / self.model_name
        vae_checkpoint = self.model_root / "Wan2.1_VAE.pth"

        # init model
        self.model = _video_vae(
            pretrained_path=str(vae_checkpoint),
            z_dim=16,
        ).eval().requires_grad_(False)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        # pixel: [batch_size, num_channels, num_frames, height, width]
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = [
            self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(
        self,
        latent: torch.Tensor,
        use_cache: bool = False,
        seed_first: bool = False,
        seed_reps: int = 1,
    ) -> torch.Tensor:
        """Decode latents ``[B, F_lat, C, H, W]`` -> pixels ``[B, F_pix, 3, H, W]``.

        ``seed_reps`` (2026-12-11, only with ``seed_first``): prepend the clip's first latent ``seed_reps`` times
        instead of once and drop all of their pixel frames. With no true history available, a single replica leaves
        a cold-start error at the clip start (horizontal banding, ~19/255 on the first frame vs a sequential decode);
        3 replicas remove the banding (band score at the sequential-decode level) and cut the error to ~5/255.
        When TRUE preceding latents exist, prepend those instead (the GAN does) -- that reaches ~1.5/255.

        ``use_cache`` routes to ``cached_decode``, which does NOT clear the WAN
        VAE temporal-conv ``feat_map`` between calls — correct ONLY for genuine
        sequential continuation of the SAME video (the cache carries the real
        left-context). For an INDEPENDENT clip it is a bug: the decoder's first
        frame is convolved with whatever the previous (unrelated) decode left in
        the cache, so a ghost of another frame bleeds into frame 0.

        ``seed_first`` is the correct mode for any standalone render/grad decode.
        It SELF-SEEDS: prepend a replica of the clip's OWN first latent frame as
        a dummy, decode through the cache-clearing ``decode`` (so no stale
        cross-clip context survives), and slice the dummy's single special-first
        pixel frame off the front. The dummy is consumed as the WAN VAE
        "special first" (1 pixel frame) and seeds the temporal cache so the real
        first frame has a FAITHFUL (self) predecessor — no cross-clip ghost AND
        no plain-decode init-frame brightness anomaly. ``seed_first`` overrides
        ``use_cache``.
        """
        n_rep = max(1, int(seed_reps)) if seed_first else 0
        if seed_first:
            # Prepend replica(s) of the clip's own first latent frame (frame dim).
            latent = torch.cat([latent[:, 0:1]] * n_rep + [latent], dim=1)
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache and not seed_first:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        if use_cache and not seed_first:
            decode_function = self.model.cached_decode
        else:
            # ``decode`` brackets the loop with ``clear_cache()`` (start + end),
            # so each clip is isolated; under ``seed_first`` the prepended dummy
            # seeds the cache within this single call.
            decode_function = self.model.decode

        output = []
        for u in zs:
            output.append(decode_function(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        if seed_first:
            # Drop the first dummy's single special-first pixel frame and 4 frames per extra replica.
            output = output[:, 1 + 4 * (n_rep - 1):]
        return output


def _vae_decode_frames(model, x, feat_map):
    """Run the WAN VAE decoder over pre-conv2 latents ``x`` [1, C, T, H, W] one latent frame at a time, threading the
    temporal-conv cache ``feat_map`` (a list the decoder updates in place by slot assignment). Returns [1,3,T',H,W]."""
    outs = []
    for i in range(int(x.shape[2])):
        idx = [0]
        outs.append(model.decoder(x[:, :, i:i + 1], feat_cache=feat_map, feat_idx=idx))
    return torch.cat(outs, 2)


@torch.no_grad()
def decode_video(vae: "WanVAEWrapper", lat: torch.Tensor, context: Optional[torch.Tensor] = None,
                 context_is_head: bool = False, chunk: int = 3):
    """THE way to decode a video for display or metrics (2026-12-13; rule in CLAUDE.md "Decoding").

    The Wan VAE decoder is causal in time: decoding cold (empty cache) corrupts the first ~8 pixel frames
    (horizontal banding, ~19/255 on frame 0). So the whole clip is decoded as ONE stream with a warm cache:
      * ``context`` [1, K, C, H, W] = the clip's TRUE preceding latents (K >= 3, 6 preferred; e.g. the ride's
        latents just before the seed) -> ~1.5/255;
      * no true history -> three replicas of the clip's own first latent -> banding removed, ~5/255.
    The warm-up frames are dropped. ``context_is_head``: context[:, 0] is the ride's 1-frame head latent.
    ``lat`` [1, F, C, H, W]; decoded ``chunk`` latents at a time (memory), cache carried across chunks.
    Returns uint8 frames [4F, H, W, 3] (every latent -> 4 frames, incl. the first)."""
    assert lat.dim() == 5 and int(lat.shape[0]) == 1, "decode_video: batch of 1 [1, F, C, H, W]"
    if context is not None and int(context.shape[1]) > 0:
        ctx = context.to(device=lat.device, dtype=lat.dtype)
        warm = ctx if context_is_head else torch.cat([ctx[:, :1], ctx], dim=1)   # special-first dummy + history
    else:
        warm = torch.cat([lat[:, :1]] * 3, dim=1)                                  # self-seed x3
    drop = 1 + 4 * (int(warm.shape[1]) - 1)
    out = []

    def _u8(px):
        return ((px[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    vae.model.clear_cache()
    try:
        first = vae.decode_to_pixel(torch.cat([warm, lat[:, :chunk]], dim=1), use_cache=True)
        out.append(_u8(first[:, drop:]))
        for c in range(chunk, int(lat.shape[1]), chunk):
            out.append(_u8(vae.decode_to_pixel(lat[:, c:c + chunk], use_cache=True)))
    finally:
        vae.model.clear_cache()
    import numpy as _np
    return _np.concatenate(out)


def decode_chunk_with_context(vae: "WanVAEWrapper", context: torch.Tensor, chunk: torch.Tensor,
                              use_checkpoint: bool = True, context_is_head: bool = False) -> torch.Tensor:
    """2026-12-11. ``context_is_head``: context[:, 0] is the video's special 1-frame head latent (decoded as such).
    Decode ``chunk`` [B, F, C, H, W] as the CONTINUATION of its true preceding latents ``context``
    [B, K, C, H, W] (cached decode, made stateless):
      1. no-grad: clear the cache, decode [context[0] replica (the special-first dummy), context] -> warm cache;
      2. snapshot the cache (detached tensors);
      3. decode ``chunk`` from a fresh copy of the snapshot -- the only part on the autograd graph (optionally
         checkpointed; the recompute starts from the same snapshot, so it is exact).
    Pixels identical to decode_to_pixel(cat[context, chunk], seed_first=True)[:, 4K:] but the graph, and the backward
    memory, cover only the chunk's frames. Returns [B, 4F, 3, H, W] in [-1, 1]."""
    model = vae.model
    dev, dt = chunk.device, chunk.dtype
    mean, inv_std = vae.mean.to(device=dev, dtype=dt), 1.0 / vae.std.to(device=dev, dtype=dt)

    def _prep(z):            # [1, F, C, H, W] -> decoder input after de-normalisation + conv2
        z = z.permute(0, 2, 1, 3, 4)
        z = z / inv_std.view(1, -1, 1, 1, 1) + mean.view(1, -1, 1, 1, 1)
        return model.conv2(z)

    outs = []
    for b in range(int(chunk.shape[0])):
        with torch.no_grad():
            model.clear_cache()
            ctx = context[b:b + 1].detach()
            if not context_is_head:
                # mid-video context: a replica of its first latent plays the special-first dummy. When the context
                # starts at the video's own HEAD latent (Wan's 1-frame latent) it IS the special first -- no dummy.
                ctx = torch.cat([ctx[:, :1], ctx], dim=1)
            _vae_decode_frames(model, _prep(ctx), model._feat_map)
            snap = [f.detach().clone() if torch.is_tensor(f) else f for f in model._feat_map]
            model.clear_cache()

        def _dec(zc, _snap=snap):
            return _vae_decode_frames(model, _prep(zc), list(_snap))

        zc = chunk[b:b + 1]
        if use_checkpoint and torch.is_grad_enabled() and zc.requires_grad:
            from torch.utils.checkpoint import checkpoint as _ckpt
            pix = _ckpt(_dec, zc, use_reentrant=False)
        else:
            pix = _dec(zc)
        outs.append(pix.float().clamp(-1, 1).squeeze(0))
    return torch.stack(outs, 0).permute(0, 2, 1, 3, 4)


class WanDiffusionWrapper(torch.nn.Module):
    def __init__(
            self,
            model_name="Wan2.1-T2V-1.3B",
            timestep_shift=8.0,
            is_causal=False,
            local_attn_size=-1,
            sink_size=0
    ):
        super().__init__()
        self.model_name = model_name
        self.model_root = Path("wan_models") / self.model_name

        if is_causal:
            self.model = CausalWanModel.from_pretrained(
                f"{_default_wan_model_path}{model_name}/", local_attn_size=local_attn_size, sink_size=sink_size)
        else:
            self.model = WanModel.from_pretrained(f"{_default_wan_model_path}{model_name}/")
        self.model.eval()

        # For non-causal diffusion, all frames share the same timestep
        self.uniform_timestep = not is_causal

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)

        # self.seq_len = 1560 * local_attn_size if local_attn_size != -1 else 32760 # [1, 21, 16, 60, 104]
        self.seq_len = 1560 * local_attn_size if local_attn_size > 21 else 32760 # [1, 21, 16, 60, 104]
        self._base_seq_len = self.seq_len

        # Per-channel stat imposition (STUDENT-ONLY: the teacher/real_score
        # and critic/fake_score wrappers leave this disabled). When
        # ``_impose_stat_mode`` is non-empty, EVERY pred_x0 this wrapper
        # produces is rescaled per-channel toward ``_impose_stat_target``
        # (a seed-derived dict) at the single chokepoint in ``forward``,
        # so the affine follows the student output through training,
        # inference and eval alike. The target is (re)set by the pipeline
        # at the start of each rollout via ``set_impose_stat_target``. See
        # ``model.anti_collapse.{seed_channel_stat_target,
        # impose_channel_stats}``.
        self._impose_stat_mode = ""
        self._impose_stat_target = None
        self._impose_stat_warned = False

        self.post_init()

    def configure_impose_stat(self, mode: str) -> None:
        """Enable per-channel stat imposition on this wrapper's pred_x0.

        ``mode`` in {"", "m1", "m2", "both", "meanabs"}; "" disables.
        Call ONLY on the student generator (not teacher/critic).
        """
        mode = str(mode or "").lower()
        if mode not in ("", "m1", "m2", "both", "meanabs"):
            raise ValueError(
                f"configure_impose_stat: bad mode {mode!r} (expected "
                "'', 'm1', 'm2', 'both', 'meanabs')."
            )
        self._impose_stat_mode = mode

    def set_impose_stat_target(self, seed_latents: torch.Tensor) -> None:
        """Compute + stash the per-channel seed target the imposition
        rescales toward. No-op when imposition is disabled or
        ``seed_latents`` is None (the previously-set target is retained, so
        the affine still follows the student). Called by the pipeline at
        the start of every rollout."""
        if not self._impose_stat_mode or seed_latents is None:
            return
        from model.anti_collapse import seed_channel_stat_target
        self._impose_stat_target = seed_channel_stat_target(seed_latents)
        # Re-arm the one-shot warning each rollout: if a later forward ever
        # hits the no-target / shape-mismatch passthrough, it re-surfaces
        # instead of going silent forever after a single step-0 line.
        self._impose_stat_warned = False

    def adjust_seq_len_for_action_tokens(self, num_frames: int = 21, action_per_frame: int = 1):
        """Increase seq_len capacity to accommodate per-frame action tokens.

        ``_base_seq_len`` is fixed at construction to 32760 = 21*1560, the frame
        count 14e trained at. The teacher-forced ODE arm records and trains at
        27 frames in one packed pass, so the base itself has to grow or
        ``_forward_train`` trips its `seq_lens.max() <= seq_len + ...` assert.
        max() keeps the 21-frame result bit-identical (21*1560 == 32760).
        """
        self.seq_len = max(self._base_seq_len, num_frames * 1560) + num_frames * action_per_frame

    def enable_gradient_checkpointing(self) -> None:
        self.model.enable_gradient_checkpointing()

    def _unwrapped_model(self):
        """Return the underlying nn.Module after stripping a DDP wrap.

        After ``trainer.causal_action_forcing_train`` re-assigns
        ``model.fake_score.model = DDP(...)``, this wrapper's ``self.model``
        is the DDP instance, which doesn't proxy arbitrary attribute
        access (e.g. ``head_alt`` lives on the wrapped ``module``, not
        on the DDP itself). Use this helper anywhere the wrapper code
        needs to read attributes of the actual WAN model.
        """
        m = self.model
        try:
            from torch.nn.parallel import DistributedDataParallel as _DDP
            if isinstance(m, _DDP):
                m = m.module
        except Exception:
            pass
        return m

    def enable_alt_head(self) -> None:
        """Build the alt head on the underlying WAN model.

        After this is called, ``forward(..., compute_alt_head=True)``
        will compute and return both main and alt head outputs in one
        backbone forward.
        """
        m = self._unwrapped_model()
        if not hasattr(m, "enable_alt_head"):
            raise RuntimeError(
                "enable_alt_head: underlying model does not support "
                "alt heads. Only WAN-family models can host the v21 "
                "fake-alt head."
            )
        m.enable_alt_head()

    @property
    def has_alt_head(self) -> bool:
        return getattr(self._unwrapped_model(), "head_alt", None) is not None

    def adding_cls_branch(
        self,
        atten_dim=1536,
        num_class=1,
        hidden_dim=3072,
        num_layers=4,
        dropout=0.2,
        gan_blocks_per_token=2,
        layer_indices=None,
        block_ffn_dim=8192,
        block_num_heads=12,
        attach_to_model=False,
        checkpoint_taps=False,
        classify_skip_head=False,
    ) -> None:
        """
        Add classification branch with deeper layers, dropout, and residual connections.

        Args:
            atten_dim: Attention dimension (default 1536)
            num_class: Number of output classes (default 1 for binary real/fake)
            hidden_dim: Hidden dimension for intermediate layers (default 3072)
            num_layers: Depth of the classification head (default 4).
                ``1`` = the One-Forcing paper's shape exactly —
                ``LayerNorm / Linear / SiLU / [Dropout] / Linear``, no
                residual block and no second LayerNorm. ``>= 2`` is the
                historical shape: ``num_layers - 1`` ``ResidualMLPBlock``s
                between the SiLU and a trailing ``LayerNorm + Linear``.
                NOTE the two are not a continuum — ``2`` is strictly
                heavier than the paper, not equal to it.
            dropout: Dropout rate (default 0.2)
            gan_blocks_per_token: Number of GanAttentionBlocks to stack per register token (default 2).
                                 Using multiple blocks allows progressive refinement of features
                                 from each transformer layer, improving feature extraction.
            layer_indices: Transformer block indices to tap. ``None`` keeps
                the historical hard-coded ``[7, 13, 21, 29]`` (WP: this list
                used to ALSO be hard-coded in ``wan/modules/model.py:825``,
                so a caller could not change it even in principle). One
                register token + one stack of ``gan_blocks_per_token``
                cross-attn blocks is built per tap, and the model-side loop
                pairs tap i with token i IN ORDER — the list must be
                ascending, which ``model/one_forcing_gan.validate_of_config``
                enforces for the OF arm.
            block_ffn_dim / block_num_heads: GanAttentionBlock geometry.
                Defaults are the historical ``GanAttentionBlock()`` defaults;
                One-Forcing's framewise config uses ffn_dim 2048.
            attach_to_model: WHERE the new parameters live.

                ``False`` (default, historical): on the WRAPPER. Fine for the
                legacy ``model/dmd2*.py`` users, which neither DDP-wrap nor
                checkpoint these params.

                ``True`` (the One-Forcing arm): on the underlying WanModel,
                i.e. ``fake_score.model``. This is load-bearing for THREE
                separate reasons and all three are silent failures if it is
                wrong:
                  1. ``trainer/causal_action_forcing_train.py`` DDP-wraps
                     ``model.fake_score.model``. Params hanging off the
                     wrapper are OUTSIDE that wrap, so their gradients would
                     never be all-reduced — each rank would train its own
                     private discriminator and nothing would say so.
                  2. ``trainer/causal_rolling_staircase_train.py`` builds
                     ``fake_optimizer`` from
                     ``self.model.fake_score.model.parameters()``. Wrapper
                     params are simply absent from it — the head would never
                     be stepped.
                  3. The same trainer saves/restores ``state["fake_score"] =
                     fake_module.state_dict()`` off that same inner model, so
                     attaching there is what makes the disc round-trip a
                     checkpoint instead of silently resetting on resume.
                It must therefore be called BEFORE the DDP wrap and before
                the optimizer is built (``_build_model`` does both, in that
                order).
        """
        # Multi-scale feature extraction: default to extracting from more layers
        if layer_indices is None:
            layer_indices = [7, 13, 21, 29]
        layer_indices = [int(v) for v in layer_indices]
        num_registers = len(layer_indices)

        # Input dimension: num_registers * atten_dim
        input_dim = num_registers * atten_dim

        # Build deeper classification head with residual connections.
        # Body lives in the module-level ``build_cls_pred_branch`` so the
        # LADD ``ladd_readout="register"`` head can build the IDENTICAL
        # shape from the same code (see model/ladd_disc.py). Extraction is
        # behaviour-preserving: same layers, same order, so the same
        # parameter-init RNG draws in the same sequence.
        cls_pred_branch = build_cls_pred_branch(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_class=num_class,
            num_layers=num_layers,
            dropout=dropout,
        )
        cls_pred_branch.requires_grad_(True)

        # Register tokens for each layer we extract from
        register_tokens = RegisterTokens(num_registers=num_registers, dim=atten_dim)
        register_tokens.requires_grad_(True)

        # Stack multiple GAN cross-attention blocks per token for richer feature extraction
        # Structure: ModuleList[ModuleList[GanAttentionBlock]] - one ModuleList per token
        gan_ca_blocks = []
        for _ in range(num_registers):
            token_blocks = []
            for _ in range(gan_blocks_per_token):
                block = GanAttentionBlock(
                    dim=atten_dim,
                    ffn_dim=block_ffn_dim,
                    num_heads=block_num_heads,
                )
                token_blocks.append(block)
            gan_ca_blocks.append(nn.ModuleList(token_blocks))
        gan_ca_blocks = nn.ModuleList(gan_ca_blocks)
        gan_ca_blocks.requires_grad_(True)

        host = self._unwrapped_model() if attach_to_model else self
        host._cls_pred_branch = cls_pred_branch
        host._register_tokens = register_tokens
        host._gan_ca_blocks = gan_ca_blocks
        # The tap list is read by the block loops in
        # ``wan/modules/model.py`` and ``model/action_model_patch.py``; it
        # lives on the MODEL in both attach modes because that is the object
        # those loops have as ``self``.
        self._unwrapped_model()._gan_feature_layers = layer_indices
        # S6 memory knobs, read by the SAME two block loops as the tap
        # list, so they live on the MODEL for the same reason. Both default
        # False => the loops take their verbatim historical branch, which
        # is what keeps a config predating S6 byte-identical.
        #   _gan_checkpoint_taps    <- gan_of_checkpoint_taps
        #   _gan_classify_skip_head <- gan_of_classify_skip_head
        self._unwrapped_model()._gan_checkpoint_taps = bool(checkpoint_taps)
        self._unwrapped_model()._gan_classify_skip_head = bool(
            classify_skip_head
        )
        # self.has_cls_branch = True

    def _cls_branch_modules(self):
        """Return ``(register_tokens, cls_pred_branch, gan_ca_blocks)``.

        Resolves whichever attach mode ``adding_cls_branch`` used. Reading
        the model-attached copies through ``_unwrapped_model()`` is safe
        under DDP: the modules are still submodules of the DDP-wrapped
        WanModel, so passing them as arguments into that module's own
        forward leaves the reducer armed exactly as if they had been used
        via ``self.<name>`` inside it.
        """
        if getattr(self, "_cls_pred_branch", None) is not None:
            return (
                self._register_tokens,
                self._cls_pred_branch,
                self._gan_ca_blocks,
            )
        m = self._unwrapped_model()
        cls_branch = getattr(m, "_cls_pred_branch", None)
        if cls_branch is None:
            raise RuntimeError(
                "classify_mode requested but no discriminator head exists "
                "on this wrapper or its model. Call adding_cls_branch(...) "
                "first (for the One-Forcing arm this happens in the "
                "trainer's _build_model, before the DDP wrap)."
            )
        return m._register_tokens, cls_branch, m._gan_ca_blocks

    @property
    def has_cls_branch(self) -> bool:
        if getattr(self, "_cls_pred_branch", None) is not None:
            return True
        return getattr(
            self._unwrapped_model(), "_cls_pred_branch", None,
        ) is not None

    def adding_rgs_branch(
        self,
        atten_dim: int = 1536,
        num_class: int = 2,
        time_embed_dim: int = 0,
        num_frames: int = 21,
    ) -> None:
        # NOTE: This is hard coded for WAN2.1-T2V-1.3B for now!!!!!!!!!!!!!!!!!!!!
        self._rgs_pred_branch = nn.Sequential(
            # Input: [B, 384, 21, 60, 104]
            nn.LayerNorm(atten_dim * 3 + time_embed_dim),
            nn.Linear(atten_dim * 3 + time_embed_dim, 1536),
            nn.SiLU(),
            nn.Linear(1536, num_class * num_frames)
        )
        self._rgs_pred_branch.requires_grad_(True)
        num_registers = 3
        self._register_tokens_rgs = RegisterTokens(num_registers=num_registers, dim=atten_dim)
        self._register_tokens_rgs.requires_grad_(True)

        gan_ca_blocks = []
        for _ in range(num_registers):
            block = GanAttentionBlock()
            gan_ca_blocks.append(block)
        self._gan_ca_blocks_rgs = nn.ModuleList(gan_ca_blocks)
        self._gan_ca_blocks_rgs.requires_grad_(True)
        # self.has_rgs_branch = True

        self.num_frames = num_frames
        self.num_class = num_class

    def adding_state_token_branch(
        self,
        n_chunks: int = 7,
        z_out_dim: int = 2,
        dim: int = 2048,
        num_frame_per_block: int = 3,
    ) -> None:
        """Add per-frame state tokens that evolve inside the transformer.

        Creates learned initial state embeddings (one per *frame*) that are
        inserted per-frame into the sequence alongside visual and action
        tokens.  After the transformer, state hidden states are pooled
        per-chunk and mapped to the teacher latent via a linear readout.

        Must be called before DDP wrapping and after action token setup.
        """
        n_frames = n_chunks * num_frame_per_block
        self._state_token_init = nn.Parameter(
            torch.randn(n_frames, dim) * 0.02,
        )
        self._state_readout = nn.Linear(dim, z_out_dim)
        nn.init.normal_(self._state_readout.weight, std=1e-3)
        nn.init.zeros_(self._state_readout.bias)

        self._state_n_chunks = n_chunks
        self._state_z_out_dim = z_out_dim
        self._state_num_frame_per_block = num_frame_per_block

        # Unwrap PeftModel (if LoRA has been applied) so attributes land on
        # the actual CausalWanModel that reads them inside _forward_train.
        base_model = self.model
        if hasattr(base_model, 'get_base_model'):
            base_model = base_model.get_base_model()
        base_model.state_tokens_per_frame = 1
        base_model.action_tokens_per_frame += 1
        self.seq_len += n_frames

    def _build_state_tokens(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Expand per-frame learned state inits to [B, F, dim]."""
        st = self._state_token_init.unsqueeze(0).expand(batch_size, -1, -1)
        return st.to(dtype=dtype, device=device)

    def adding_state_probe_branch(
        self,
        n_chunks: int = 7,
        z_out_dim: int = 2,
        dim: int = 2048,
        probe_dim: int = 256,
        num_heads: int = 8,
        n_taps: int = 6,
        num_frame_per_block: int = 3,
    ) -> None:
        """Add cross-attention state probes that tap transformer features at
        multiple depths instead of injecting state tokens into the sequence.

        Must be called before DDP wrapping and after LoRA application.
        """
        from wan.modules.causal_model import StateProbeModule

        base_model = self.model
        if hasattr(base_model, 'get_base_model'):
            base_model = base_model.get_base_model()

        a_per_f = int(getattr(base_model, 'action_tokens_per_frame', 0))
        self._state_probe = StateProbeModule(
            n_chunks=n_chunks,
            model_dim=dim,
            probe_dim=probe_dim,
            z_out_dim=z_out_dim,
            num_heads=num_heads,
            n_taps=n_taps,
            num_frame_per_block=num_frame_per_block,
            action_tokens_per_frame=a_per_f,
        )
        self._state_n_chunks = n_chunks
        self._state_z_out_dim = z_out_dim

        n_blocks = len(base_model.blocks)
        tap_indices = [int(round(i * (n_blocks - 1) / (n_taps - 1))) for i in range(n_taps)]
        base_model._state_probe_tap_set = set(tap_indices)
        base_model._state_probe_tap_indices = tap_indices

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert flow matching's prediction to x0 prediction.
        flow_pred: the prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = noise - x0
        x_t = (1-sigma_t) * x0 + sigma_t * noise
        we have x0 = x_t - sigma_t * pred
        see derivations https://chatgpt.com/share/67bf8589-3d04-8008-bc6e-4cf1a24e2d0e
        """
        # use higher precision for calculations
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device), [flow_pred, xt,
                                                        self.scheduler.sigmas,
                                                        self.scheduler.timesteps]
        )

        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred
        return x0_pred.to(original_dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert x0 prediction to flow matching's prediction.
        x0_pred: the x0 prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = (x_t - x_0) / sigma_t
        """
        # use higher precision for calculations
        original_dtype = x0_pred.dtype
        x0_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(x0_pred.device), [x0_pred, xt,
                                                      scheduler.sigmas,
                                                      scheduler.timesteps]
        )
        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        flow_pred = (xt - x0_pred) / sigma_t
        return flow_pred.to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor, conditional_dict: dict,
        timestep: torch.Tensor, kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        classify_mode: Optional[bool] = False,
        regress_mode: Optional[bool] = False,
        concat_time_embeddings: Optional[bool] = False,
        clean_x: Optional[torch.Tensor] = None,
        aug_t: Optional[torch.Tensor] = None,
        cache_start: Optional[int] = None,
        compute_alt_head: bool = False,
    ) -> torch.Tensor:
        prompt_embeds = conditional_dict["prompt_embeds"]
        if getattr(self, "_action_patch_applied", False):
            action_mod_kwargs = {}
            action_modulation = conditional_dict.get("_action_modulation", None)
            if action_modulation is not None:
                action_mod_kwargs["action_modulation"] = action_modulation
            am_clean = conditional_dict.get("_action_modulation_clean", None)
            if am_clean is not None:
                action_mod_kwargs["action_modulation_clean"] = am_clean
            at = conditional_dict.get("_action_tokens", None)
            if at is not None:
                action_mod_kwargs["action_tokens"] = at
            at_clean = conditional_dict.get("_action_tokens_clean", None)
            if at_clean is not None:
                action_mod_kwargs["action_tokens_clean"] = at_clean
        else:
            action_mod_kwargs = {}

        # [B, F] -> [B]
        # if self.uniform_timestep:
        #     input_timestep = timestep[:, 0]
        # else:
        #     input_timestep = timestep
        input_timestep = timestep

        logits = None
        has_state = getattr(self, "_state_token_init", None) is not None
        has_probe = getattr(self, "_state_probe", None) is not None
        state_hidden = None
        tapped_features = None
        # Alt-head output (raw, channels-first). Set by the clean_x / else
        # branches when ``compute_alt_head=True``; remains None otherwise
        # (kv_cache / classify_mode / regress_mode don't support alt yet).
        model_alt_raw = None

        # Build state tokens once. Cached inference only supports the noisy-side
        # tokens, while teacher-forcing also threads a clean-side copy.
        state_kwargs = {}
        if has_state:
            B = noisy_image_or_video.shape[0]
            st = self._build_state_tokens(B, noisy_image_or_video.dtype, noisy_image_or_video.device)
            if kv_cache is not None:
                model_for_shape = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
                patch_size = getattr(model_for_shape, "patch_size", (1, 2, 2))
                spatial_tokens_per_frame = (
                    noisy_image_or_video.shape[-2] * noisy_image_or_video.shape[-1]
                ) // (patch_size[1] * patch_size[2])
                tokens_per_frame = spatial_tokens_per_frame + int(
                    getattr(model_for_shape, "action_tokens_per_frame", 0)
                )
                frame_start = int(current_start or 0) // max(tokens_per_frame, 1)
                frame_end = frame_start + noisy_image_or_video.shape[1]
                st = st[:, frame_start:frame_end].contiguous()
            state_kwargs["state_tokens"] = st
            if clean_x is not None and kv_cache is None:
                state_kwargs["state_tokens_clean"] = st

        # X0 prediction
        if kv_cache is not None:
            model_out = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start,
                **action_mod_kwargs,
                **state_kwargs,
            )
            # Return contract (mirrors _forward_inference):
            #   plain tensor                      -> flow_pred only
            #   (tensor, state_hidden)            -> action-token state path
            #   (tensor, tapped_infer)            -> state-probe taps only
            #   (tensor, state_hidden, tapped)    -> both
            if isinstance(model_out, tuple):
                flow_pred = model_out[0].permute(0, 2, 1, 3, 4)
                if len(model_out) == 3:
                    state_hidden = model_out[1]
                    tapped_features = model_out[2]
                else:
                    aux = model_out[1]
                    if isinstance(aux, list):
                        tapped_features = aux
                    else:
                        state_hidden = aux
            else:
                flow_pred = model_out.permute(0, 2, 1, 3, 4)
        elif clean_x is not None:
            extra_kwargs = {}
            if compute_alt_head:
                extra_kwargs["compute_alt_head"] = True
            model_out = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                clean_x=clean_x.permute(0, 2, 1, 3, 4),
                aug_t=aug_t,
                **action_mod_kwargs,
                **state_kwargs,
                **extra_kwargs,
            )
            # When compute_alt_head=True, the model APPENDS the alt
            # output as the final tuple element. Strip it off before
            # falling through to the existing state_hidden/tapped
            # unpack logic (which expects the legacy shapes).
            model_alt_raw = None
            if compute_alt_head and isinstance(model_out, tuple):
                model_alt_raw = model_out[-1]
                if len(model_out) == 2:
                    model_out = model_out[0]
                else:
                    model_out = model_out[:-1]
            if isinstance(model_out, tuple):
                flow_pred = model_out[0].permute(0, 2, 1, 3, 4)
                aux = model_out[1]
                if isinstance(aux, list):
                    tapped_features = aux
                else:
                    state_hidden = aux
            else:
                flow_pred = model_out.permute(0, 2, 1, 3, 4)
        elif classify_mode:
            # ``_cls_branch_modules`` resolves the head wherever
            # ``adding_cls_branch`` attached it (wrapper for the legacy
            # dmd2* users, inner model for the One-Forcing arm — see the
            # ``attach_to_model`` docstring for why that distinction is
            # load-bearing under DDP).
            _reg_tok, _cls_head, _ca_blocks = self._cls_branch_modules()
            flow_pred, logits = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                classify_mode=True,
                register_tokens=_reg_tok,
                cls_pred_branch=_cls_head,
                gan_ca_blocks=_ca_blocks,
                concat_time_embeddings=concat_time_embeddings,
                **action_mod_kwargs,
            )
            flow_pred = flow_pred.permute(0, 2, 1, 3, 4)
        elif regress_mode:
            flow_pred, logits = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                regress_mode=True,
                register_tokens_rgs=self._register_tokens_rgs,
                rgs_pred_branch=self._rgs_pred_branch,
                gan_ca_blocks_rgs=self._gan_ca_blocks_rgs,
                num_frames_rgs=self.num_frames,
                num_class_rgs=self.num_class,
                concat_time_embeddings=concat_time_embeddings,
                **action_mod_kwargs,
            )
            flow_pred = flow_pred.permute(0, 2, 1, 3, 4)
        else:
            extra_kwargs = {}
            if compute_alt_head:
                extra_kwargs["compute_alt_head"] = True
            model_out = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                **action_mod_kwargs,
                **state_kwargs,
                **extra_kwargs,
            )
            model_alt_raw = None
            if compute_alt_head and isinstance(model_out, tuple):
                model_alt_raw = model_out[-1]
                if len(model_out) == 2:
                    model_out = model_out[0]
                else:
                    model_out = model_out[:-1]
            if isinstance(model_out, tuple):
                flow_pred = model_out[0].permute(0, 2, 1, 3, 4)
                aux = model_out[1]
                if isinstance(aux, list):
                    tapped_features = aux
                else:
                    state_hidden = aux
            else:
                flow_pred = model_out.permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])

        # STUDENT-ONLY per-channel stat imposition. Single chokepoint: any
        # caller (training rollout, inference, eval) that gets a student
        # pred_x0 gets the imposed version, with no way to bypass it. The
        # transform is differentiable + scale/shift-invariant, so it sets
        # the per-channel stat externally without handing the student a
        # gradient on it. Disabled on teacher/critic (mode == ""). If the
        # mode is on but no target has been set yet (a student forward
        # outside a managed rollout, or a batch-size mismatch), we warn
        # loudly once and pass the latent through un-imposed rather than
        # crash the run — surfacing the gap without silently corrupting it.
        if self._impose_stat_mode and self._impose_stat_target is not None:
            from model.anti_collapse import impose_channel_stats
            _tgt_B = self._impose_stat_target["mean"].shape[0]
            if _tgt_B == pred_x0.shape[0] and pred_x0.shape[2] == \
                    self._impose_stat_target["mean"].shape[1]:
                pred_x0 = impose_channel_stats(
                    pred_x0, self._impose_stat_target, self._impose_stat_mode,
                )
            elif not self._impose_stat_warned:
                print(
                    "[WanDiffusionWrapper] impose_stat target shape "
                    f"{tuple(self._impose_stat_target['mean'].shape)} does not "
                    f"match pred_x0 {tuple(pred_x0.shape)} (B,C) — passing "
                    "through un-imposed. Check seed-target threading.",
                    flush=True,
                )
                self._impose_stat_warned = True
        elif self._impose_stat_mode and not self._impose_stat_warned:
            print(
                "[WanDiffusionWrapper] impose_stat mode "
                f"'{self._impose_stat_mode}' is ON but no seed target is set "
                "for this student forward — passing through un-imposed. The "
                "pipeline should call set_impose_stat_target before rollout.",
                flush=True,
            )
            self._impose_stat_warned = True

        # Alt head conversion (when present). Mirrors the main head's
        # flow→x0 conversion exactly so downstream code can treat
        # ``(flow_alt, pred_x0_alt)`` symmetrically with the main pair.
        flow_pred_alt = None
        pred_x0_alt = None
        if model_alt_raw is not None:
            flow_pred_alt = model_alt_raw.permute(0, 2, 1, 3, 4)
            pred_x0_alt = self._convert_flow_pred_to_x0(
                flow_pred=flow_pred_alt.flatten(0, 1),
                xt=noisy_image_or_video.flatten(0, 1),
                timestep=timestep.flatten(0, 1),
            ).unflatten(0, flow_pred_alt.shape[:2])

        # Cross-attention probe readout
        if has_probe and tapped_features is not None:
            noisy_start = tapped_features[0].shape[1] // 2 if clean_x is not None else 0
            # Compute tokens-per-frame from the noisy-side sequence length
            num_frames = noisy_image_or_video.shape[1]
            noisy_seq = tapped_features[0].shape[1] - noisy_start
            frame_seqlen = noisy_seq // num_frames
            # The probe's `n_chunks * num_frame_per_block` window must
            # exactly equal `num_frames` — otherwise the chunk-wise reshape
            # inside `StateProbeModule.forward` asserts/shape-errors.
            # In the rolling-staircase pipeline only the live-window forward
            # (12 frames = 4 slots x 3 fpb) satisfies this; priming forwards
            # (3 frames each) and commit forwards (3 frames each) do not.
            # Silently skip the probe for those and fall through to the
            # no-probe return — the taps are collected but discarded.
            probe_n_chunks = int(getattr(self, "_state_n_chunks", 0))
            # ``self._state_probe`` may be DDP-wrapped (when the trainer
            # builds a separate optimizer for state_probe and wraps it
            # for grad sync). DDP doesn't proxy arbitrary user attrs
            # through ``__getattr__``, so ``getattr(ddp_wrap, "num_frame_
            # per_block", 0)`` returns 0 unless the attribute is
            # explicitly set on the wrap. Unwrap before reading to make
            # this robust regardless of trainer-side fixups.
            probe_module = self._state_probe
            try:
                from torch.nn.parallel import DistributedDataParallel as _DDP
                if isinstance(probe_module, _DDP):
                    probe_module = probe_module.module
            except Exception:
                pass
            probe_fpb = int(getattr(
                probe_module, "num_frame_per_block", 0,
            ) or 0)
            expected_frames = probe_n_chunks * probe_fpb
            # Dual-view (AOO) teacher path feeds 2x frames (forward+reverse). The
            # probe runs on the FORWARD half only: StateProbeModule slices the
            # first n_chunks*chunk_tokens tokens and forward frames are first, and
            # frame_seqlen above is computed per-frame, so the reshape stays valid.
            # Accept exact (single-view) OR 2x (dual-view) the probe window.
            if expected_frames > 0 and num_frames in (expected_frames, 2 * expected_frames):
                # Memory-vs-grad-coverage trade: backproping through the
                # taps into the underlying DiT requires keeping the full
                # forward graph alive between the model forward and the
                # state_probe loss backward. With LoRA-active real_score
                # + 6 taps × ~28k tokens × 1536 dim, that pushes the
                # 95 GB H100 budget over the edge during the gen-step
                # (real_score forward graph + DMD aux loss graph + GAN
                # graph all coexist). Detach the taps so state_probe
                # backward only reaches the probe's own params; the
                # upstream model is supervised by other losses
                # (FlowPredLoss in the aux pass, action_critic
                # z-guidance via _x0). Gated by
                # ``self._state_probe_detach_taps`` so the trainer can
                # opt into full-graph mode if memory headroom permits.
                taps_for_probe = tapped_features
                if bool(getattr(self, "_state_probe_detach_taps", True)):
                    taps_for_probe = [t.detach() for t in tapped_features]
                state_preds, probe_hidden = self._state_probe(
                    taps_for_probe, noisy_start, frame_seqlen,
                )
                return flow_pred, pred_x0, state_preds.float(), probe_hidden

        # State-token readout: pool per chunk and map to z2/z7
        if has_state and state_hidden is not None:
            fpb = self._state_num_frame_per_block
            n_c = self._state_n_chunks
            B = state_hidden.shape[0]
            actual_frames = state_hidden.shape[1]
            if kv_cache is not None and actual_frames < n_c * fpb:
                actual_chunks = max(1, actual_frames // fpb)
                used = actual_chunks * fpb
                pooled = state_hidden[:, :used].reshape(B, actual_chunks, fpb, -1).mean(dim=2)
            else:
                pooled = state_hidden[:, :n_c * fpb].reshape(B, n_c, fpb, -1).mean(dim=2)
            readout_dtype = next(self._state_readout.parameters()).dtype
            state_preds = self._state_readout(pooled.to(readout_dtype)).float()
            return flow_pred, pred_x0, state_preds, pooled

        if logits is not None:
            return flow_pred, pred_x0, logits

        # Alt-head return: when ``compute_alt_head=True`` was passed
        # and the alt branch fired, return a 4-tuple. Callers know to
        # unpack ``(flow_pred, pred_x0, flow_pred_alt, pred_x0_alt)``.
        if pred_x0_alt is not None:
            return flow_pred, pred_x0, flow_pred_alt, pred_x0_alt
        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        """
        Update the current scheduler with the interface's static method
        """
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(
            SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(
            SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(
            SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        """
        A few custom initialization steps that should be called after the object is created.
        Currently, the only one we have is to bind a few methods to scheduler.
        We can gradually add more methods here if needed.
        """
        self.get_scheduler()
