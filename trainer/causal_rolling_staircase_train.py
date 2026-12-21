"""Phase-1 rolling-staircase DMD trainer for action-aware video world models.

One ride per DDP rank per step. Per-ride flow:

  1) Load ride metadata (zarr_path, prompt_embeds, n_latent_frames) from
     `ZarrRideDataset`.
  2) Lazily load the full-ride latents + z-actions via the dataset's
     `load_latent_chunk` and `encode_z_actions_window` helpers.
  3) Run the `RollingStaircaseTrainingPipeline`:
       - Prime the KV cache with 9 clean GT frames (t=0 forwards).
       - Warmup: lockstep-denoise 4 pure-noise blocks all the way to clean.
       - Transition: commit slot 0 to KV, re-noise sliced clean slots 1-3 to
         [250, 500, 750] and sample fresh noise for new slot 3.
       - Steady-state rolling: one action per step, grad on slot 0 + one
         random aux slot in {1,2,3}, yielded as RollingStepOutput records.
  4) For each emitted record, compute DMD + GAN + optional MSE and accumulate
     gradients into the generator; apply `optimizer.step()` after each ride
     (respecting `max_grad_norm`).
  5) Checkpoint + W&B log + periodic visualization.

This trainer is deliberately self-contained (does NOT inherit from the large
`CausalLoRADiffusionTrainer`): the phase-1 surface is much smaller and the
ride-level loop differs substantially.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.amp.autocast_mode import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from omegaconf import OmegaConf

# wandb is optional (disabled on non-main ranks or via config).
try:
    import wandb  # type: ignore
    _HAS_WANDB = True
except Exception:  # pragma: no cover
    wandb = None  # type: ignore
    _HAS_WANDB = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Legacy DMD2B2BLAM_Staircase model removed. Subclasses (ActionForcingDMDTrainer
# being the only live one) override ``_build_model`` to instantiate their own
# DMD class (e.g. ``ActionForcingDMD``).
from pipeline.rolling_staircase_training import (
    RollingStaircaseTrainingPipeline,
    RollingStepOutput,
)
from utils.multislot_vis import MultislotVisRecorder
from utils.ride_slot_batcher import PerSlotRideBatcher
from utils.zarr_dataset import ZarrRideDataset
from utils.distributed import barrier


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _is_bnb_optimizer_state(sd: dict) -> bool:
    """True if ``sd`` was written by a bitsandbytes 8-bit optimizer (quantised state1/state2 + qmaps)."""
    if "__bnb_optimizer_quant_state__" in sd:
        return True
    for v in (sd.get("state") or {}).values():
        if isinstance(v, dict) and ("state1" in v or "qmap1" in v or "__bnb_optimizer_quant_state__" in v):
            return True
    return False


def load_optimizer_state_for_resume(opt, sd: dict, name: str) -> None:
    """Restore optimizer STATE from a checkpoint while the CONFIG keeps the hyper-parameters (2026-12-11).

    * torch's ``load_state_dict`` also restores each group's lr / betas / eps / weight_decay from the checkpoint, so a
      branch launched at a new lr from a parent checkpoint silently kept the parent's lr. The constructed (config)
      hyper-parameters are put back after the load; any difference is logged.
    * Optimizer type changed (bitsandbytes 8-bit <-> torch AdamW): the quantised moments cannot be converted, so the
      Adam moments restart from zero (logged loudly); the fp32 master weights and everything else are kept.
    """
    live_bnb = type(opt).__module__.startswith("bitsandbytes")
    saved_bnb = _is_bnb_optimizer_state(sd)
    constructed = [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]
    if live_bnb != saved_bnb:
        sd = dict(sd)
        sd.pop("__bnb_optimizer_quant_state__", None)
        n_lost = len(sd.get("state") or {})
        sd["state"] = {}
        logging.warning("[opt-resume %s] optimizer type changed (checkpoint %s -> live %s): Adam moments of %d tensors "
                        "RESET to zero; fp32 masters kept", name, "8-bit" if saved_bnb else "torch",
                        "8-bit" if live_bnb else "torch", n_lost)
    opt.load_state_dict(sd)
    if len(constructed) != len(opt.param_groups):
        raise RuntimeError(f"[opt-resume {name}] param group count changed on load "
                           f"({len(constructed)} -> {len(opt.param_groups)})")
    for gi, (g, want) in enumerate(zip(opt.param_groups, constructed)):
        diff = {}
        for k in set(g) | set(want):
            if k == "params":
                continue
            try:
                same = bool(g.get(k) == want.get(k))
            except Exception:
                same = False
            if not same:
                diff[k] = f"{g.get(k)} -> {want.get(k)}"
        if diff:
            logging.info("[opt-resume %s] group %d: checkpoint hyper-parameters replaced by config: %s", name, gi, diff)
        params = g["params"]
        g.clear()
        g.update(want)
        g["params"] = params


def _ride_metadata_collate(batch: List[dict]) -> List[dict]:
    """Keep ride metadata as a Python list; latents are loaded in-ride."""
    return batch


def _load_ride_tensors_cpu_part(
    dataset: ZarrRideDataset,
    meta: dict,
    *,
    max_frames: Optional[int] = None,
    random_window: bool = False,
    win_start: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """CPU-side ride load: zarr disk read of latents + motion .npy +
    prompt_embeds tensor. Skips the ss_vae forward (GPU work) and the
    .to(device) H2D transfers — those go in ``_finalize_ride_to_gpu``.

    Safe to call from a worker thread (no CUDA work, no GIL hot-spots
    inside the dataset's ss_vae path). Used by the action-forcing
    trainer's prefetch executor to overlap disk I/O of the next ride
    with the current step's compute.

    ``max_frames`` caps how many latent frames are loaded. With
    ``random_window=False`` (default) the FIRST ``max_frames`` are loaded
    (``[0:N]``); with ``random_window=True`` a RANDOM chunk-aligned window
    ``[r:r+N]`` of the full ride is loaded instead, so over training the
    model sees the whole ride (not just its head) — more data from long
    rides. The offset ``r`` is threaded to ``_finalize_ride_to_gpu`` (as
    ``win_start``) so latents, z_actions and motion all use the SAME window.
    """
    from utils.zarr_dataset import _LATENTS_PER_MOTION_CHUNK as _MCHUNK
    zarr_path = meta["zarr_path"]
    full_n = int(meta["n_latent_frames"])
    # 2026-12-11 direction sampler: an EXPLICIT chunk-aligned start (the segment [win_start, win_start+max_frames)).
    _forced_start = win_start
    if _forced_start is not None:
        _forced_start = int(_forced_start)
        if _forced_start < 0 or _forced_start % _MCHUNK != 0 or _forced_start >= full_n:
            raise ValueError(f"win_start={_forced_start} invalid for ride of {full_n} latents (chunk {_MCHUNK})")
        full_n_eff = full_n - _forced_start
    else:
        full_n_eff = full_n
    n_latent_frames = full_n_eff
    if max_frames is not None:
        n_latent_frames = min(full_n_eff, int(max_frames))
    if n_latent_frames <= 0:
        return None

    # Window start: forced (direction sampler), else 0 (head) or a random chunk-aligned offset into the ride.
    win_start = 0 if _forced_start is None else _forced_start
    if _forced_start is None and random_window and full_n > n_latent_frames:
        max_off_chunks = (full_n - n_latent_frames) // _MCHUNK
        if max_off_chunks > 0:
            import random as _random
            win_start = _MCHUNK * _random.randint(0, max_off_chunks)

    try:
        latents_cpu = ZarrRideDataset.load_latent_chunk(
            zarr_path, win_start, win_start + n_latent_frames,
        )
    except Exception as e:
        logging.warning("load_latent_chunk failed for %s: %s", zarr_path, e)
        return None

    prompt_embeds = meta["prompt_embeds"]
    if not isinstance(prompt_embeds, torch.Tensor):
        prompt_embeds = torch.tensor(prompt_embeds)
    if prompt_embeds.dim() == 2:
        prompt_embeds = prompt_embeds.unsqueeze(0)

    # Per-latent-frame motion magnitude (CPU numpy → CPU tensor), sliced to
    # the SAME [win_start : win_start+N] window as the latents.
    motion_mag: Optional[torch.Tensor] = None
    mag_loader = getattr(dataset, "load_motion_magnitudes", None)
    if mag_loader is not None:
        try:
            mag_np = mag_loader(zarr_path, win_start + n_latent_frames)
            motion_mag = torch.from_numpy(
                mag_np[win_start : win_start + n_latent_frames]
            )
        except Exception as e:
            logging.warning(
                "load_motion_magnitudes failed for %s: %s — offset "
                "picker will fall back to uniform sampling for this ride",
                zarr_path, e,
            )

    return {
        "zarr_path": zarr_path,
        "n_latent_frames": n_latent_frames,
        "win_start": win_start,                     # ride-frame offset of [0]
        "latents_cpu": latents_cpu,                # [T, C, H, W] CPU
        "prompt_embeds_cpu": prompt_embeds,        # [1, L, C_txt] CPU
        "motion_mag": motion_mag,                  # [T] float32 CPU or None
    }


def _finalize_ride_to_gpu(
    cpu_part: Dict[str, Any],
    dataset: ZarrRideDataset,
    device: torch.device,
    dtype: torch.dtype,
    *,
    action_dims: Optional[List[int]] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    """Main-thread GPU-finishing of a CPU-prefetched ride: ss_vae encode
    of z_actions on the dataset's ss_vae device + H2D copy of
    latents/z_actions/prompt_embeds onto the trainer device.

    Must be called from the main thread (default CUDA stream) so the
    ss_vae forward doesn't contend with the trainer's own forward.
    """
    zarr_path = cpu_part["zarr_path"]
    n_latent_frames = cpu_part["n_latent_frames"]
    win_start = int(cpu_part.get("win_start", 0))   # ride-frame offset of [0]

    try:
        resolved = zarr_path
        if resolved not in dataset._attrs_by_path:  # pylint: disable=protected-access
            resolved = str(Path(zarr_path).resolve())
        # Encode z_actions for the SAME [win_start : win_start+N] window the
        # latents/motion were loaded from (win_start=0 -> the head, original
        # behaviour). The bound (2nd arg) must cover the window end.
        z_actions = dataset.encode_z_actions_window(
            resolved, win_start + n_latent_frames,
            win_start, win_start + n_latent_frames,
        )
    except Exception as e:
        logging.warning("encode_z_actions_window failed for %s: %s", zarr_path, e)
        return None

    z_actions_full = z_actions              # Dec-10: full motion code (8-D tanh-PCA) kept for the v14e-style critic
    if action_dims is not None:
        z_actions = z_actions[..., action_dims]

    latents_cpu: torch.Tensor = cpu_part["latents_cpu"]
    prompt_embeds_cpu: torch.Tensor = cpu_part["prompt_embeds_cpu"]
    return {
        "latents": latents_cpu.unsqueeze(0).to(device=device, dtype=dtype),         # [1, T, C, H, W]
        "z_actions": z_actions.unsqueeze(0).to(device=device, dtype=dtype),         # [1, T, action_dim]
        "z_actions_full": z_actions_full.unsqueeze(0).to(device=device, dtype=dtype),   # [1, T, 8] (critic only)
        "prompt_embeds": prompt_embeds_cpu.to(device=device, dtype=dtype),          # [1, L, C_txt]
        "zarr_path": zarr_path,
        "n_latent_frames": n_latent_frames,
        "motion_mag": cpu_part["motion_mag"],                                       # [T] float32 CPU, or None
        "win_start": win_start,   # ride-latent offset of [0]; 0 -> latents[:, 0] is Wan's special 1-frame HEAD latent
    }


def _load_ride_tensors(
    dataset: ZarrRideDataset,
    meta: dict,
    device: torch.device,
    dtype: torch.dtype,
    *,
    action_dims: Optional[List[int]] = None,
    max_frames: Optional[int] = None,
    random_window: bool = False,
) -> Optional[Dict[str, torch.Tensor]]:
    """Synchronous full ride load: CPU disk read + GPU finalize. Kept
    as the single-call entry point used by the existing rolling
    staircase trainer; the action-forcing trainer overrides this with
    a prefetched two-phase pipeline (see
    ``_load_ride_tensors_cpu_part`` + ``_finalize_ride_to_gpu``).
    """
    cpu_part = _load_ride_tensors_cpu_part(
        dataset, meta, max_frames=max_frames, random_window=random_window,
    )
    if cpu_part is None:
        return None
    return _finalize_ride_to_gpu(
        cpu_part, dataset, device, dtype, action_dims=action_dims,
    )


# ---------------------------------------------------------------------------
# Main trainer class
# ---------------------------------------------------------------------------
class RollingStaircaseDMDTrainer:
    """Phase-1 rolling-staircase DMD trainer."""

    def __init__(self, config_path_or_obj):
        """Construct the trainer from either a YAML path or a pre-loaded
        OmegaConf DictConfig.

        Accepting the in-memory object avoids the race-condition that
        bit us on first launch: when ``main()`` rewrote a merged tmp
        YAML on every rank concurrently, a late rank could ``load``
        another rank's half-written truncation and quietly drop keys
        like ``denoising_loss_type``. Passing the DictConfig directly
        from ``main()`` sidesteps disk entirely.
        """
        if isinstance(config_path_or_obj, (str, Path)):
            self.config = OmegaConf.load(str(config_path_or_obj))
            self.config_path = str(config_path_or_obj)
        else:
            # DictConfig / ListConfig / dict — treat as already loaded.
            self.config = config_path_or_obj
            self.config_path = "<in-memory>"

        # CF-parity #4: enable TF32 globally. No-op for our bf16 hot path,
        # but matches CF's ``Trainer.__init__`` (Causal-Forcing/trainer/
        # distillation.py:22-23) and helps any fp32 fallback paths.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # DDP setup.
        self._setup_distributed()
        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)

        self.is_main_process = self.rank == 0
        self._configure_logging()

        # CF-parity #3: per-rank seeding. CF (Causal-Forcing/trainer/
        # distillation.py:36-41) draws a single seed on rank 0, broadcasts
        # it, then offsets by ``global_rank`` so each rank's stochastic
        # ops are decorrelated. PyTorch's default /dev/urandom seeding
        # already gives this in practice, but doing it explicitly makes
        # the run reproducible from a single seed and matches CF's code
        # path byte-for-byte.
        self._seed_per_rank()

        # Mixed precision dtype.
        self.use_mixed_precision = bool(getattr(self.config, "mixed_precision", True))
        self.autocast_dtype = torch.bfloat16 if self.use_mixed_precision else torch.float32
        self.dtype = torch.bfloat16 if self.use_mixed_precision else torch.float32

        if self.is_main_process:
            logging.info("Rolling-Staircase DMD: world_size=%d rank=%d local_rank=%d",
                         self.world_size, self.rank, self.local_rank)
            logging.info("Config:\n%s", OmegaConf.to_yaml(self.config))

        # Build model, pipeline, dataset, optimizer.
        self._build_model()
        self._build_pipeline()
        self._build_dataset()
        self._build_optimizer()
        self._build_action_teacher()
        self._init_wandb()
        self._init_vis_recorder()

        # Training state.
        self.step = 0
        self._maybe_resume()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _setup_distributed(self) -> None:
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            # Bump the NCCL watchdog / barrier timeout from PyTorch's
            # default 10 min to 60 min. Rationale: rank 0 periodically
            # blocks for several minutes during the visualization flush
            # (VAE decode + mp4 encode + wandb upload), while every other
            # rank waits at an all-reduce on the very next rolling step.
            # At the default 10 min this tripped the watchdog on jobs
            # 4249138 / 4251723 / 4251724 when the flush ran long.
            # Configurable via `nccl_timeout_minutes` (default 60).
            from datetime import timedelta
            timeout_min = int(
                getattr(self.config, "nccl_timeout_minutes", 60)
            )
            dist.init_process_group(
                backend="nccl",
                timeout=timedelta(minutes=timeout_min),
            )
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ.get("LOCAL_RANK", self.rank % torch.cuda.device_count()))
        else:
            self.rank = 0
            self.world_size = 1
            self.local_rank = 0

    def _configure_logging(self) -> None:
        level = logging.INFO if self.is_main_process else logging.WARNING
        logging.basicConfig(
            level=level,
            format=f"%(asctime)s [rank {self.rank}] %(levelname)s %(message)s",
        )
        # ``basicConfig`` is a SILENT NO-OP when any import (torch elastic,
        # wandb, ...) has already installed a root handler -- the level above
        # is then never applied, root stays at the WARNING default, and every
        # ``logging.info`` in the trainer vanishes (measured: INFO count = 0
        # in full run logs, 2026-08-24). Set the level explicitly; this
        # touches no handlers, so deliberately-installed ones are preserved.
        logging.getLogger().setLevel(level)

    def _seed_per_rank(self) -> None:
        """Set ``(seed + global_rank)`` on torch / cuda / numpy / random.

        Mirrors Causal-Forcing's pattern at ``Causal-Forcing/trainer/
        distillation.py:36-41``: when ``config.seed == 0`` rank 0 draws a
        random uint32 and broadcasts it; otherwise the configured seed
        is used directly. Each rank then offsets by its global rank so
        per-rank stochastic ops (DMD timestep sampling, ``add_noise``
        noise) are decorrelated. Lockstep ops we actually need synced
        (``exit_flag`` selection, future ``num_generated_blocks``) are
        explicit ``dist.broadcast``-es elsewhere.
        """
        import random as _py_random
        try:
            import numpy as _np
            _has_numpy = True
        except Exception:
            _has_numpy = False

        cfg_seed = int(getattr(self.config, "seed", 0) or 0)
        if cfg_seed == 0:
            if dist.is_initialized():
                seed_t = torch.randint(
                    1, 2**31 - 1, (1,), device=self.device, dtype=torch.long,
                )
                dist.broadcast(seed_t, src=0)
                cfg_seed = int(seed_t.item())
            else:
                cfg_seed = int(torch.randint(1, 2**31 - 1, (1,)).item())
            try:
                OmegaConf.update(self.config, "seed", cfg_seed, merge=True)
            except Exception:
                pass

        rank_seed = cfg_seed + int(self.rank)
        torch.manual_seed(rank_seed)
        torch.cuda.manual_seed_all(rank_seed)
        _py_random.seed(rank_seed)
        if _has_numpy:
            _np.random.seed(rank_seed % (2**32 - 1))

        if self.is_main_process:
            logging.info(
                "[seed] base=%d rank_seed=%d (per-rank offset by global rank)",
                cfg_seed, rank_seed,
            )

    def _build_model(self) -> None:
        raise NotImplementedError(
            "RollingStaircaseDMDTrainer._build_model is abstract — the "
            "legacy DMD2B2BLAM_Staircase model has been removed. Subclasses "
            "must override _build_model and set self.model to their own "
            "DMD class (e.g. ActionForcingDMD)."
        )

    def _build_pipeline(self) -> None:
        cfg = self.config
        denoising_step_list = list(getattr(cfg, "denoising_step_list", [1000, 750, 500, 250]))
        num_frame_per_block = int(getattr(cfg, "num_frame_per_block", 3))
        local_attn_size = int(getattr(cfg, "local_attn_size", 21))
        kv_frames_total = int(getattr(cfg, "kv_frames_total", 21))
        kv_committed_max_frames = int(getattr(cfg, "kv_committed_max_frames", 9))
        prime_kv_frames = int(getattr(cfg, "prime_kv_frames", 9))

        # Live-window topology. Defaults preserve the historical 4x1
        # behavior (4 slots, 1 pass per rolling step). Set
        # `num_live_slots: 2` + `passes_per_step: 2` in the config for
        # the 2x2 ladder ([1.0, 0.5] decay + [500, 1000] ladder).
        num_live_slots = int(getattr(cfg, "num_live_slots", 4))
        passes_per_step = int(getattr(cfg, "passes_per_step", 1))
        default_decay = (
            [1.0, 0.75, 0.5, 0.25] if num_live_slots == 4 else [1.0, 0.5]
        )
        action_decay_slot = tuple(
            getattr(cfg, "action_decay_per_slot", default_decay)
        )

        # ``disable_renoise``: when True the pipeline keeps slided slots at
        # t=0 (LongLive-style sequential rollout, ladder degenerates to
        # ``[0, 0, 0, max_t]``); when False each carryover slot is renoised
        # to its ladder rung so the live window always carries a full
        # rolling-staircase ladder. Phase-1 REQUIRES False so the four-rung
        # ODE ladder ``[1000, 625, 500, 312.5]`` is actually exercised in
        # steady state.
        #
        # We default to False here (Phase-1 contract). The pipeline's own
        # constructor still defaults to True for backward compatibility
        # with older single-rung scripts; this trainer overrides that
        # intentionally so a missing YAML key doesn't silently downgrade
        # the rolling staircase to LongLive sequential mode.
        disable_renoise = bool(getattr(cfg, "disable_renoise", False))
        self.pipeline = RollingStaircaseTrainingPipeline(
            denoising_step_list=denoising_step_list,
            scheduler=self.model.scheduler,
            generator=self.model.generator,
            num_frame_per_block=num_frame_per_block,
            num_slots=num_live_slots,
            passes_per_step=passes_per_step,
            action_decay_per_slot=action_decay_slot,
            prime_kv_frames=prime_kv_frames,
            kv_frames_total=kv_frames_total,
            kv_committed_max_frames=kv_committed_max_frames,
            local_attn_size=local_attn_size,
            action_projection=self.model.action_projection,
            action_token_projection=self.model.action_token_projection,
            real_score_num_gt_chunks=int(getattr(cfg, "real_score_num_gt_chunks", 2)),
            disable_renoise=disable_renoise,
        )
        if self.is_main_process:
            logging.info(
                "Pipeline: disable_renoise=%s (False = full rolling staircase, "
                "True = LongLive-style sequential)",
                disable_renoise,
            )
        # The DMD model's slot-loss helper needs the pipeline for optional
        # ride-aware conditioning (not currently used). We store a reference.
        setattr(self.model, "_staircase_pipeline", self.pipeline)

    def _build_dataset(self) -> None:
        cfg = self.config
        encoded_root = str(cfg.encoded_root)
        caption_root = str(cfg.caption_root)
        motion_root = str(cfg.motion_root)
        ss_vae_checkpoint = str(cfg.ss_vae_checkpoint)
        min_ride_frames = int(getattr(cfg, "min_ride_frames", 64))
        max_rides = getattr(cfg, "max_rides", None)

        # Optional ride-length ordering. When ``sort_rides_by_length`` is
        # "asc" (shortest→longest) or "desc", the dataset sorts its
        # internal ride list after indexing and the DistributedSampler
        # runs with shuffle=False so the sort order is preserved
        # on-the-wire. With "asc", rank r consumes rides at indices
        # [r, r+W, r+2W, ...] of the sorted list — strictly increasing
        # length, interleaved across ranks. With "none" (default) rides
        # are in glob-sorted path order and the sampler shuffles every
        # epoch, matching v14/ODE behavior.
        sort_mode = getattr(cfg, "sort_rides_by_length", None)
        if sort_mode in ("none", "", None):
            sort_mode = None
        elif sort_mode not in ("asc", "desc"):
            raise ValueError(
                f"sort_rides_by_length must be one of "
                f"{{None, 'none', 'asc', 'desc'}}; got {sort_mode!r}"
            )

        # Manifest cache: rank-0 writes after a fresh scan; every rank
        # reads on subsequent runs and skips the ~30-min scan when the
        # cache version + encoded_root match. Lives under the run's
        # log_dir so distinct configs (different encoded_roots) get
        # distinct caches automatically. ``log_dir`` may be a string;
        # let pathlib handle the join.
        _log_dir = getattr(cfg, "log_dir", None)
        _manifest_cache = (
            str(Path(_log_dir) / ".ride_manifest.pt")
            if _log_dir else None
        )
        self.dataset = ZarrRideDataset(
            encoded_root=encoded_root,
            caption_root=caption_root,
            motion_root=motion_root,
            ss_vae_checkpoint=ss_vae_checkpoint,
            min_ride_frames=min_ride_frames,
            device="cpu",
            max_rides=int(max_rides) if max_rides is not None else None,
            sort_by_length=sort_mode,
            cache_path=_manifest_cache,
        )

        # Holdout exclusion (config-set). ``holdout_zarr_list`` points at a
        # text file of zarr basenames (one per line, '#' comments allowed);
        # those rides are dropped from the TRAINING dataset so the model
        # never trains on them (they back the held-out eval). Applied here,
        # post-construction and BEFORE the sampler, so the DistributedSampler
        # indexes the filtered ride list. Works regardless of cache/scan
        # path. Leave unset/null to disable (e.g. the weunz_hold_plus preset,
        # which deliberately INCLUDES the holdout in training).
        holdout_list = getattr(cfg, "holdout_zarr_list", None)
        holdout_names = set()
        if holdout_list:
            hp = Path(str(holdout_list))
            if not hp.exists():
                raise FileNotFoundError(
                    f"holdout_zarr_list={hp} does not exist."
                )
            for line in hp.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    holdout_names.add(line)
        if holdout_names:
            _before = len(self.dataset._rides)
            self.dataset._rides = [
                r for r in self.dataset._rides
                if Path(r[0]).name not in holdout_names
            ]
            _removed = _before - len(self.dataset._rides)
            logging.info(
                "[holdout] excluded %d/%d rides from training "
                "(%d listed in %s) -> %d training rides remain.",
                _removed, _before, len(holdout_names),
                str(holdout_list), len(self.dataset._rides),
            )
            if _removed == 0:
                logging.warning(
                    "[holdout] 0 rides excluded — none of the %d listed "
                    "names matched this encoded_root's rides. Check the "
                    "list matches the dataset (e.g. weunz vs weu).",
                    len(holdout_names),
                )

        shuffle_rides = (sort_mode is None)
        self.sampler = DistributedSampler(
            self.dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle_rides,
            drop_last=True,
        ) if self.world_size > 1 else None

        self.dataloader = DataLoader(
            self.dataset,
            batch_size=1,
            sampler=self.sampler,
            shuffle=(self.sampler is None and shuffle_rides),
            num_workers=int(getattr(cfg, "num_workers", 2)),
            pin_memory=False,
            collate_fn=_ride_metadata_collate,
        )

        # Optional action-dims projection (for z_action subset).
        action_dims = getattr(cfg, "action_dims", None)
        self.action_dims: Optional[List[int]] = list(action_dims) if action_dims is not None else None
        # Startup consistency check (2026-12-10): the pca_raw encoder's throttle/steer are PCA dims [0, 1]; the base
        # YAML still carries the ss_vae-era [2, 7], which would silently select the wrong components.
        _enc = os.environ.get("ARRWM_ACTION_ENCODER", str(getattr(cfg, "teacher_action_encoder", "")))
        if str(_enc).lower() == "pca_raw" and self.action_dims is not None and list(self.action_dims) != [0, 1]:
            raise ValueError(f"ARRWM_ACTION_ENCODER=pca_raw requires action_dims=[0, 1]; got {self.action_dims}")
        self.max_ride_frames = getattr(cfg, "max_ride_frames", None)

    def _fake_optimizer_params(self) -> List[torch.nn.Parameter]:
        """Every parameter ``fake_optimizer`` owns, across ALL param groups.

        Was ``fake_optimizer.param_groups[0]["params"]`` at four clip
        sites. That is correct only while the optimizer has exactly one
        group; ``gan_of_head_lr`` adds a second (the One-Forcing disc
        head), and reading group 0 alone would leave the head's gradients
        UNCLIPPED — silently, because the clip returns a norm over the
        params it was handed and nothing compares that against the
        optimizer's contents. With one group this returns exactly
        ``param_groups[0]["params"]``, in the same order, so the
        single-group path is byte-identical.
        """
        opt = getattr(self, "fake_optimizer", None)
        if opt is None:
            return []
        return [p for g in opt.param_groups for p in g["params"]]

    def _build_optimizer(self) -> None:
        cfg = self.config
        lr = float(getattr(cfg, "lr", 1e-5))
        betas = tuple(getattr(cfg, "betas", [0.9, 0.999]))
        eps = float(getattr(cfg, "eps", 1e-8))
        wd = float(getattr(cfg, "weight_decay", 0.0))

        # Generator-only: inner DiT + action_projection (if trainable).
        trainable_params: List[torch.nn.Parameter] = []
        trainable_params.extend(
            p for p in self.model.generator.model.parameters() if p.requires_grad
        )
        if self.model.action_projection is not None:
            ap_trainable = bool(getattr(cfg, "train_action_projection", False))
            for p in self.model.action_projection.parameters():
                p.requires_grad_(ap_trainable)
                if ap_trainable:
                    trainable_params.append(p)

        # Stream-B action-token projection. Paired with `action_projection`
        # in both training distribution and DDP handling (both live on
        # `BaseModel`, outside the generator DDP wrapper, and need manual
        # grad all-reduce — see `_all_reduce_extra_trainable_grads`).
        # Defaults to trainable for the same reason `action_projection`
        # does: the ODE student's two action streams are *paired* during
        # distillation, so training one while freezing the other would
        # introduce a calibration mismatch between the streams as the DiT
        # drifts under DMD.
        if self.model.action_token_projection is not None:
            atp_trainable = bool(
                getattr(cfg, "train_action_token_projection", False)
            )
            for p in self.model.action_token_projection.parameters():
                p.requires_grad_(atp_trainable)
                if atp_trainable:
                    trainable_params.append(p)

        # Optional 8-bit AdamW (bitsandbytes) for the big gen + critic
        # optimizers — cuts optimizer state ~4x (fp32 m/v -> 8-bit blocks),
        # freeing ~20 GB across the two 1.3B optimizers so the GAN-R1 +
        # aux-teacher budget fits with a FULL fine-tune critic. Falls back
        # to torch AdamW if bitsandbytes is unavailable. Used by both the
        # legacy single-optimizer path AND the K-LoRA per-rung path below.
        _use_8bit = bool(getattr(cfg, "use_8bit_adam", False))
        _AdamW = torch.optim.AdamW
        if _use_8bit:
            try:
                from bitsandbytes.optim import AdamW8bit as _AdamW
                if self.is_main_process:
                    logging.info(
                        "[opt] use_8bit_adam=True: AdamW8bit for gen + critic"
                    )
            except Exception as _e:
                _AdamW = torch.optim.AdamW
                if self.is_main_process:
                    logging.warning(
                        "[opt] use_8bit_adam=True but bitsandbytes import "
                        "failed (%s); falling back to torch AdamW", _e,
                    )
        # 2026-12-11 (user: "Switch to standard fp32 adam"): torch AdamW, fused kernel. With fp32 master weights the
        # optimizer steps the fp32 masters, so exp_avg / exp_avg_sq are created fp32 (no 8-bit flush of small v).
        if _AdamW is torch.optim.AdamW and torch.cuda.is_available() and bool(getattr(cfg, "adamw_fused", True)):
            import functools
            _AdamW = functools.partial(torch.optim.AdamW, fused=True)
            if self.is_main_process:
                logging.info("[opt] torch AdamW (fp32 state, fused=True) for gen + critic")

        # Phased DMD K-LoRA: K named ``rung_k`` adapters on the
        # student. Build one AdamW per rung so each adapter's
        # optimizer state is isolated (and the user can later set
        # per-rung LR knobs if needed). Off by default = single
        # AdamW over the union of trainable params (legacy path).
        phase_lora_on = bool(
            getattr(cfg, "student_phase_lora_enabled", False)
        )
        phase_K = int(getattr(cfg, "student_phase_lora_K", 0)) if phase_lora_on else 0
        self.phase_lora_optimizers: List[torch.optim.Optimizer] = []

        if phase_lora_on and phase_K > 0:
            # Unwrap DDP / peft outermost so named_parameters() yields
            # the rung_k.lora_A / lora_B keys; DDP at this point is
            # not yet wrapped (build_optimizer runs before DDP wrap),
            # so generator.model is the PeftModel directly.
            gen_module = self.model.generator.model
            global_extras = [
                p for p in trainable_params
                if not any(p is q for q in gen_module.parameters())
            ]
            # Build one AdamW per K ODE rung. The optional flash
            # adapter (created by
            # ``student_phase_lora_flash_adapter_enabled=true``) gets
            # its own AdamW appended after the K rung optimizers.
            adapter_names = [f"rung_{k}" for k in range(phase_K)]
            if bool(
                getattr(cfg, "student_phase_lora_flash_adapter_enabled", False)
            ):
                adapter_names.append("rung_flash")
            # student_phase_lora_lr_mult (default 1.0): scale ONLY the LoRA
            # param groups' lr (the per-rung + flash adapters), leaving any
            # global trainables (action heads, etc.) at the base lr. Lets the
            # frozen-base LoRA train faster to offset its lower capacity,
            # without disturbing the heads. mult=1.0 => byte-identical.
            _plr_mult = float(getattr(cfg, "student_phase_lora_lr_mult", 1.0))
            _plr_lr = lr * _plr_mult
            for slot_idx, name in enumerate(adapter_names):
                rung_params = [
                    p for n, p in gen_module.named_parameters()
                    if p.requires_grad and "lora_" in n and f".{name}." in n
                ]
                if not rung_params:
                    raise RuntimeError(
                        f"phase LoRA: {name} has no trainable params "
                        f"(check student_phase_lora_K / "
                        f"freeze_base / flash_adapter_enabled)."
                    )
                # rung_0 also owns any global trainables (action heads, etc.)
                # so they step exactly once per iter — keep THOSE at the base
                # lr while the LoRA group uses the (multiplied) phase-LoRA lr.
                if slot_idx == 0 and global_extras:
                    self.phase_lora_optimizers.append(
                        _AdamW(
                            [{"params": rung_params, "lr": _plr_lr},
                             {"params": global_extras, "lr": lr}],
                            lr=_plr_lr, betas=betas, eps=eps, weight_decay=wd,
                        )
                    )
                else:
                    self.phase_lora_optimizers.append(
                        _AdamW(
                            rung_params, lr=_plr_lr, betas=betas, eps=eps,
                            weight_decay=wd,
                        )
                    )
            # ``self.optimizer`` aliases rung_0 so existing
            # ``.step()`` / ``.zero_grad()`` call sites also drive
            # the global heads + rung_0; the trainer iter loop
            # additionally steps the remaining ``phase_lora_optimizers``.
            self.optimizer = self.phase_lora_optimizers[0]
        else:
            self.optimizer = _AdamW(
                trainable_params, lr=lr, betas=betas, eps=eps, weight_decay=wd
            )
        self.max_grad_norm = float(getattr(cfg, "max_grad_norm", 1.0))
        # 2026-12-11 fp32 MASTER WEIGHTS (user: "Make it fp32 master weights"). bf16 params + (8-bit) AdamW at lr ~1e-5
        # round most updates away (measured: only 3% of the generator's |w|>=0.01 weights moved in 100 steps). The
        # optimizer now keeps an fp32 master of every bf16 parameter and applies the update there (utils/master_weights).
        self.fp32_master_weights = bool(getattr(cfg, "fp32_master_weights", True))
        if self.fp32_master_weights:
            from utils.master_weights import install_fp32_master
            for _o in ([self.optimizer] + [o for o in self.phase_lora_optimizers if o is not self.optimizer]):
                if any(p.dtype != torch.float32 for g in _o.param_groups for p in g["params"]):
                    install_fp32_master(_o, name="generator",
                                        offload=str(getattr(cfg, "fp32_master_offload", "cpu")))
            if self.is_main_process:
                logging.info("[opt] fp32 master weights ON for the generator optimizer(s) (offload=%s)",
                             str(getattr(cfg, "fp32_master_offload", "cpu")))
        # Phase-LoRA per-rung clip threshold. LoRA adapters have far
        # fewer params than the full DiT, so their gradient norms are
        # naturally smaller and the global max_grad_norm (tuned for
        # full fine-tune) may never bind. A tighter dedicated value
        # protects each adapter's Adam second-moment memory from GAN
        # gradient spikes (rung_flash absorbs the full adversarial
        # gradient alone). Defaults to max_grad_norm when unset.
        self.phase_lora_max_grad_norm = float(
            getattr(
                cfg, "student_phase_lora_max_grad_norm", self.max_grad_norm,
            )
        )

        # ------------------------------------------------------------------
        # Fake-score optimizer (only when fake-score updates are enabled).
        # Separate AdamW over fake_score.model parameters; stepped at the
        # end of every iter alongside the generator optimizer (1:1 cadence
        # per `dfake_gen_update_ratio=1` default in the config).
        # ------------------------------------------------------------------
        self.fake_optimizer: Optional[torch.optim.Optimizer] = None
        self.fake_score_updates_enabled = bool(
            getattr(cfg, "fake_score_updates_enabled", False)
        )
        self.dfake_gen_update_ratio = int(
            getattr(cfg, "dfake_gen_update_ratio", 1)
        )
        if self.fake_score_updates_enabled:
            fake_lr = float(getattr(cfg, "fake_lr", lr))
            fake_betas = tuple(getattr(cfg, "fake_betas", betas))
            fake_eps = float(getattr(cfg, "fake_eps", eps))
            fake_wd = float(getattr(cfg, "fake_weight_decay", wd))
            fake_params = [
                p for p in self.model.fake_score.model.parameters() if p.requires_grad
            ]
            if not fake_params:
                raise RuntimeError(
                    "fake_score_updates_enabled=True but fake_score has no "
                    "trainable parameters. Did DMD2B2BLAM_Staircase.__init__ "
                    "accidentally freeze them?"
                )
            # ---- One-Forcing disc-head LR split (``gan_of_head_lr``) ----
            # MEASURED DEFECT, 2026-08-25. The OF discriminator head lives
            # on ``fake_score.model`` and therefore inherits ``fake_lr``
            # (4e-7). With ``fake_betas`` beta1=0.0 an AdamW step is ~lr in
            # magnitude, while the bf16 ulp at the head's final-Linear
            # weight scale is 3.05e-5 — 76x LARGER. Round-to-nearest
            # discards the update: only 0.5% of head params ever moved and
            # ``of_logit_gap`` sat pinned at 0 for the whole run. Giving
            # the head its own param group at ``gan_of_head_lr`` fixes the
            # step size while leaving every other fake_score parameter on
            # ``fake_lr``, so the DMD critic's recipe is untouched — a
            # single-variable change, not a critic LR bump.
            #
            # Default 0.0 takes the verbatim historical single-group call
            # below, byte-identical (same class, same one group, same
            # order, same RNG). Works with AdamW8bit as well as torch
            # AdamW: both accept the standard param-group dict list.
            _of_head_lr = 0.0
            if bool(getattr(cfg, "gan_of_enabled", False)):
                _of_head_lr = float(getattr(cfg, "gan_of_head_lr", 0.0) or 0.0)
            if _of_head_lr > 0.0:
                from model.one_forcing_gan import split_of_head_param_groups
                _fs_inner = self.model.fake_score._unwrapped_model()
                _of_head_params = [
                    p
                    for _mn in ("_cls_pred_branch", "_register_tokens",
                                "_gan_ca_blocks")
                    for p in getattr(
                        _fs_inner, _mn, torch.nn.Module(),
                    ).parameters()
                ]
                _of_groups = split_of_head_param_groups(
                    fake_params, _of_head_params,
                    fake_lr=fake_lr, head_lr=_of_head_lr,
                )
                self.fake_optimizer = _AdamW(
                    _of_groups,
                    lr=fake_lr,
                    betas=fake_betas,
                    eps=fake_eps,
                    weight_decay=fake_wd,
                )
                if self.is_main_process:
                    logging.info(
                        "[OneForcing] fake_optimizer split into 2 param "
                        "groups: backbone n=%d lr=%g | disc head n=%d "
                        "lr=%g (dtype=%s). RESOLVED off the live "
                        "optimizer, not the config.",
                        len(self.fake_optimizer.param_groups[0]["params"]),
                        float(self.fake_optimizer.param_groups[0]["lr"]),
                        len(self.fake_optimizer.param_groups[1]["params"]),
                        float(self.fake_optimizer.param_groups[1]["lr"]),
                        self.fake_optimizer.param_groups[1]["params"][0].dtype,
                    )
            else:
                self.fake_optimizer = _AdamW(
                    fake_params,
                    lr=fake_lr,
                    betas=fake_betas,
                    eps=fake_eps,
                    weight_decay=fake_wd,
                )
            self.fake_max_grad_norm = float(
                getattr(cfg, "fake_max_grad_norm", self.max_grad_norm)
            )
            if getattr(self, "fp32_master_weights", False) and any(
                    p.dtype != torch.float32 for g in self.fake_optimizer.param_groups for p in g["params"]):
                from utils.master_weights import install_fp32_master
                install_fp32_master(self.fake_optimizer, name="fake_score",
                                    offload=str(getattr(cfg, "fp32_master_offload", "cpu")))
                if self.is_main_process:
                    logging.info("[opt] fp32 master weights ON for the fake-score optimizer")

        # ------------------------------------------------------------------
        # v27B ForwardNoiser optimizer. Separate from fake_score so the
        # noiser has its own LR / grad-clip schedule. The noiser's loss
        # is added into ``critic_loss`` upstream, so its params share
        # the same backward call as fake_score — we just need a separate
        # optimizer to step them.
        # ------------------------------------------------------------------
        self.forward_noiser_optimizer = None
        self.forward_noiser_max_grad_norm = float(
            getattr(cfg, "forward_noiser_max_grad_norm", self.max_grad_norm)
        )
        if (
            bool(getattr(cfg, "forward_noiser_enabled", False))
            and getattr(self.model, "forward_noiser", None) is not None
        ):
            fn_lr = float(getattr(cfg, "forward_noiser_lr", 5e-5))
            fn_wd = float(getattr(cfg, "forward_noiser_weight_decay", 0.0))
            fn_betas = tuple(
                getattr(cfg, "forward_noiser_betas",
                        getattr(cfg, "fake_betas",
                                getattr(cfg, "betas", [0.9, 0.999])))
            )
            fn_eps = float(
                getattr(cfg, "forward_noiser_eps",
                        getattr(cfg, "eps", 1e-8))
            )
            fn_params = [
                p for p in self.model.forward_noiser.parameters()
                if p.requires_grad
            ]
            if fn_params:
                self.forward_noiser_optimizer = torch.optim.AdamW(
                    fn_params,
                    lr=fn_lr,
                    betas=fn_betas,
                    eps=fn_eps,
                    weight_decay=fn_wd,
                )

        # CARN-cycle: separate optimizer for the REVERSE noiser G (its own
        # LR, defaults to forward_noiser_lr). Built only when the cycle is
        # enabled AND G exists => default-off allocates nothing.
        self.reverse_noiser_optimizer = None
        self.reverse_noiser_max_grad_norm = float(
            getattr(cfg, "reverse_noiser_max_grad_norm",
                    self.forward_noiser_max_grad_norm)
        )
        if (
            bool(getattr(cfg, "forward_noiser_cycle_enabled", False))
            and getattr(self.model, "reverse_noiser", None) is not None
        ):
            rn_lr = float(getattr(cfg, "reverse_noiser_lr",
                                  getattr(cfg, "forward_noiser_lr", 5e-5)))
            rn_wd = float(getattr(cfg, "reverse_noiser_weight_decay",
                                  getattr(cfg, "forward_noiser_weight_decay", 0.0)))
            rn_betas = tuple(
                getattr(cfg, "reverse_noiser_betas",
                        getattr(cfg, "forward_noiser_betas",
                                getattr(cfg, "fake_betas",
                                        getattr(cfg, "betas", [0.9, 0.999]))))
            )
            rn_eps = float(
                getattr(cfg, "reverse_noiser_eps",
                        getattr(cfg, "forward_noiser_eps",
                                getattr(cfg, "eps", 1e-8)))
            )
            rn_params = [
                p for p in self.model.reverse_noiser.parameters()
                if p.requires_grad
            ]
            if rn_params:
                self.reverse_noiser_optimizer = torch.optim.AdamW(
                    rn_params,
                    lr=rn_lr,
                    betas=rn_betas,
                    eps=rn_eps,
                    weight_decay=rn_wd,
                )

        # ------------------------------------------------------------------
        # Generator EMA (mirrors Causal-Forcing's ``EMA_FSDP`` API but uses
        # a CPU fp32 shadow over the unwrapped DiT's trainable params, since
        # we run DDP and don't need the FSDP summon dance).
        #
        # Driven by two config knobs (defaults match Causal-Forcing's
        # ``causal_forcing_dmd_chunkwise.yaml``):
        #   ema_weight     : 0.99   (decay; 0 disables)
        #   ema_start_step : 200    (delay creation until step >= this)
        #
        # The shadow is stored at the inner-DiT parameter granularity
        # (``self.model.generator.model.named_parameters()``); the
        # action_projection / action_token_projection heads are NOT
        # EMA'd — matches CF's behaviour of EMA-ing only the DiT
        # backbone and keeps the shadow tensor list comparable.
        # ------------------------------------------------------------------
        self.generator_ema = None
        self.ema_weight = float(getattr(cfg, "ema_weight", 0.0) or 0.0)
        self.ema_start_step = int(getattr(cfg, "ema_start_step", 0) or 0)
        if self.ema_weight > 0.0 and self.ema_start_step <= 0:
            self._init_generator_ema()

    def _init_generator_ema(self) -> None:
        """Create the EMA shadow over the generator DiT's trainable params.

        Idempotent: re-calling on a non-None ``self.generator_ema`` is a
        no-op (the shadow is already up to date with the DiT). Runs on
        every rank because each DDP rank holds the same parameter view
        — the shadow is purely local and never synced across ranks.
        """
        if self.generator_ema is not None:
            return
        if self.ema_weight <= 0.0:
            return
        from utils.ema import GeneratorEMA
        self.generator_ema = GeneratorEMA(
            self.model.generator.model,
            decay=self.ema_weight,
        )
        if self.is_main_process:
            logging.info(
                "[EMA] Initialized generator EMA (decay=%.4f, params=%d).",
                self.ema_weight, self.generator_ema.num_params(),
            )

    def _maybe_update_generator_ema(self) -> None:
        """Lazy-create the EMA at ``ema_start_step`` and update on every step.

        Called immediately after ``self.optimizer.step()`` (from BOTH
        the multi-slot and legacy single-ride paths). Mirrors the
        Causal-Forcing recipe (``trainer/distillation.py`` /
        ``trainer/gan.py``):
          1. If past ``ema_start_step`` and EMA is None, create it from
             the live DiT (so the shadow is initialized at the moment
             EMA is first turned on, not at training start).
          2. Update the shadow against the live DiT.
        """
        if self.ema_weight <= 0.0:
            return
        if self.step >= self.ema_start_step and self.generator_ema is None:
            self._init_generator_ema()
        if self.generator_ema is not None:
            self.generator_ema.update(self.model.generator.model)

    # ------------------------------------------------------------------
    # Action teacher (CoTracker + ss_vae) for state_probe / action_critic
    # supervision. Lazy-loaded when ``action_teacher_mode != "off"``.
    # ------------------------------------------------------------------
    def _build_action_teacher(self) -> None:
        """Optionally load the frozen motion-pipeline action teacher.

        Controlled by ``action_teacher_mode`` (single source of truth):

          - ``action_teacher_mode="off"``:
              teacher not built; ``_frozen_cotracker`` / ``_frozen_ss_vae``
              remain ``None``. The DMD model auto-disables aux heads
              (see ``_build_action_aux_heads``).
          - ``action_teacher_mode="slot0"``: teacher IS built and runs
              on the full live window (CoTracker needs the ~12-frame
              context regardless); the DMD model pins aux supervision
              to slot 0 only as a hard override.
          - ``action_teacher_mode="all"``: teacher built and runs on the
              full live window; all NS slots produce teacher-z vectors
              and aux supervision follows ``aux_loss_slot_policy``
              (slot0 / match_dmd / random).

        Implementation note: the compute cost of CoTracker + VAE decode
        cannot be restricted to a single slot (CoTracker needs the full
        window for tracking quality, and VAE decodes the whole batch at
        once). So ``slot0`` vs ``all`` differ only in which teacher-z
        vectors are CONSUMED by the aux losses — the teacher's compute
        cost is identical. The ~1 ms ss_vae encode per slot is not
        worth specialising.

        Loads CoTracker-3 (offline) and the ss_vae encoder from disk
        and attaches them to ``self`` as ``_frozen_cotracker``,
        ``_frozen_ss_vae``, and ``_frozen_ss_vae_scale``. Both modules
        are put into eval mode with ``requires_grad=False``.

        The ``WanVAEWrapper`` on ``self.model`` (``self.model.vae``) is
        re-used as the latent→pixel decoder, so we don't load a second
        VAE copy.

        Cost (per rolling step, 12 latent frames → 45 pixel frames):
          - VAE decode: ~30 ms (bf16)
          - CoTracker forward: ~150 ms (fp16 autocast, grid=10)
          - ss_vae encoder: <1 ms
          Total ~200 ms/rolling step. Over a 200-step ride this is
          ~40 s of extra wall-clock. Enable only when the teacher-z
          supervision is worth that cost on the target GPU.
        """
        self._frozen_cotracker = None
        self._frozen_ss_vae = None
        self._frozen_ss_vae_scale = 1.0
        # ------------------------------------------------------------------
        # Telemetry: silent fallback to commanded-action targets is a real
        # failure mode — ``_compute_teacher_z_per_slot`` returns ``None``
        # on VAE / CoTracker / ss_vae errors and the aux-loss heads then
        # auto-fall-back to commanded targets in
        # ``DMD2B2BLAM_Staircase._action_critic_aux_loss`` and
        # ``_state_probe_aux_loss``. Without explicit counters / wandb
        # series the run can drift off the CoTracker+ss_vae regime and we
        # would not notice until eval time.
        # ------------------------------------------------------------------
        self._teacher_call_count: int = 0
        self._teacher_failure_count: int = 0
        # Component-level reasons: VAE_DECODE / COTRACKER / SS_VAE / SHAPE.
        self._teacher_failure_reasons: Dict[str, int] = {}
        # When set, ``_log_teacher_telemetry`` will fire next time it is
        # called from the train loop. The actual logging is rate-limited
        # to once per ``log_interval`` to avoid spamming.
        from utils.action_teacher import resolve_action_teacher_mode
        self.action_teacher_mode = resolve_action_teacher_mode(
            getattr(self.config, "action_teacher_mode", None),
            source_label="action_teacher_mode",
        )
        # Internal derived bool (NOT a config knob any more); downstream
        # code paths use this to cheaply gate teacher forwards.
        self.action_teacher_enabled = self.action_teacher_mode != "off"
        if not self.action_teacher_enabled:
            if self.is_main_process:
                logging.info(
                    "Action teacher disabled (action_teacher_mode=off); "
                    "aux losses auto-disabled inside the DMD model."
                )
            return
        if self.is_main_process:
            logging.info(
                "Action teacher mode=%s (teacher built; aux consumes %s).",
                self.action_teacher_mode,
                "slot 0 only" if self.action_teacher_mode == "slot0"
                else "per aux_loss_slot_policy",
            )

        if self.is_main_process:
            logging.info("Building frozen action teacher (CoTracker + ss_vae)...")

        # Local-checkpoint path (v14-style): when
        # ``cotracker_source_dir`` + ``cotracker_checkpoint_path`` are set,
        # import ``CoTrackerPredictor`` from the given repo dir and load
        # the ``.pth`` weights directly — no download, no torch.hub
        # network call. Otherwise fall back to ``torch.hub.load(...)``
        # which uses the torch-hub cache under ``TORCH_HOME`` (default
        # ``~/.cache/torch``).
        cot_src = getattr(self.config, "cotracker_source_dir", None)
        cot_ckpt = getattr(self.config, "cotracker_checkpoint_path", None)
        use_local = bool(
            cot_src and cot_ckpt
            and os.path.isdir(str(cot_src))
            and os.path.isfile(str(cot_ckpt))
        )
        if use_local:
            self._frozen_cotracker = self._load_cotracker_from_local(
                source_dir=str(cot_src), checkpoint_path=str(cot_ckpt),
            )
        else:
            if cot_src or cot_ckpt:
                if self.is_main_process:
                    logging.warning(
                        "cotracker_source_dir / cotracker_checkpoint_path set "
                        "but one or both paths don't exist (src=%s ckpt=%s); "
                        "falling back to torch.hub.load.",
                        cot_src, cot_ckpt,
                    )
            # Rank 0 downloads first (populates hub cache), then other
            # ranks load from cache to avoid download races on multi-node
            # runs. With the torch-hub cache already populated (as it is
            # on this cluster at ~/.cache/torch/hub), neither of these
            # calls hits the network.
            if self.is_main_process:
                self._frozen_cotracker = torch.hub.load(
                    "facebookresearch/co-tracker", "cotracker3_offline",
                ).to(self.device)
            if self.world_size > 1:
                barrier()
            if not self.is_main_process:
                self._frozen_cotracker = torch.hub.load(
                    "facebookresearch/co-tracker", "cotracker3_offline",
                ).to(self.device)
            if self.world_size > 1:
                barrier()
        self._frozen_cotracker.eval()
        for p in self._frozen_cotracker.parameters():
            p.requires_grad_(False)

        from action_query.ss_vae_model import load_ss_vae
        ss_vae_ckpt = str(getattr(
            self.config, "ss_vae_checkpoint",
            "action_query/checkpoints/ss_vae_8free.pt",
        ))
        ss_vae, scale = load_ss_vae(ss_vae_ckpt, device=str(self.device))
        ss_vae.eval()
        ss_vae.requires_grad_(False)
        self._frozen_ss_vae = ss_vae
        self._frozen_ss_vae_scale = float(scale)

        if self.is_main_process:
            logging.info(
                "Frozen action teacher ready (CoTracker + ss_vae, "
                "ss_vae_scale=%.3f)", self._frozen_ss_vae_scale,
            )

        # Plumb the action teacher into the DMD model so its
        # ``teacher_freeze_mode='action'`` path can call
        # ``_compute_teacher_z_per_slot`` on the real_score / student
        # latents. ActionForcingDMD declares ``_action_teacher_fn = None``
        # at init; we set it now that the teacher is loaded. Other
        # model classes (no such attr) are skipped silently.
        target_model = getattr(self, "model", None)
        if target_model is not None and hasattr(
            target_model, "_action_teacher_fn"
        ):
            target_model._action_teacher_fn = self._compute_teacher_z_per_slot
            if self.is_main_process:
                logging.info(
                    "[ActionForcing] Attached action_teacher_fn to model "
                    "(teacher_freeze_mode='action' is now functional)."
                )

    def _load_cotracker_from_local(
        self, *, source_dir: str, checkpoint_path: str,
    ) -> torch.nn.Module:
        """Load ``CoTrackerPredictor`` from a locally-cached repo + weights.

        Equivalent to ``torch.hub.load(repo_or_dir=source_dir,
        source='local', model='cotracker3_offline', pretrained=False)``
        plus a manual ``load_state_dict`` of the ``scaled_offline.pth``
        file, but does it ourselves so we (a) never hit the network and
        (b) have a single call site to blame if either piece moves.

        ``source_dir`` must contain the cloned ``facebookresearch/co-tracker``
        repo (with ``cotracker/predictor.py`` inside) — e.g.
        ``~/.cache/torch/hub/facebookresearch_co-tracker_main`` or a
        staged copy under ``/scratch``.

        ``checkpoint_path`` must point at ``scaled_offline.pth`` (the
        v14-era cotracker3_offline weights).
        """
        if self.is_main_process:
            logging.info(
                "Loading CoTracker from local source_dir=%s checkpoint=%s",
                source_dir, checkpoint_path,
            )
        # Inject the repo into sys.path so `cotracker.predictor` is
        # importable. Don't permanently prepend — append-only (we only
        # need it during this call).
        if source_dir not in sys.path:
            sys.path.append(source_dir)
        try:
            from cotracker.predictor import CoTrackerPredictor  # type: ignore
        except ImportError as e:
            raise ImportError(
                f"Failed to import cotracker.predictor from {source_dir}. "
                f"Make sure the directory contains the cloned co-tracker "
                f"repo (with a `cotracker/` package inside). Error: {e}"
            )
        # Matches hubconf.py's cotracker3_offline defaults: window_len=60,
        # v2=False. The predictor loads checkpoint inside __init__ when a
        # path is given.
        predictor = CoTrackerPredictor(
            checkpoint=checkpoint_path, window_len=60, v2=False,
        )
        predictor = predictor.to(self.device)
        return predictor

    @torch.no_grad()
    def _compute_teacher_z_per_slot(
        self,
        pred_x0_all_slots: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_is_head: bool = False,
    ) -> Optional[torch.Tensor]:
        """Run the frozen motion teacher on the 4-slot pred_x0 window.

        Args:
          pred_x0_all_slots: ``[B, NS*npb, C, H, W]`` (graph-carrying or
            detached; this method detaches internally).

        Returns:
          ``[B, NS, 8]`` teacher z vectors (one per slot) or ``None``
          when the teacher is disabled / unavailable.

        Implementation: VAE-decodes the full live window ([B, 12, C, H, W]
        → [B, 12, 3, H_pix, W_pix] pixels in [-1, 1]), runs CoTracker-3
        offline with ``grid_size=10`` to get per-frame 2D tracks + visibility,
        computes per-slot mean track displacements + visibility over each
        3-frame block (``output_chunk_size = num_frame_per_block = npb``),
        and encodes the resulting motion vectors through ss_vae's encoder
        + tanh-squash. The result is 1 ss_vae ``z`` vector per slot per
        batch element, matching the shape the aux losses expect.

        Numerical care:
          - Runs under ``torch.no_grad()`` (teacher is frozen).
          - Uses fp32 for the VAE decode to match ``_frozen_vae`` in the
            parent trainer; pred_x0 is cast to float.
          - CoTracker is wrapped in ``autocast(cuda, enabled=True)`` so
            it uses fp16 on A100/H100 regardless of the training dtype.

        Returns ``None`` on any failure (e.g. cotracker's offline model
        refuses very-short sequences on some builds); callers fall back
        to the commanded-action branch automatically because the aux
        losses treat ``None`` that way.
        """
        # NOTE: every entry into this function counts as a teacher call,
        # whether it succeeds, fails fast on a sanity check, or fails
        # mid-pipeline. Callers (the trainer's per-iter loop) interpret
        # ``None`` as "fall back to commanded actions for this iter's
        # aux loss"; the call/failure ratio is logged + sent to wandb so
        # silent regressions surface quickly.
        self._teacher_call_count += 1

        def _record_failure(reason: str) -> None:
            self._teacher_failure_count += 1
            self._teacher_failure_reasons[reason] = (
                self._teacher_failure_reasons.get(reason, 0) + 1
            )

        if self._frozen_cotracker is None or self._frozen_ss_vae is None:
            _record_failure("teacher_unavailable")
            return None
        if pred_x0_all_slots is None:
            _record_failure("pred_x0_none")
            return None
        vae = getattr(self.model, "vae", None)
        if vae is None:
            _record_failure("vae_missing")
            return None

        npb = int(getattr(self.config, "num_frame_per_block", 3))
        x0 = pred_x0_all_slots.detach()
        if x0.dim() != 5:
            _record_failure("bad_pred_x0_shape")
            return None
        B, F_total = x0.shape[0], x0.shape[1]
        if F_total % npb != 0:
            _record_failure("frame_count_misaligned")
            return None
        n_slots = F_total // npb

        _t_dec0 = time.perf_counter()
        if context is not None:
            # 2026-12-18 (never decode cold; ARRWM/CLAUDE.md): decode the window as the continuation of its K true
            # preceding latents, bf16, no gradient -- the same decode the pixel GAN uses. Errors are NOT swallowed
            # here: a teacher that silently fails leaves the online critic untrained.
            from utils.wan_wrapper import decode_chunk_with_context
            if context.dim() != 5 or int(context.shape[0]) != B or int(context.shape[1]) < 3 \
                    or tuple(context.shape[2:]) != tuple(x0.shape[2:]):
                raise RuntimeError(f"action teacher: context {tuple(context.shape)} does not fit x0 {tuple(x0.shape)}")
            _vdt = next(vae.parameters()).dtype
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pixels = decode_chunk_with_context(
                    vae, context.detach().to(device=x0.device, dtype=_vdt), x0.to(_vdt),
                    use_checkpoint=False, context_is_head=bool(context_is_head))
            pixels = pixels.float()
            if int(pixels.shape[1]) != 4 * F_total or int(pixels.shape[2]) != 3:
                raise RuntimeError(f"action teacher: decoded {tuple(pixels.shape)}, expected {4 * F_total} RGB frames")
        else:
            try:
                # VAE wants [B, T, C, H, W] in fp32. Disable autocast: the
                # outer training forward runs in bf16, which would otherwise
                # cast convs' inputs back to bf16 and clash with the VAE's
                # fp32 bias tensors ("Input type BFloat16 and bias type Float
                # should be the same").
                #
                # Dummy-prepend trick: Wan VAE temporal-decodes the FIRST
                # input latent as the head (= 1 pixel frame), and every
                # subsequent latent as 4 pixel frames. Without compensation
                # we'd get T_pix = 1 + 4*(F-1) and per-slot pixel frames
                # would be NON-uniform (slot 0 has 9, others have 12 with
                # npb=3). The downstream slot pooling assumes uniform
                # ``T_pix // n_slots`` per slot — without the trick, slots
                # progressively leak motion from adjacent slots and the
                # last slot becomes mostly the previous slot's content.
                #
                # Fix (mirrors ``utils/eval_sanity_chain.py:402-403``,
                # ``utils/evaluate_models.py``, ``utils/multislot_vis.py``,
                # and the in-tree video logger at
                # ``causal_action_forcing_train.py:1832-1834``): prepend a
                # dummy latent so the head-expansion lands on the dummy,
                # decode F+1 latents to 1 + 4*F pixel frames, then drop
                # the dummy's pixel frame. Result: T_pix = 4 * F, exactly
                # 4 pixel frames per latent → 4*npb = 12 per slot, uniform.
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    dummy = x0[:, 0:1].float()
                    lat_wd = torch.cat([dummy, x0.float()], dim=1)
                    pixels = vae.decode_to_pixel(lat_wd)[:, 1:, ...]  # [B, 4*F, 3, H, W]
            except Exception as e:
                logging.warning("action teacher: VAE decode failed: %s", e)
                _record_failure("vae_decode")
                return None
            # Pixels are in [-1, 1]; CoTracker wants [0, 255] float, [B, T, 3, H, W].
        if x0.is_cuda:
            torch.cuda.synchronize()
        _t_dec1 = time.perf_counter()
        video = (255.0 * 0.5 * (pixels + 1.0)).clamp(0, 255).float()
        self._teacher_last_video = video if bool(getattr(self, "_teacher_keep_video", False)) else None

        grid_size = 10
        N = grid_size ** 2

        # 1 motion vector PER SLOT. With the dummy-prepend trick above,
        # ``T_pix == 4 * F_total`` exactly, so each slot gets a clean
        # ``4 * npb`` pixel frames (= 12 with npb=3). No head-latent
        # asymmetry, no motion leak across slot boundaries.
        T_pix = video.shape[1]
        if T_pix < 2:
            _record_failure("too_few_pixel_frames")
            return None
        per_slot_pix = T_pix // n_slots
        if per_slot_pix < 2:
            _record_failure("per_slot_pix_too_small")
            return None
        used_pix = per_slot_pix * n_slots
        vid = video[:, :used_pix]  # [B, used, 3, H, W]

        try:
            with torch.amp.autocast(device_type="cuda", enabled=True):
                pred_tracks, pred_vis = self._frozen_cotracker(
                    vid, grid_size=grid_size,
                )
        except Exception as e:
            if context is not None:
                raise
            logging.warning("action teacher: CoTracker forward failed: %s", e)
            _record_failure("cotracker")
            return None
        if x0.is_cuda:
            torch.cuda.synchronize()
        self._teacher_last_ms = {"decode": 1000.0 * (_t_dec1 - _t_dec0),
                                 "tracker": 1000.0 * (time.perf_counter() - _t_dec1)}
        # pred_tracks: [B, used_pix, N, 2], pred_vis: [B, used_pix, N] or [..., 1]
        # Displacement per adjacent pixel-frame pair; pool across each slot.
        if pred_vis.dim() == 3:
            vis = pred_vis.unsqueeze(-1)                        # [B, used, N, 1]
        else:
            vis = pred_vis                                      # [B, used, N, 1]
        if bool(getattr(self.config, "action_teacher_inchunk_steps", False)):
            # 2026-12-18: exactly how the dataset's motion rows were made (utils/pre_encode_motion.py): disjoint
            # per-chunk groups of frames, mean of the steps INSIDE each group (11 steps for 12 frames). The grouping
            # in the else-branch (base = (used-1)//n_slots steps per slot) drifts one frame per slot over the window.
            tr = pred_tracks[:, :used_pix].reshape(B, n_slots, per_slot_pix, N, 2)
            d = (tr[:, :, 1:] - tr[:, :, :-1]).mean(dim=2)      # [B, NS, N, 2]
            vis = vis[:, :used_pix].reshape(B, n_slots, per_slot_pix, N, 1).to(d.dtype).mean(dim=2)
        else:
            d = pred_tracks[:, 1:] - pred_tracks[:, :-1]            # [B, used-1, N, 2]
            # Align visibility with displacement time-axis (drop the first frame).
            vis = vis[:, 1:]                                        # [B, used-1, N, 1]
            # Slot-wise pooling: split the used-1 time axis into `n_slots`
            # equal-size chunks (last chunk is 1 shorter because used-1 is
            # used-1 per slot-1 with 1 fewer). Handle by reshape with padding
            # of the last sample where necessary.
            eff_len = used_pix - 1
            base = eff_len // n_slots
            if base < 1:
                _record_failure("base_chunk_too_small")
                return None
            # Trim to base * n_slots so we can reshape cleanly.
            d = d[:, : base * n_slots]
            vis = vis[:, : base * n_slots]
            d = d.reshape(B, n_slots, base, N, 2).mean(dim=2)       # [B, NS, N, 2]
            vis = vis.reshape(B, n_slots, base, N, 1).to(d.dtype).mean(dim=2)

        motion = torch.cat([d, vis], dim=-1)                    # [B, NS, N, 3]
        # ss_vae encoder expects 2-channel [N=B_eff, 2, 10, 10] input.
        xy = motion[..., :2]                                    # [B, NS, N, 2]
        xy = xy.reshape(B * n_slots, grid_size, grid_size, 2)
        x_in = xy.permute(0, 3, 1, 2).float() / self._frozen_ss_vae_scale
        try:
            mu, _ = self._frozen_ss_vae.encoder(x_in.to(self.device))
        except Exception as e:
            logging.warning("action teacher: ss_vae encoder failed: %s", e)
            _record_failure("ss_vae")
            return None
        # mu: [B*NS, 8, 1, 1] → [B, NS, 8]
        z = mu.squeeze(-1).squeeze(-1)
        from utils.zarr_dataset import _tanh_squash
        z = _tanh_squash(z)
        z = z.reshape(B, n_slots, -1)
        return z.detach().contiguous()

    def _log_teacher_telemetry(self) -> None:
        """Emit teacher call/failure counters since training started.

        Logs to stdout (always) and wandb (when enabled). Counters are
        cumulative; downstream tooling can take per-step deltas if it
        wants per-iter rates. Reasons are emitted as a flat
        ``teacher/fail/<reason>`` series for easy filtering.

        Cheap and idempotent — called only on the main process from
        the multi-slot loop, gated behind ``log_interval``.
        """
        calls = int(self._teacher_call_count)
        fails = int(self._teacher_failure_count)
        if calls == 0 and fails == 0 and not self._teacher_failure_reasons:
            return
        rate = (fails / calls) if calls > 0 else 0.0
        reasons_str = ", ".join(
            f"{k}={v}" for k, v in sorted(self._teacher_failure_reasons.items())
        ) or "(none)"
        logging.info(
            "action_teacher: calls=%d failures=%d (%.1f%%) reasons={%s}",
            calls, fails, 100.0 * rate, reasons_str,
        )
        if rate > 0.10 and calls > 10:
            logging.warning(
                "action_teacher: fallback rate %.1f%% > 10%% — aux losses "
                "are partially regressing on COMMANDED actions instead of "
                "ss_vae teacher targets. Investigate the dominant reason "
                "above before trusting the run as a CoTracker+ss_vae "
                "experiment.",
                100.0 * rate,
            )
        if self.wandb_enabled:
            payload = {
                "teacher/calls_total": float(calls),
                "teacher/failures_total": float(fails),
                "teacher/failure_rate": float(rate),
            }
            for k, v in self._teacher_failure_reasons.items():
                payload[f"teacher/fail/{k}"] = float(v)
            try:
                wandb.log(payload, step=self.step)  # type: ignore
            except Exception as e:
                logging.debug("teacher telemetry: wandb log failed: %s", e)

    def _init_wandb(self) -> None:
        """Initialize Weights & Biases on the main process.

        Failure handling: ``wandb.init`` can hang or raise on compute
        nodes without outbound network access. To make sure that a
        flaky cluster path never wedges training (especially under DDP
        where rank 0 stuck = all ranks stuck on the next allreduce),
        we wrap the call:

          1. honor ``WANDB_MODE`` if the user set it externally,
          2. fall back to ``WANDB_MODE=offline`` automatically when no
             API key is available (``WANDB_API_KEY`` empty *and* no
             ``~/.netrc`` entry), so an offline cluster still gets a
             local run directory it can sync later;
          3. wrap ``wandb.init`` in try/except — on any exception we
             disable wandb logging for the rest of the run (no retry,
             no hang) and continue training so we don't lose hours of
             compute on a side-channel issue.
        """
        self.wandb_enabled = (
            self.is_main_process
            and _HAS_WANDB
            and not bool(getattr(self.config, "disable_wandb", False))
        )
        if not self.wandb_enabled:
            return
        run_name = str(getattr(self.config, "run_name", "phase1_rolling_staircase"))
        project = str(getattr(self.config, "wandb_project", "longlive-phase1"))

        # Auto-degrade to offline mode if no creds are available — beats a
        # silent hang on cluster nodes that have neither an API key nor
        # the ``api.wandb.ai`` route. Only acts if the user did NOT
        # explicitly set ``WANDB_MODE``.
        if not os.environ.get("WANDB_MODE"):
            has_key = bool(os.environ.get("WANDB_API_KEY"))
            netrc_path = Path.home() / ".netrc"
            has_netrc = False
            if netrc_path.exists():
                try:
                    with open(netrc_path, "r") as fh:
                        has_netrc = "api.wandb.ai" in fh.read()
                except Exception:
                    pass
            if not has_key and not has_netrc:
                logging.warning(
                    "wandb: no API key (WANDB_API_KEY empty and no "
                    "api.wandb.ai entry in ~/.netrc); forcing "
                    "WANDB_MODE=offline. Sync afterwards with "
                    "``wandb sync %s``.",
                    str(getattr(self.config, "wandb_dir", "./wandb")),
                )
                os.environ["WANDB_MODE"] = "offline"

        try:
            wandb.init(  # type: ignore
                project=project,
                name=run_name,
                config=OmegaConf.to_container(self.config, resolve=True),
                dir=str(getattr(self.config, "wandb_dir", "./wandb")),
            )
        except Exception as e:
            logging.warning(
                "wandb.init failed: %s — disabling wandb for this run "
                "(training continues; metrics will only be in stdout/log "
                "files). Set WANDB_MODE=offline or disable_wandb=true in "
                "the YAML to skip this attempt next time.", e,
            )
            self.wandb_enabled = False
            return

    # ------------------------------------------------------------------
    # DDP grad-uniformity check (catches rank-asymmetric parameter
    # touches under the no_sync accumulation pattern)
    # ------------------------------------------------------------------
    def _assert_grad_uniformity(self) -> None:
        """All-reduce MIN/MAX of the per-rank count of trainable params
        with non-None .grad. Raises if they differ.

        This catches the failure mode where:
          - some rank's forward touches parameter P (accumulates .grad)
          - another rank's forward does NOT touch P (.grad stays None)
          - the final-backward allreduce fires only on params touched in
            the FINAL forward, so P's local-accumulated grads never get
            averaged across ranks -> silent divergence.

        With `find_unused_parameters=False` DDP normally tolerates this
        (one reduction bucket per backward), so we add an explicit check.
        Cost: one int-allreduce per optimizer step.
        """
        if self.world_size <= 1 or not dist.is_initialized():
            return
        if not bool(getattr(self.config, "assert_grad_uniformity", True)):
            return
        # Check both generator and fake_score optimizers (if either exists).
        for optim, name in (
            (self.optimizer, "generator"),
            (getattr(self, "fake_optimizer", None), "fake_score"),
        ):
            if optim is None:
                continue
            trainable = [
                p for g in optim.param_groups for p in g["params"] if p.requires_grad
            ]
            local_count = sum(1 for p in trainable if p.grad is not None)
            t = torch.tensor([local_count], device=self.device, dtype=torch.long)
            t_min = t.clone()
            t_max = t.clone()
            dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            lo = int(t_min.item())
            hi = int(t_max.item())
            if lo != hi:
                raise RuntimeError(
                    f"[rank {self.rank}] DDP grad-uniformity check ({name}) "
                    f"failed at step={self.step}: "
                    f"local_grad_param_count={local_count}, "
                    f"world_min={lo}, world_max={hi}. Some rank backprop'd a "
                    f"parameter others did not, which silently corrupts the "
                    f"no_sync gradient-accumulation pattern. Re-run with "
                    f"debug_find_unused_parameters=true to locate the offender."
                )

    # ------------------------------------------------------------------
    # Manual gradient sync for params OUTSIDE the generator-DDP wrapper
    # ------------------------------------------------------------------
    def _all_reduce_extra_trainable_grads(self) -> None:
        """Average grads across ranks for trainable params that live OUTSIDE
        the DDP-wrapped generator DiT.

        `action_projection` is part of the BaseModel but not part of
        `self.generator.model`, so DDP's autograd hook doesn't sync its
        gradients automatically. With `no_sync()` wrapping the per-slot
        backwards we also can't rely on DDP's final-backward all-reduce
        (which only covers the DDP-registered parameters). Without this
        step, action_projection drifts per-rank and training corrupts
        silently.

        Called AFTER the final backward (so all grads are populated) and
        BEFORE `_assert_grad_uniformity` (so the check sees the synced
        state on every rank).
        """
        if self.world_size <= 1 or not dist.is_initialized():
            return
        extras: List[torch.nn.Parameter] = []
        ap = getattr(self.model, "action_projection", None)
        if ap is not None:
            extras.extend(p for p in ap.parameters() if p.requires_grad)
        atp = getattr(self.model, "action_token_projection", None)
        if atp is not None:
            extras.extend(p for p in atp.parameters() if p.requires_grad)
        # Phase-LoRA no-DDP mode: the student generator is deliberately
        # NOT DDP-wrapped (its per-iter-varying autograd graph + ckpt-
        # recompute forwards break every DDP reducer configuration —
        # see the trainer's DDP-wrap section for the full failure
        # catalog). The lora grads sync manually here instead. The
        # trainer's ghost anchor guarantees every lora param has a
        # (possibly zero) grad on every iter, so this param list is
        # identical across ranks and iters — no divergence risk.
        if (
            getattr(self, "generator_ddp", None) is None
            and bool(
                getattr(
                    getattr(self, "config", None),
                    "student_phase_lora_enabled",
                    False,
                )
            )
        ):
            gen_mod = self.model.generator.model
            if hasattr(gen_mod, "module"):
                gen_mod = gen_mod.module
            extras.extend(
                p for n, p in gen_mod.named_parameters()
                if "lora_" in n and p.requires_grad
            )
        if not extras:
            return
        scale = 1.0 / float(self.world_size)
        for p in extras:
            if p.grad is None:
                # If grad is None on some ranks and populated on others,
                # `_assert_grad_uniformity` will catch it and raise with a
                # more informative message. Don't mask the divergence.
                continue
            # Average (not sum): matches DDP's default bucket reduction.
            dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM)
            p.grad.data.mul_(scale)

    # ------------------------------------------------------------------
    # Multi-slot visualization recorder
    # ------------------------------------------------------------------
    def _init_vis_recorder(self) -> None:
        wallclock = float(getattr(self.config, "vis_wallclock_seconds", 900.0))
        num_chunks = int(getattr(self.config, "vis_num_chunks", 10))
        fps = int(getattr(self.config, "vis_fps", 8))
        npb = int(getattr(self.config, "num_frame_per_block", 3))
        # Wandb is the primary sink (user request); local disk is opt-in.
        # When wandb is disabled globally via `disable_wandb`, fall back
        # to local disk so the clips aren't lost.
        wandb_on = (
            not bool(getattr(self.config, "disable_wandb", False))
            and bool(getattr(self.config, "vis_to_wandb", True))
        )
        save_local = bool(getattr(
            self.config, "vis_save_local", not wandb_on,
        ))
        emit_on_first_step = bool(getattr(
            self.config, "vis_emit_on_first_step", False,
        ))
        self.vis_recorder = MultislotVisRecorder(
            enabled=(self.is_main_process and wallclock > 0),
            out_dir=self.log_dir / "vis",
            wallclock_seconds=wallclock,
            num_chunks=num_chunks,
            fps=fps,
            num_frame_per_block=npb,
            log_to_wandb=wandb_on,
            save_local=save_local,
            emit_on_first_step=emit_on_first_step,
        )

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    @property
    def log_dir(self) -> Path:
        base = Path(str(getattr(self.config, "log_dir", "./logs/phase1_rolling_staircase")))
        run_name = str(getattr(self.config, "run_name", "phase1_rolling_staircase"))
        out = base / run_name
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _checkpoint_path(self, step: int) -> Path:
        return self.log_dir / f"phase1_step{step:07d}.pt"

    def _save_checkpoint(self) -> None:
        if not self.is_main_process:
            return
        path = self._checkpoint_path(self.step)
        # Generator inner-DiT weights (unwrap DDP if present).
        gen_module = (
            self.generator_ddp.module
            if self.generator_ddp is not None
            else self.model.generator.model
        )
        state = {
            "step": self.step,
            "generator": gen_module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config_name": os.path.basename(self.config_path),
        }
        if self.model.action_projection is not None:
            state["action_projection"] = self.model.action_projection.state_dict()
        # Stream-B action-token projection: separate head outside the DDP
        # wrapper, trained when `train_action_token_projection: true`. We
        # save it unconditionally if it exists so a future config flip
        # from frozen -> trainable doesn't silently drop weights from a
        # prior run.
        if getattr(self.model, "action_token_projection", None) is not None:
            state["action_token_projection"] = (
                self.model.action_token_projection.state_dict()
            )
        # Fake-score: save when fake updates are enabled so
        # auto-resume doesn't reset the critic to its init weights.
        # Unwrap DDP if wrapped.
        if self.fake_score_updates_enabled:
            fake_module = (
                self.fake_score_ddp.module
                if self.fake_score_ddp is not None
                else self.model.fake_score.model
            )
            state["fake_score"] = fake_module.state_dict()
            if self.fake_optimizer is not None:
                state["fake_optimizer"] = self.fake_optimizer.state_dict()
        # GAN discriminator (R3GAN/LADD) + its optimizer — save when the GAN
        # is enabled so a resume continues the trained adversary instead of
        # reinitializing it (a fresh disc mid-training restarts the warmup
        # and corrupts the adversarial signal). Unwrap DDP if wrapped.
        if getattr(self, "gan_enabled", False):
            _disc = getattr(self, "r3gan_disc", None)
            if _disc is not None:
                _disc_mod = (
                    self.r3gan_disc_ddp.module
                    if getattr(self, "r3gan_disc_ddp", None) is not None
                    else _disc
                )
                # Key MUST match the restore side in
                # ActionForcingDMDTrainer._maybe_resume (r3gan_discriminator).
                state["r3gan_discriminator"] = _disc_mod.state_dict()
                if getattr(self, "r3gan_optimizer", None) is not None:
                    state["r3gan_optimizer"] = (
                        self.r3gan_optimizer.state_dict()
                    )
        # WP-PIXGAN — pixel-texture critic + its Adam, under ITS OWN GATE.
        # ``gan_pixel_texture_enabled`` is independent of ``gan_enabled``:
        # in the pixel arm the transition GAN is OFF, so folding this into
        # the branch above would mean the pixel critic is never saved and is
        # silently re-initialised on every resume — the known trap
        # (docs/WP_PIXGAN.md §3). The restore side FAILS LOUD on a missing
        # key, so a mis-gated save here surfaces immediately instead of
        # quietly corrupting the adversarial signal. Unwrap DDP if wrapped.
        if getattr(self, "gan_pixel_texture_enabled", False):
            _pix = getattr(self, "pixel_texture_disc", None)
            if _pix is not None:
                _pix_mod = (
                    self.pixel_texture_disc_ddp.module
                    if getattr(self, "pixel_texture_disc_ddp", None) is not None
                    else _pix
                )
                # Keys MUST match the restore side in
                # ActionForcingDMDTrainer._maybe_resume
                # ("pixel_texture_disc" / "pix_optimizer").
                state["pixel_texture_disc"] = _pix_mod.state_dict()
                if getattr(self, "pix_optimizer", None) is not None:
                    state["pix_optimizer"] = self.pix_optimizer.state_dict()
        # WP-SURROGATE (B3) — latent surrogate critic + its optimizer,
        # gated on the ATTRIBUTES EXISTING, never on ``gan_enabled`` (the
        # B1(d) trap) nor on any other package's gate. Spec §4.4: a
        # silently re-initialised surrogate is WORSE than a missing one —
        # zero-init hands the generator a zero gradient that reads as "GAN
        # term present and quiet". Restore side raises on a missing key
        # when ``surrogate_critic_enabled`` is true.
        _sur = getattr(self, "latent_texture_critic", None)
        if _sur is not None:
            _sur_mod = _sur.module if hasattr(_sur, "module") else _sur
            state["latent_texture_critic"] = _sur_mod.state_dict()
            if getattr(self, "latent_critic_optimizer", None) is not None:
                state["latent_critic_optimizer"] = (
                    self.latent_critic_optimizer.state_dict()
                )
        # ForwardNoiser (CARN) + its optimizer — same rationale (a fresh
        # zero-init FN at resume restarts the learned +1 drift operator).
        _fn = getattr(self.model, "forward_noiser", None)
        if _fn is not None:
            _fn_mod = _fn.module if hasattr(_fn, "module") else _fn
            state["forward_noiser"] = _fn_mod.state_dict()
            if getattr(self, "forward_noiser_optimizer", None) is not None:
                state["forward_noiser_optimizer"] = (
                    self.forward_noiser_optimizer.state_dict()
                )
        # CARN-cycle: persist the reverse noiser G + its optimizer.
        _rn = getattr(self.model, "reverse_noiser", None)
        if _rn is not None:
            _rn_mod = _rn.module if hasattr(_rn, "module") else _rn
            state["reverse_noiser"] = _rn_mod.state_dict()
            if getattr(self, "reverse_noiser_optimizer", None) is not None:
                state["reverse_noiser_optimizer"] = (
                    self.reverse_noiser_optimizer.state_dict()
                )
        if self.generator_ema is not None:
            state["generator_ema"] = self.generator_ema.state_dict()
            state["ema_weight"] = self.ema_weight
            state["ema_start_step"] = self.ema_start_step
        # Dec-16 (speed review, user: "get it down as much as you can"): a subclass may add its auxiliary state to this
        # dict BEFORE the single write, instead of re-loading and re-writing the whole multi-GB file afterwards. The
        # hook is a no-op unless the subclass enables it (ActionForcingDMDTrainer: checkpoint_single_write=true).
        _aux_hook = getattr(self, "_aux_checkpoint_state", None)
        if callable(_aux_hook):
            _aux_hook(state)
        torch.save(state, path)
        logging.info("Saved checkpoint: %s", path)
        # Retention: by default keep only the most-recent checkpoint to
        # avoid eating disk (each phase1_step*.pt is multi-GB and the
        # default 30-step cadence accumulates them fast). Configurable
        # via ``keep_last_n_checkpoints`` (default 1). Set to a larger
        # value to keep a rolling window; set to 0 to disable pruning
        # entirely (keep all). Runs on rank-0 only since the save is
        # rank-0 only.
        keep_last = int(getattr(self.config, "keep_last_n_checkpoints", 1))
        if keep_last > 0:
            existing = sorted(self.log_dir.glob("phase1_step*.pt"))
            # Exclude the just-saved file so we never delete it (e.g. if
            # ``path`` rounds to the same name on resume). The sort is
            # by filename which encodes step zero-padded -> chronological.
            stale = [p for p in existing if p.resolve() != path.resolve()]
            # Keep the (keep_last - 1) newest stale entries (so total
            # retained including current = keep_last).
            to_delete = stale[: max(0, len(stale) - (keep_last - 1))]
            for p in to_delete:
                try:
                    p.unlink()
                    logging.info("Pruned old checkpoint: %s", p)
                except OSError as exc:
                    logging.warning(
                        "Failed to prune old checkpoint %s: %s", p, exc,
                    )

    def _maybe_resume(self) -> None:
        if not bool(getattr(self.config, "auto_resume", False)):
            return
        ckpts = sorted(self.log_dir.glob("phase1_step*.pt"))
        if not ckpts:
            return
        path = ckpts[-1]
        if self.is_main_process:
            logging.info("Auto-resuming from %s", path)
        state = torch.load(path, map_location="cpu")
        # WHAT THIS RESUME RESTORED, published for subclasses.
        #
        # ``ActionForcingDMDTrainer._of_verify_disc_resume`` needs to know
        # which ``fake_score`` tensors the checkpoint carried, and used to
        # answer that with a SECOND ``torch.load`` of this same file — on
        # every rank, of a ~25GB checkpoint, 4 ranks to a node, purely to
        # read a key list. These two attributes are that key list.
        #   ``None``  = the fake_score restore was not attempted on this
        #               path (critic updates off, or resume_load_fake_score
        #               false) — "unknown", not "empty".
        #   ``set()`` = attempted, but the checkpoint had no fake_score.
        # Set BEFORE any load below so an exception mid-resume cannot
        # leave a stale value from a previous call.
        self._resume_ckpt_path = path
        self._resume_fake_score_keys: Optional[set] = None
        # When ``strict_resume_load`` is set, raise on any missing or
        # unexpected key in the resumed generator / action_projection /
        # action_token_projection / fake_score loads. Default False to
        # preserve compatibility with checkpoints that pre-date a saved
        # head; flip on to catch silent weight loss in production.
        strict_resume = bool(getattr(self.config, "strict_resume_load", False))
        inner = self.generator_ddp.module if self.generator_ddp is not None else self.model.generator.model
        missing, unexpected = inner.load_state_dict(state["generator"], strict=False)
        if self.is_main_process:
            logging.info("resume: generator missing=%d unexpected=%d", len(missing), len(unexpected))
            if missing:
                logging.debug("resume: generator missing (first 8): %s", list(missing)[:8])
            if unexpected:
                logging.debug("resume: generator unexpected (first 8): %s", list(unexpected)[:8])
        if strict_resume and (missing or unexpected):
            raise RuntimeError(
                f"resume: strict_resume_load=True but generator state has "
                f"missing={len(missing)} unexpected={len(unexpected)} keys."
            )
        if "action_projection" in state and self.model.action_projection is not None:
            ap_missing, ap_unexpected = self.model.action_projection.load_state_dict(
                state["action_projection"], strict=False,
            )
            if self.is_main_process:
                logging.info(
                    "resume: action_projection missing=%d unexpected=%d",
                    len(ap_missing), len(ap_unexpected),
                )
            if strict_resume and (ap_missing or ap_unexpected):
                raise RuntimeError(
                    "resume: strict_resume_load=True but action_projection "
                    "has missing/unexpected keys."
                )
        # Stream-B action-token projection. Restored non-strictly so a
        # checkpoint produced before this key was saved still loads cleanly
        # (logged with a warning so the user notices).
        atp = getattr(self.model, "action_token_projection", None)
        if atp is not None:
            atp_sd = state.get("action_token_projection")
            if atp_sd is not None:
                atp_missing, atp_unexpected = atp.load_state_dict(atp_sd, strict=False)
                if self.is_main_process:
                    logging.info(
                        "resume: action_token_projection missing=%d unexpected=%d",
                        len(atp_missing), len(atp_unexpected),
                    )
                if strict_resume and (atp_missing or atp_unexpected):
                    raise RuntimeError(
                        "resume: strict_resume_load=True but "
                        "action_token_projection has missing/unexpected keys."
                    )
            elif self.is_main_process:
                logging.warning(
                    "resume: ckpt has no action_token_projection key; head "
                    "will start from current (init or frozen) weights. "
                    "If train_action_token_projection=true this means the "
                    "Stream-B head silently resets across requeues."
                )
        # Fake-score critic + its optimizer. Required for correct
        # requeue when fake_score_updates_enabled=true; without these
        # the critic would reset to init each time SLURM bounces the
        # job (auto_resume path only).
        #
        # ``resume_load_fake_score`` (2026-08-22, default True =
        # byte-identical): set False to SKIP restoring the checkpoint's
        # fake_score + fake_optimizer. Needed by warm starts that pair
        # auto_resume (generator + step from a prior run's checkpoint)
        # with ``fake_score_init_from_teacher=true`` — without the skip,
        # the resume would silently overwrite the teacher-initialized
        # critic with the checkpoint's critic and the init flag would be
        # a no-op. CAVEAT: with False, a mid-run SLURM requeue also
        # re-initializes the critic (from the teacher) instead of
        # resuming it — acceptable when checkpoint_interval is set high
        # enough that no mid-run checkpoints exist, which is the warm-
        # start pattern this serves; do NOT set False on runs that rely
        # on periodic checkpoints for requeue continuity.
        _resume_fake = bool(
            getattr(self.config, "resume_load_fake_score", True)
        )
        if self.fake_score_updates_enabled and not _resume_fake:
            if self.is_main_process:
                logging.info(
                    "resume: resume_load_fake_score=false — SKIPPING the "
                    "checkpoint's fake_score/fake_optimizer restore; the "
                    "critic keeps its constructed init (generator mirror "
                    "or fake_score_init_from_teacher)."
                )
        if self.fake_score_updates_enabled and _resume_fake:
            fake_module = (
                self.fake_score_ddp.module
                if self.fake_score_ddp is not None
                else self.model.fake_score.model
            )
            fake_sd = state.get("fake_score")
            self._resume_fake_score_keys = set(fake_sd or {})
            if fake_sd is not None:
                f_missing, f_unexpected = fake_module.load_state_dict(
                    fake_sd, strict=False
                )
                if self.is_main_process:
                    logging.info(
                        "resume: fake_score missing=%d unexpected=%d",
                        len(f_missing), len(f_unexpected),
                    )
                if strict_resume and (f_missing or f_unexpected):
                    raise RuntimeError(
                        "resume: strict_resume_load=True but fake_score "
                        "has missing/unexpected keys."
                    )
            elif self.is_main_process:
                logging.warning(
                    "resume: fake_score_updates_enabled=true but ckpt has "
                    "no fake_score key; critic weights will start from "
                    "current init."
                )
            if self.fake_optimizer is not None:
                fake_opt_sd = state.get("fake_optimizer")
                if fake_opt_sd is not None:
                    try:
                        load_optimizer_state_for_resume(self.fake_optimizer, fake_opt_sd, "fake_score")
                    except Exception as e:
                        # LOUD, and it says what was actually lost.
                        #
                        # The commonest cause is a PARAM-GROUP SIZE
                        # CHANGE: resuming a run whose critic gained
                        # parameters since the checkpoint was written
                        # (e.g. a One-Forcing discriminator head attached
                        # to ``fake_score.model``) makes
                        # ``load_state_dict`` raise "loaded state dict
                        # contains a parameter group that doesn't match".
                        # The swallow then reset ALL critic momentum —
                        # every Adam moment for the entire 1.3B backbone,
                        # not just the new params — at WARNING level, in
                        # the middle of a resume nobody rereads. A cold
                        # critic optimizer after a requeue is a real
                        # discontinuity in the DMD2 two-time-scale and it
                        # must not be a line you can miss.
                        logging.error(
                            "resume: fake_optimizer state load FAILED (%s). "
                            "ALL critic optimizer state (Adam moments, step "
                            "counts) for the ENTIRE fake_score is now RESET, "
                            "not just for any newly added parameters. If the "
                            "critic gained parameters since this checkpoint "
                            "(e.g. a discriminator head), that is expected "
                            "and the reset is real; the run continues with a "
                            "cold critic optimizer.", e,
                        )
                elif self.is_main_process:
                    logging.warning(
                        "resume: ckpt has no fake_optimizer key; "
                        "fake_optimizer state (momentum etc.) will reset."
                    )
        try:
            load_optimizer_state_for_resume(self.optimizer, state["optimizer"], "generator")
        except Exception as e:
            # 2026-12-11: no longer a quiet warning -- a failed load means cold moments AND (before this fix) a
            # silently different lr; refuse unless explicitly allowed.
            if not bool(getattr(self.config, "allow_optimizer_state_reset", False)):
                raise RuntimeError(f"resume: generator optimizer state load failed: {e}") from e
            logging.error("resume: generator optimizer state load FAILED (%s); moments reset "
                          "(allow_optimizer_state_reset=true)", e)
        self.step = int(state.get("step", 0))
        # EMA: rebuild the shadow if the checkpoint carries one and EMA
        # is enabled in the config. Must happen AFTER ``self.step`` is
        # restored so a fresh EMA is created at the right moment if the
        # previous run had not yet crossed ``ema_start_step``.
        if self.ema_weight > 0.0:
            ema_sd = state.get("generator_ema")
            if ema_sd is not None:
                if self.generator_ema is None:
                    self._init_generator_ema()
                if self.generator_ema is not None:
                    try:
                        self.generator_ema.load_state_dict(ema_sd)
                    except Exception as e:
                        logging.warning("EMA shadow load failed: %s", e)
            elif self.step >= self.ema_start_step and self.generator_ema is None:
                # Resuming past ema_start_step but ckpt has no shadow → init now.
                self._init_generator_ema()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self) -> None:
        cfg = self.config
        max_steps = int(getattr(cfg, "max_steps", 10000))
        ckpt_interval = int(getattr(cfg, "checkpoint_interval", 500))
        log_interval = int(getattr(cfg, "log_interval", 10))
        vis_interval = int(getattr(cfg, "vis_interval", 0))
        max_rolling_steps = getattr(cfg, "max_rolling_steps", None)
        max_rolling_steps = int(max_rolling_steps) if max_rolling_steps is not None else None
        aux_loss_weight = float(getattr(cfg, "aux_loss_weight", 1.0))

        # Multi-slot knobs. When both are at their defaults we fall back to
        # the original one-ride-per-iter code path so existing configs keep
        # working bit-identically.
        slots_per_rank = int(getattr(cfg, "slots_per_rank", 1))
        rolling_steps_per_iter_cfg = getattr(cfg, "rolling_steps_per_iter", None)
        rolling_steps_per_iter = (
            int(rolling_steps_per_iter_cfg) if rolling_steps_per_iter_cfg is not None else None
        )
        use_multislot = (slots_per_rank > 1) or (rolling_steps_per_iter is not None)

        if self.is_main_process:
            logging.info(
                "Starting training: max_steps=%d ckpt_interval=%d log_interval=%d",
                max_steps, ckpt_interval, log_interval,
            )
            if use_multislot:
                logging.info(
                    "Multi-slot mode: slots_per_rank=%d rolling_steps_per_iter=%s",
                    slots_per_rank, rolling_steps_per_iter,
                )
            else:
                logging.info("Single-ride-per-iter mode (legacy path).")

        # First vis flush fires one interval AFTER train start, not immediately.
        self.vis_recorder.reset_timer()

        if use_multislot:
            self._train_multislot(
                max_steps=max_steps,
                ckpt_interval=ckpt_interval,
                log_interval=log_interval,
                vis_interval=vis_interval,
                aux_loss_weight=aux_loss_weight,
                slots_per_rank=slots_per_rank,
                rolling_steps_per_iter=int(rolling_steps_per_iter or 16),
            )
        else:
            self._train_single_ride(
                max_steps=max_steps,
                ckpt_interval=ckpt_interval,
                log_interval=log_interval,
                vis_interval=vis_interval,
                max_rolling_steps=max_rolling_steps,
                aux_loss_weight=aux_loss_weight,
            )

        self._save_checkpoint()
        if self.wandb_enabled:
            wandb.finish()  # type: ignore

    # ------------------------------------------------------------------
    # Single-ride-per-iter path (legacy; slots_per_rank=1, no M cap)
    # ------------------------------------------------------------------
    def _train_single_ride(
        self,
        *,
        max_steps: int,
        ckpt_interval: int,
        log_interval: int,
        vis_interval: int,
        max_rolling_steps: Optional[int],
        aux_loss_weight: float,
    ) -> None:
        epoch = 0
        while self.step < max_steps:
            if self.sampler is not None:
                self.sampler.set_epoch(epoch)
            for batch in self.dataloader:
                if self.step >= max_steps:
                    break
                t0 = time.time()

                meta_list = batch  # list of dicts (batch_size=1).
                if not meta_list:
                    continue
                meta = meta_list[0]

                ride = _load_ride_tensors(
                    self.dataset,
                    meta,
                    device=self.device,
                    dtype=self.dtype,
                    action_dims=self.action_dims,
                    max_frames=self.max_ride_frames,
                )
                if ride is None:
                    continue

                ride_stats = self._train_one_ride(
                    ride=ride,
                    max_rolling_steps=max_rolling_steps,
                    aux_loss_weight=aux_loss_weight,
                )

                self.step += 1
                ride_time = time.time() - t0

                if self.is_main_process and (self.step % log_interval == 0):
                    logging.info(
                        "step=%d ride=%s n_rec=%d total_loss=%.6f ride_time=%.2fs",
                        self.step,
                        os.path.basename(ride["zarr_path"]),
                        ride_stats["num_records"],
                        ride_stats["total_loss"],
                        ride_time,
                    )
                if self.wandb_enabled and (self.step % log_interval == 0):
                    payload = dict(ride_stats)
                    payload["time/ride_seconds"] = ride_time
                    payload["ride/n_latent_frames"] = ride["n_latent_frames"]
                    wandb.log(payload, step=self.step)  # type: ignore

                if self.step > 0 and (self.step % ckpt_interval == 0):
                    self._save_checkpoint()
                    if dist.is_initialized():
                        barrier()

                if vis_interval > 0 and self.step > 0 and (self.step % vis_interval == 0):
                    self._maybe_visualize(ride)

            epoch += 1

    # ------------------------------------------------------------------
    # Multi-slot path (per-rank B slots, M rolling steps per iter,
    # cross-rank lockstep guaranteed by prepare_for_iter)
    # ------------------------------------------------------------------
    def _make_ride_loader(self):
        """Return a zero-arg callable that yields fresh ride tensors on
        demand, cycling the DistributedSampler across epochs indefinitely.

        The batcher calls this to refill a slot whose ride has exhausted.
        Rank-locality is enforced by the existing DistributedSampler —
        each rank sees only its own shard of rides.
        """

        def _gen():
            epoch = 0
            while True:
                if self.sampler is not None:
                    self.sampler.set_epoch(epoch)
                produced_any = False
                for batch in self.dataloader:
                    meta_list = batch
                    if not meta_list:
                        continue
                    meta = meta_list[0]
                    ride = _load_ride_tensors(
                        self.dataset,
                        meta,
                        device=self.device,
                        dtype=self.dtype,
                        action_dims=self.action_dims,
                        max_frames=self.max_ride_frames,
                    )
                    if ride is None:
                        continue
                    produced_any = True
                    yield ride
                if not produced_any:
                    # No rides in an entire epoch — treat as exhaustion
                    # so the outer loop can exit instead of spinning.
                    return
                epoch += 1

        gen_iter = _gen()

        def _loader():
            try:
                return next(gen_iter)
            except StopIteration:
                return None

        return _loader

    def _train_multislot(
        self,
        *,
        max_steps: int,
        ckpt_interval: int,
        log_interval: int,
        vis_interval: int,
        aux_loss_weight: float,
        slots_per_rank: int,
        rolling_steps_per_iter: int,
    ) -> None:
        ride_loader = self._make_ride_loader()
        # Collapse-MAE threshold: per-chunk absolute-error between the
        # student's committed slot-0 chunk and its GT-aligned counterpart.
        # If > threshold the batcher flags the slot for refill at the
        # NEXT prepare_for_iter (DDP-safe; the current iter's rolling
        # steps still execute on every rank so allreduce pairs up). Set
        # to null/None in YAML to disable. See PerSlotRideBatcher's
        # docstring for the exact formula.
        raw_thresh = getattr(self.config, "collapse_mae_threshold", None)
        if raw_thresh in (None, "", "none", "None"):
            collapse_mae_threshold: Optional[float] = None
        else:
            collapse_mae_threshold = float(raw_thresh)
        if self.is_main_process:
            if collapse_mae_threshold is None:
                logging.info("Collapse-MAE early-stop: DISABLED")
            else:
                logging.info(
                    "Collapse-MAE early-stop: threshold=%.3f "
                    "(flagged slots refill at next prepare_for_iter)",
                    collapse_mae_threshold,
                )
        batcher = PerSlotRideBatcher(
            pipeline=self.pipeline,
            slots_per_rank=slots_per_rank,
            device=self.device,
            dtype=self.dtype,
            ride_loader=ride_loader,
            collapse_mae_threshold=collapse_mae_threshold,
        )
        # Running total of rides collapsed across all slots on this rank
        # since training started. Used to emit per-iter deltas to wandb.
        last_collapsed_total = 0

        while self.step < max_steps:
            t0 = time.time()

            # Lockstep refill: every slot gets >= M steps before we roll,
            # so every rank will do exactly B*M rolling-step forwards.
            ready = batcher.prepare_for_iter(
                required_rolling_steps=rolling_steps_per_iter
            )
            if ready < slots_per_rank:
                if self.is_main_process:
                    logging.info(
                        "Dataset exhausted (ready=%d/%d slots). Stopping.",
                        ready, slots_per_rank,
                    )
                break

            iter_stats = self._train_one_iter_multislot(
                batcher=batcher,
                rolling_steps_per_iter=rolling_steps_per_iter,
                aux_loss_weight=aux_loss_weight,
            )

            self.step += 1
            iter_time = time.time() - t0

            if self.is_main_process and (self.step % log_interval == 0):
                # GPU memory footprint snapshot. ``max_memory_allocated``
                # tracks peak allocator usage since last reset (we don't
                # reset — so this grows monotonically through a session
                # and tells us the high-water mark we need to budget for).
                # ``memory_reserved`` is what CUDA holds, which is what
                # nvidia-smi reports.
                if torch.cuda.is_available():
                    mem_alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
                    mem_reserved_gib = torch.cuda.memory_reserved() / (1024 ** 3)
                    mem_peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    mem_str = (
                        f"mem(alloc={mem_alloc_gib:.2f}GiB "
                        f"reserved={mem_reserved_gib:.2f}GiB "
                        f"peak={mem_peak_gib:.2f}GiB)"
                    )
                else:
                    mem_str = "mem(cuda-off)"
                logging.info(
                    "step=%d n_rec=%d total_loss=%.6f iter_time=%.2fs %s | %s",
                    self.step,
                    iter_stats["num_records"],
                    iter_stats["total_loss"],
                    iter_time,
                    mem_str,
                    batcher.summary(),
                )
            # Collapse-MAE telemetry. We log:
            #   - a per-slot MAE snapshot (taken at the end of the iter
            #     from the batcher, so it reflects the freshest committed
            #     chunk on each slot's current ride),
            #   - a mean MAE across slots (rank-local, no allreduce),
            #   - a rank-local delta count of rides retired this iter by
            #     the collapse gate.
            mae_snapshot = batcher.mae_snapshot()
            collapsed_total = int(batcher.num_collapsed_rides)
            collapsed_delta = max(0, collapsed_total - last_collapsed_total)
            last_collapsed_total = collapsed_total
            if self.wandb_enabled and (self.step % log_interval == 0):
                payload = dict(iter_stats)
                payload["time/iter_seconds"] = iter_time
                payload["batcher/slots_per_rank"] = float(slots_per_rank)
                payload["batcher/rolling_steps_per_iter"] = float(rolling_steps_per_iter)
                if mae_snapshot:
                    payload["collapse/mae_mean"] = float(
                        sum(mae_snapshot) / len(mae_snapshot)
                    )
                    payload["collapse/mae_max"] = float(max(mae_snapshot))
                    for i, v in enumerate(mae_snapshot):
                        payload[f"collapse/mae_slot{i}"] = float(v)
                payload["collapse/rides_retired_delta"] = float(collapsed_delta)
                payload["collapse/rides_retired_total"] = float(collapsed_total)
                if collapse_mae_threshold is not None:
                    payload["collapse/threshold"] = float(collapse_mae_threshold)
                # MAE-compute failures: count of times the per-chunk MAE
                # diagnostic threw inside the batcher. Non-zero means the
                # collapse gate is silently disabled for those slots/iters
                # — exactly the failure mode the run is meant to catch.
                payload["collapse/mae_compute_failures"] = float(
                    int(getattr(batcher, "mae_compute_failures", 0))
                )
                wandb.log(payload, step=self.step)  # type: ignore
            if (
                self.is_main_process
                and collapsed_delta > 0
                and collapse_mae_threshold is not None
            ):
                logging.info(
                    "collapse: %d ride(s) retired this iter (total=%d, "
                    "threshold=%.3f, mae={mean=%.3f, max=%.3f})",
                    collapsed_delta,
                    collapsed_total,
                    collapse_mae_threshold,
                    (sum(mae_snapshot) / len(mae_snapshot)) if mae_snapshot else 0.0,
                    max(mae_snapshot) if mae_snapshot else 0.0,
                )

            # Action-teacher fallback telemetry. The teacher returns
            # ``None`` on any internal failure (VAE / CoTracker / ss_vae
            # error, or sanity checks fail) and the aux losses then
            # silently fall back to commanded-action targets — which
            # changes the experimental setup without changing the run
            # status. Surface call/failure counts every log_interval to
            # both stdout and wandb so a sustained fallback is visible.
            if (
                self.is_main_process
                and self.action_teacher_enabled
                and (self.step % log_interval == 0)
            ):
                self._log_teacher_telemetry()

            if self.step > 0 and (self.step % ckpt_interval == 0):
                self._save_checkpoint()
                if dist.is_initialized():
                    barrier()

            # Wall-clock-triggered slot-0 visualization. Records were
            # buffered inside `_train_one_iter_multislot` on rank 0 for
            # ride_slot_idx=0; this call decodes + writes an mp4 if the
            # configured interval has elapsed. No-op on non-main ranks.
            flushed = self.vis_recorder.maybe_flush(
                vae=getattr(self.model, "vae", None),
                device=self.device,
                dtype=self.dtype,
                step=self.step,
            )
            if flushed and self.is_main_process:
                logging.info(
                    "vis: flushed %d chunks at step=%d",
                    self.vis_recorder.buffer_len(), self.step,
                )

            # Legacy step-count vis (single-ride path); ignored here.
            _ = vis_interval

    # ------------------------------------------------------------------
    # One multi-slot training iter
    # ------------------------------------------------------------------
    def _train_one_iter_multislot(
        self,
        *,
        batcher: PerSlotRideBatcher,
        rolling_steps_per_iter: int,
        aux_loss_weight: float,
    ) -> Dict[str, float]:
        """Run `rolling_steps_per_iter` rolling-step forwards on every slot.

        Backward pattern: forward-side ``no_sync()``. DDP's
        ``require_backward_grad_sync`` flag is set during ``forward()``
        (not during ``backward()``); ``DistributedDataParallel.no_sync()``
        wrapping a backward call is a no-op (see PyTorch issue
        github.com/pytorch/pytorch/issues, "no_sync doesn't affect
        backward() calls, only forward() calls").

        Therefore we wrap each non-final FORWARD in the relevant DDP
        wrapper's ``no_sync()`` context:

          * Generator forward (``batcher.step_slot``) on iters
            ``flat_idx < total - 1`` runs inside ``generator_ddp.no_sync()``.
            On the final iter it runs in nullcontext, so its eventual
            backward fires the lone allreduce for the iter.
          * Fake-score forward (inside ``model.generator_loss_on_slots``,
            invoked by ``_process_pending``) on the in-loop calls runs
            inside ``fake_score_ddp.no_sync()``. The after-loop call (the
            final fake forward) runs in nullcontext, allreducing once.

        DDP's per-graph reducer state is then stamped at forward time
        and consulted when each backward propagates through THAT
        forward's graph; backward-side context wrappers don't matter.

        Net effect: across ``slots_per_rank * rolling_steps_per_iter``
        backwards, exactly one generator-allreduce and one
        fake-score-allreduce fire per optimizer step.

        Lockstep guarantee: ``prepare_for_iter`` has already ensured every
        slot on every rank has >= ``rolling_steps_per_iter`` steps
        remaining, so every rank runs the same number of forwards /
        backwards and the allreduces pair up.
        """
        self.optimizer.zero_grad(set_to_none=True)
        if self.fake_optimizer is not None:
            self.fake_optimizer.zero_grad(set_to_none=True)

        total_loss_accum = 0.0
        fake_loss_accum = 0.0
        num_records = 0
        num_fake_backwards = 0
        slot_loss_sum: Dict[int, float] = {}
        slot_loss_count: Dict[int, int] = {}
        slot_ride_contributions: Dict[int, int] = {}

        def _gen_no_sync():
            if self.generator_ddp is not None:
                return self.generator_ddp.no_sync()
            return contextlib.nullcontext()

        def _fake_no_sync():
            if self.fake_score_ddp is not None:
                return self.fake_score_ddp.no_sync()
            return contextlib.nullcontext()

        def _process_pending(pending_records, pending_ride_slot_idx):
            """Forward fake_score + backward generator + backward fake.

            The CALLER is responsible for wrapping this call in the right
            ``fake_score_ddp.no_sync()`` context (or nullcontext on the
            final iter) so the fake_score's forward is correctly stamped
            for its eventual allreduce. Generator-side allreduce is
            determined by whether the previous ``step_slot`` (forward)
            ran inside ``generator_ddp.no_sync()``.

            Backwards are run in plain context: backward-side no_sync
            wrappers are a no-op in PyTorch DDP, so wrapping them here
            would be misleading.
            """
            teacher_z = None
            if self.action_teacher_enabled and pending_records:
                first = pending_records[0]
                p = getattr(first, "pred_x0_all_slots", None)
                if p is not None:
                    teacher_z = self._compute_teacher_z_per_slot(p)
            step_loss, step_log, fake_loss = self.model.generator_loss_on_slots(
                slot_outputs=list(pending_records),
                aux_loss_weight=aux_loss_weight,
                teacher_z_per_slot=teacher_z,
            )
            if step_loss.requires_grad:
                step_loss.backward()
            fake_val = 0.0
            if fake_loss is not None and fake_loss.requires_grad:
                fake_loss.backward()
                fake_val = float(fake_loss.detach().item())
            return (
                float(step_loss.detach().item()),
                len(pending_records),
                step_log,
                fake_val,
            )

        def _record_bookkeeping(pending_records, sv, n_rec, slog, fake_val, pending_ride_slot_idx):
            nonlocal total_loss_accum, num_records, fake_loss_accum, num_fake_backwards
            total_loss_accum += sv
            num_records += n_rec
            if fake_val != 0.0:
                fake_loss_accum += fake_val
                num_fake_backwards += 1
            slot_ride_contributions[pending_ride_slot_idx] = (
                slot_ride_contributions.get(pending_ride_slot_idx, 0) + 1
            )
            for rec in pending_records:
                slot_idx = int(rec.slot_idx)
                mean_key = f"loss/slot{slot_idx}_mean"
                mean_val_tensor = slog.get(mean_key)
                if mean_val_tensor is not None and torch.is_tensor(mean_val_tensor):
                    rec_val = float(mean_val_tensor.item())
                else:
                    rec_val = sv / max(n_rec, 1)
                slot_loss_sum[slot_idx] = slot_loss_sum.get(slot_idx, 0.0) + rec_val
                slot_loss_count[slot_idx] = slot_loss_count.get(slot_idx, 0) + 1

        # Total forward count (also = backward count) over this iter.
        # ``prepare_for_iter`` guaranteed every slot has >=
        # rolling_steps_per_iter steps, so every (step_idx, ride_slot_idx)
        # pair will produce a non-empty records list.
        total_iters = int(rolling_steps_per_iter) * int(batcher.slots_per_rank)
        with autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.use_mixed_precision):
            # One-step look-ahead schedule: at logical iter ``flat_idx`` we
            # run forward(flat_idx) and (if there is one queued) backward
            # for forward(flat_idx - 1). This lets us know, at the time we
            # call ``step_slot``, whether THIS forward is the last one of
            # the iter -- which determines whether to wrap it in
            # ``generator_ddp.no_sync()``.
            #
            # Sync rules (see method docstring):
            #   * generator forward(k) wrapped in gen no_sync iff k < N-1
            #   * fake_score forward(k) (= the in-loop _process_pending
            #     call after forward(k+1)) wrapped in fake no_sync iff
            #     k < N-1; the after-loop _process_pending call
            #     (= fake forward(N-1)) runs in nullcontext.
            pending_records = None
            pending_ride_slot_idx = -1
            flat_idx = 0

            for step_idx in range(rolling_steps_per_iter):
                for ride_slot_idx in range(batcher.slots_per_rank):
                    is_last_forward = (flat_idx == total_iters - 1)
                    flat_idx += 1
                    # Generator forward sync state is stamped HERE,
                    # consulted when the matching backward fires.
                    gen_fwd_ctx = (
                        contextlib.nullcontext()
                        if is_last_forward
                        else _gen_no_sync()
                    )
                    with gen_fwd_ctx:
                        records = batcher.step_slot(ride_slot_idx)
                    if records is None or len(records) == 0:
                        # prepare_for_iter should prevent this; if it
                        # ever happens, skip and hope the lockstep
                        # guarantee on other ranks holds. (A genuine
                        # ride exhaustion mid-iter would deadlock DDP
                        # regardless of where we set sync.)
                        continue
                    # Visualization: capture rank-0 ride_slot_0's slot-0
                    # pred_x0 into the rolling buffer. ``observe`` no-ops
                    # on non-main ranks or when vis is disabled.
                    if ride_slot_idx == 0:
                        self.vis_recorder.observe(
                            records, batcher.slots[ride_slot_idx]
                        )
                    if pending_records is not None:
                        # In-loop _process_pending: this fires the
                        # fake-score forward for the PREVIOUS iter's
                        # records. That forward is non-final (a later
                        # one will follow in the after-loop block), so
                        # wrap in fake's no_sync.
                        with _fake_no_sync():
                            sv, n, slog, fv = _process_pending(
                                pending_records, pending_ride_slot_idx
                            )
                        _record_bookkeeping(
                            pending_records, sv, n, slog, fv, pending_ride_slot_idx
                        )
                        del slog
                    pending_records = records
                    pending_ride_slot_idx = ride_slot_idx

            # Final _process_pending: this fires the LAST fake-score
            # forward AND drives the last generator backward (which
            # back-props through the forward we ran outside no_sync
            # above). Both fire their respective allreduces here.
            if pending_records is not None:
                sv, n, slog, fv = _process_pending(
                    pending_records, pending_ride_slot_idx
                )
                _record_bookkeeping(
                    pending_records, sv, n, slog, fv, pending_ride_slot_idx
                )

        # Sync grads for trainable params outside the DDP-wrapped DiT
        # (action_projection). Must run BEFORE the uniformity check.
        self._all_reduce_extra_trainable_grads()
        # Grad-uniformity check BEFORE clip + step (raises on mismatch).
        self._assert_grad_uniformity()

        # Clip + optimizer step (generator).
        total_grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.optimizer.param_groups[0]["params"] if p.grad is not None],
            max_norm=self.max_grad_norm,
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._maybe_update_generator_ema()

        # Clip + optimizer step (fake_score).
        fake_grad_norm_val = 0.0
        if self.fake_optimizer is not None:
            fake_params_with_grad = [
                p
                for p in self._fake_optimizer_params()
                if p.grad is not None
            ]
            if fake_params_with_grad:
                fake_grad_norm = torch.nn.utils.clip_grad_norm_(
                    fake_params_with_grad, max_norm=self.fake_max_grad_norm
                )
                fake_grad_norm_val = (
                    float(fake_grad_norm.item())
                    if torch.is_tensor(fake_grad_norm)
                    else float(fake_grad_norm)
                )
                self.fake_optimizer.step()
            self.fake_optimizer.zero_grad(set_to_none=True)

        stats: Dict[str, float] = {
            "total_loss": total_loss_accum / max(num_records, 1),
            "total_loss_sum": total_loss_accum,
            "num_records": float(num_records),
            "grad_norm": float(total_grad_norm.item())
                if torch.is_tensor(total_grad_norm)
                else float(total_grad_norm),
        }
        if self.fake_optimizer is not None:
            stats["fake/loss"] = fake_loss_accum / max(num_fake_backwards, 1)
            stats["fake/loss_sum"] = fake_loss_accum
            stats["fake/num_backwards"] = float(num_fake_backwards)
            stats["fake/grad_norm"] = fake_grad_norm_val
        for slot_idx, loss_sum in slot_loss_sum.items():
            cnt = max(slot_loss_count.get(slot_idx, 1), 1)
            stats[f"loss/slot{slot_idx}_mean"] = loss_sum / cnt
            stats[f"loss/slot{slot_idx}_count"] = float(cnt)
        for ride_slot_idx, contrib in slot_ride_contributions.items():
            stats[f"batcher/ride_slot{ride_slot_idx}_steps"] = float(contrib)
        return stats

    # ------------------------------------------------------------------
    # One ride (legacy single-ride path)
    # ------------------------------------------------------------------
    def _train_one_ride(
        self,
        ride: Dict[str, torch.Tensor],
        *,
        max_rolling_steps: Optional[int],
        aux_loss_weight: float,
    ) -> Dict[str, float]:
        """Run warmup + steady-state rolling on a single ride. Backprops per
        record (or per step) to bound memory. Returns aggregated ride stats."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.fake_optimizer is not None:
            self.fake_optimizer.zero_grad(set_to_none=True)

        total_loss_accum = 0.0
        fake_loss_accum = 0.0
        num_records = 0
        num_fake_backwards = 0
        slot_loss_sum: Dict[int, float] = {}
        slot_loss_count: Dict[int, int] = {}

        # Drive the pipeline's ride-rollout generator. Each yielded record is
        # a grad-enabled slot output. We compute its loss, backward it, and
        # discard the graph (records do NOT span steps because the pipeline
        # detaches the next-step live-window state).
        with autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.use_mixed_precision):
            rollout_iter = self.pipeline.rollout_ride(
                gt_latents=ride["latents"],
                gt_actions=ride["z_actions"],
                prompt_embeds=ride["prompt_embeds"],
                max_rolling_steps=max_rolling_steps,
            )

            # Pull step-level lists of records. Each list is one rolling
            # step's grad slots (slot 0 + aux, sharing a single grad graph).
            # Summed-loss backward per list so we don't backprop through the
            # same graph twice.
            #
            # DDP OPTIMIZATION — one-step look-ahead with `no_sync()`:
            #   The intent is: optimizer.step() fires once per ride; ~100s
            #   of backwards in between. `no_sync()` should let the
            #   intermediate backwards accumulate gradients LOCALLY and
            #   only the FINAL backward should fire a single all-reduce.
            #
            # WARNING (legacy path bug, not on multi-slot critical path):
            #   PyTorch's `DistributedDataParallel.no_sync()` actually
            #   takes effect during the FORWARD call (it gates DDP's
            #   `prepare_for_backward` reducer hookup); wrapping ONLY the
            #   `backward()` call as below is a no-op (each backward will
            #   still allreduce). The forwards happen inside
            #   `pipeline.rollout_ride()` (= `next(iterator)` below),
            #   which is OUTSIDE these `no_sync()` contexts.
            #   See ``_train_one_iter_multislot`` for the corrected
            #   forward-side sync pattern. This single-ride path is
            #   only reached when slots_per_rank<=1 AND
            #   rolling_steps_per_iter is None — neither of which the
            #   Phase-1 YAML uses — so we keep the (suboptimal) layout
            #   here rather than risk a test-coverage gap. TODO: lift the
            #   forward-side fix into this path too if it's reactivated.
            def _gen_no_sync():
                if self.generator_ddp is not None:
                    return self.generator_ddp.no_sync()
                return contextlib.nullcontext()

            def _fake_no_sync():
                if self.fake_score_ddp is not None:
                    return self.fake_score_ddp.no_sync()
                return contextlib.nullcontext()

            def _process_step(step_records, is_last):
                """Backward one step (gen + fake); returns
                (step_loss_val, n_records, step_log, fake_loss_val)
                for bookkeeping."""
                teacher_z = None
                if self.action_teacher_enabled and step_records:
                    first = step_records[0]
                    p = getattr(first, "pred_x0_all_slots", None)
                    if p is not None:
                        teacher_z = self._compute_teacher_z_per_slot(p)
                step_loss, step_log, fake_loss = self.model.generator_loss_on_slots(
                    slot_outputs=list(step_records),
                    aux_loss_weight=aux_loss_weight,
                    teacher_z_per_slot=teacher_z,
                )
                gen_ctx = contextlib.nullcontext() if is_last else _gen_no_sync()
                fake_ctx = contextlib.nullcontext() if is_last else _fake_no_sync()
                if step_loss.requires_grad:
                    with gen_ctx:
                        step_loss.backward()
                fake_val = 0.0
                if fake_loss is not None and fake_loss.requires_grad:
                    with fake_ctx:
                        fake_loss.backward()
                    fake_val = float(fake_loss.detach().item())
                sv = float(step_loss.detach().item())
                n = len(step_records)
                return sv, n, step_log, fake_val

            def _record_step_bookkeeping(step_records, step_loss_val, n_step_records, step_log, fake_val):
                nonlocal total_loss_accum, num_records, fake_loss_accum, num_fake_backwards
                total_loss_accum += step_loss_val
                num_records += n_step_records
                if fake_val != 0.0:
                    fake_loss_accum += fake_val
                    num_fake_backwards += 1
                for rec in step_records:
                    slot_idx = int(rec.slot_idx)
                    mean_key = f"loss/slot{slot_idx}_mean"
                    mean_val_tensor = step_log.get(mean_key)
                    if mean_val_tensor is not None and torch.is_tensor(mean_val_tensor):
                        rec_val = float(mean_val_tensor.item())
                    else:
                        rec_val = step_loss_val / max(n_step_records, 1)
                    slot_loss_sum[slot_idx] = slot_loss_sum.get(slot_idx, 0.0) + rec_val
                    slot_loss_count[slot_idx] = slot_loss_count.get(slot_idx, 0) + 1

            # Prefetch one record-list so we can tell "more coming" vs "last".
            iterator = iter(rollout_iter)
            pending = None
            while True:
                try:
                    candidate = next(iterator)
                except StopIteration:
                    candidate = None
                if candidate is not None and len(candidate) == 0:
                    continue
                if pending is None:
                    pending = candidate
                    if pending is None:
                        break  # ride produced no grad-enabled records
                    continue
                is_last = candidate is None
                sv, n_rec, slog, fv = _process_step(pending, is_last=is_last)
                _record_step_bookkeeping(pending, sv, n_rec, slog, fv)
                del slog
                pending = candidate
                if is_last:
                    break

        # Sync grads for trainable params outside the DDP-wrapped DiT
        # (action_projection). Must run BEFORE the uniformity check so
        # the check sees a consistent world state.
        self._all_reduce_extra_trainable_grads()
        # Grad-uniformity check BEFORE clip + step (raises on mismatch).
        self._assert_grad_uniformity()

        # Gradient clip + optimizer step at the END of the ride (generator).
        total_grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.optimizer.param_groups[0]["params"] if p.grad is not None],
            max_norm=self.max_grad_norm,
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._maybe_update_generator_ema()

        # Gradient clip + optimizer step (fake_score).
        fake_grad_norm_val = 0.0
        if self.fake_optimizer is not None:
            fake_params_with_grad = [
                p
                for p in self._fake_optimizer_params()
                if p.grad is not None
            ]
            if fake_params_with_grad:
                fake_grad_norm = torch.nn.utils.clip_grad_norm_(
                    fake_params_with_grad, max_norm=self.fake_max_grad_norm
                )
                fake_grad_norm_val = (
                    float(fake_grad_norm.item())
                    if torch.is_tensor(fake_grad_norm)
                    else float(fake_grad_norm)
                )
                self.fake_optimizer.step()
            self.fake_optimizer.zero_grad(set_to_none=True)

        # Assemble stats.
        stats: Dict[str, float] = {
            "total_loss": total_loss_accum / max(num_records, 1),
            "total_loss_sum": total_loss_accum,
            "num_records": float(num_records),
            "grad_norm": float(total_grad_norm.item()) if torch.is_tensor(total_grad_norm) else float(total_grad_norm),
        }
        if self.fake_optimizer is not None:
            stats["fake/loss"] = fake_loss_accum / max(num_fake_backwards, 1)
            stats["fake/loss_sum"] = fake_loss_accum
            stats["fake/num_backwards"] = float(num_fake_backwards)
            stats["fake/grad_norm"] = fake_grad_norm_val
        for slot_idx, loss_sum in slot_loss_sum.items():
            cnt = max(slot_loss_count.get(slot_idx, 1), 1)
            stats[f"loss/slot{slot_idx}_mean"] = loss_sum / cnt
            stats[f"loss/slot{slot_idx}_count"] = float(cnt)
        return stats

    # ------------------------------------------------------------------
    # Visualization (simple: dump slot 0 pred_x0 pixels for the first few
    # rolling steps to an MP4). Off by default via vis_interval=0.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _maybe_visualize(self, ride: Dict[str, torch.Tensor]) -> None:
        if not self.is_main_process:
            return
        try:
            frames: List[torch.Tensor] = []
            rollout_iter = self.pipeline.rollout_ride(
                gt_latents=ride["latents"],
                gt_actions=ride["z_actions"],
                prompt_embeds=ride["prompt_embeds"],
                max_rolling_steps=int(getattr(self.config, "vis_max_steps", 32)),
            )
            for step_records in rollout_iter:
                for out in step_records:
                    if out.slot_idx != 0:
                        continue
                    frames.append(out.pred_x0.detach().float().cpu())
            if not frames:
                return
            latents = torch.cat(frames, dim=1)  # [1, steps*npb, C, H, W]
            # Decode to pixel using the generator's VAE wrapper (if available).
            vae = getattr(self.model, "vae", None)
            if vae is None:
                return
            pixels = vae.decode_to_pixel(latents.to(self.device, dtype=self.dtype))
            # Save latents for debugging (writing a full MP4 encoder here is
            # overkill for a placeholder; downstream tooling decodes).
            out_dir = self.log_dir / "vis"
            out_dir.mkdir(exist_ok=True)
            path = out_dir / f"step_{self.step:07d}_pixels.pt"
            torch.save(pixels.detach().cpu(), path)
            logging.info("Saved visualization: %s", path)
        except Exception as e:
            logging.warning("visualization failed: %s", e)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Phase-1 rolling-staircase DMD trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to OmegaConf yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[],
                        help="Optional OmegaConf dotlist overrides, e.g. lr=1e-5 max_steps=1000")
    args = parser.parse_args()

    # Merge overrides in-memory on each rank independently. Earlier we
    # wrote the merged config to a shared tmp YAML and reloaded by
    # path, which raced across ranks — a later rank could load another
    # rank's half-written file and quietly drop keys like
    # ``denoising_loss_type``, crashing deep in model build. Keeping the
    # merge in-memory is race-free: every rank produces the same
    # DictConfig object from the same inputs and never touches disk.
    if args.override:
        base = OmegaConf.load(args.config)
        override = OmegaConf.from_dotlist(list(args.override))
        cfg = OmegaConf.merge(base, override)
    else:
        cfg = OmegaConf.load(args.config)

    trainer = RollingStaircaseDMDTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
