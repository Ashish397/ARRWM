"""fp32 master weights for optimizers over bf16 parameters (2026-12-11, v2).

WHY. The generator and the DMD fake score are held in bf16 and stepped by an (8-bit) AdamW at lr ~1e-5. A bf16 weight
of magnitude |w| has a rounding step of ~|w| * 2^-8; an Adam update of ~lr is below HALF of that for |w| >~ 2.5e-3, so
round-to-nearest throws the update away. Measured on the as-designed stationary run (s100 -> s200): only 3.0 %
(generator) / 9.4 % (fake score) of weights with |w| >= 0.01 -- 72 % of each network -- changed at all.

WHAT. ``install_fp32_master(opt)`` patches an existing optimizer INSTANCE (keeps its class, param_groups, state, lr
handling, isinstance checks, schedulers) so that the update is applied to an fp32 master copy of every bf16 parameter
and the bf16 parameter is then set, IN PLACE, to the master's round-to-nearest.

v2 (expert design review, 2026-12-11): v1 swapped ``p.data`` to the fp32 master inside step(). Changing a parameter's
dtype through ``.data`` makes autograd build a NEW grad accumulator for it, so DDP's all-reduce hooks (attached to the
old accumulator) silently stopped firing after the first step -- every rank trained its own model (measured: bucket
all-reduces per backward [1,0,0,0] instead of [1,2,2,2]). v2 NEVER changes a model parameter's dtype, storage identity
or accumulator: inside step() the fp32 master tensor temporarily REPLACES the parameter in the optimizer's own
param_groups list (and the optimizer state is re-keyed to it), the optimizer steps it, everything is swapped back, and
the model parameter is updated with ``p.copy_(master)`` under no_grad.

Details:
  * chunked (``chunk_numel`` elements at a time) so the transient fp32 masters + fp32 grads on the GPU stay bounded;
  * ``offload="cpu"``: masters live in pinned host memory and are streamed per chunk (GH200 NVLink-C2C);
  * masters are created LAZILY at the first ``step()`` from the live parameters;
  * desync check (fail fast): before each update the live bf16 weight must equal the master's rounding, else something
    wrote the weights in place since the last step and stepping would silently undo it -> RuntimeError;
  * ``state_dict()`` adds ``fp32_master`` (per-parameter index, on CPU); ``load_state_dict()`` restores it (accepting a
    saved master only if its rounding equals the live weight) and loads the optimizer state while the param list holds
    fp32 placeholders, so torch's dtype cast keeps the moment buffers in fp32.
"""
from __future__ import annotations

import logging
import types
from typing import Dict, List, Tuple

import torch

_KEY = "fp32_master"


def _all_params(opt: torch.optim.Optimizer) -> List[torch.Tensor]:
    return [p for g in opt.param_groups for p in g["params"]]


def _locate(opt) -> Dict[int, Tuple[int, int]]:
    return {id(p): (gi, pi) for gi, g in enumerate(opt.param_groups) for pi, p in enumerate(g["params"])}


def install_fp32_master(opt: torch.optim.Optimizer, *, chunk_numel: int = 250_000_000, name: str = "opt",
                        offload: str = "none") -> torch.optim.Optimizer:
    """``offload="cpu"``: masters live in pinned host memory and are streamed to the GPU one chunk at a time inside
    ``step()``. Net GPU cost = one chunk of fp32 masters + fp32 grads instead of a full fp32 copy."""
    if getattr(opt, "_fp32_master_installed", False):
        return opt
    base_step = opt.step
    base_state_dict = opt.state_dict
    base_load_state_dict = opt.load_state_dict
    opt._fp32_master: Dict[int, torch.Tensor] = {}          # id(param) -> fp32 master
    opt._fp32_master_installed = True
    opt._fp32_master_chunk = int(chunk_numel)
    opt._fp32_master_name = name
    opt._fp32_master_offload = str(offload).lower()
    if opt._fp32_master_offload not in ("none", "cpu"):
        raise ValueError(f"install_fp32_master: offload must be 'none' or 'cpu', got {offload!r}")
    cpu_off = opt._fp32_master_offload == "cpu"

    def _new_master(p):
        m = p.detach().to("cpu" if cpu_off else p.device, dtype=torch.float32, copy=True)
        if cpu_off and torch.cuda.is_available():
            m = m.pin_memory()
        return m

    def _ensure_masters(self):
        for p in _all_params(self):
            if p.dtype == torch.float32:
                continue
            m = self._fp32_master.get(id(p))
            want = torch.device("cpu") if cpu_off else p.device
            if m is None or m.shape != p.shape or m.device != want:
                self._fp32_master[id(p)] = _new_master(p)

    def step(self, closure=None):
        if closure is not None:
            raise RuntimeError(f"[fp32-master {self._fp32_master_name}] closures are not supported")
        _ensure_masters(self)
        loc = _locate(self)
        all_p = _all_params(self)
        params = [p for p in all_p if p.grad is not None]
        loss = None
        i = 0
        while i < len(params):
            chunk, n = [], 0
            while i < len(params) and (not chunk or n + params[i].numel() <= self._fp32_master_chunk):
                chunk.append(params[i]); n += params[i].numel(); i += 1
            in_chunk = set(id(p) for p in chunk)
            swapped = []     # (model_param, step_tensor, gi, pi)
            # 1) build the fp32 step tensors for this chunk's bf16 params (+ desync check); fp32 params step as-is
            try:
                for p in chunk:
                    if p.dtype == torch.float32:
                        continue
                    gi, pi = loc[id(p)]
                    m = self._fp32_master[id(p)]
                    q = m.to(p.device, non_blocking=True) if cpu_off else m
                    if not torch.equal(q.to(p.dtype), p.detach()):
                        n_bad = int((q.to(p.dtype) != p.detach()).sum())
                        raise RuntimeError(
                            f"[fp32-master {self._fp32_master_name}] {n_bad}/{p.numel()} elements of a parameter of "
                            f"shape {tuple(p.shape)} no longer equal their fp32 master's rounding: something wrote the "
                            f"weights in place outside the optimizer (late checkpoint load? EMA copy? manual edit?). "
                            f"Refusing to step (it would silently undo that write).")
                    q.grad = p.grad.to(torch.float32)
                    swapped.append((p, q, gi, pi))
            except Exception:
                for _, q, _, _ in swapped:
                    q.grad = None
                raise
            # 2) put the fp32 step tensors into the optimizer's own param list and re-key their state
            for p, q, gi, pi in swapped:
                self.param_groups[gi]["params"][pi] = q
                if p in self.state:
                    self.state[q] = self.state.pop(p)
            # 3) hide every other parameter's grad so the base optimizer steps only this chunk
            hidden = [(p, p.grad) for p in all_p if id(p) not in in_chunk and p.grad is not None]
            for p, _ in hidden:
                p.grad = None
            try:
                loss = base_step()
            finally:
                for p, g in hidden:
                    p.grad = g
                for p, q, gi, pi in swapped:
                    self.param_groups[gi]["params"][pi] = p
                    if q in self.state:
                        self.state[p] = self.state.pop(q)
                    q.grad = None
                    with torch.no_grad():
                        p.copy_(q)        # IN PLACE: p keeps its dtype, storage, autograd accumulator and DDP hooks
                    if cpu_off:
                        self._fp32_master[id(p)].copy_(q, non_blocking=True)
            if cpu_off and torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()   # D2H of this chunk done before its GPU copies are freed
        return loss

    def state_dict(self):
        sd = base_state_dict()
        _ensure_masters(self)
        idx = {id(p): k for k, p in enumerate(_all_params(self))}
        # saved on CPU: never allocate a second full fp32 copy on the GPU just to checkpoint it
        sd[_KEY] = {idx[pid]: m.detach().to("cpu", copy=True) for pid, m in self._fp32_master.items() if pid in idx}
        return sd

    def load_state_dict(self, sd):
        sd = dict(sd)
        masters = sd.pop(_KEY, None) or {}
        plist = _all_params(self)
        new_masters, n_ok, n_bad = {}, 0, 0
        for k, p in enumerate(plist):
            if p.dtype == torch.float32:
                continue
            m = masters.get(k, masters.get(str(k)))
            if m is not None:
                m_cpu = m.to(device="cpu", dtype=torch.float32)          # compare on CPU: no GPU spike
                if m_cpu.shape == p.shape and torch.equal(m_cpu.to(p.dtype), p.detach().to("cpu")):
                    if cpu_off:
                        new_masters[id(p)] = m_cpu.pin_memory() if torch.cuda.is_available() else m_cpu.clone()
                    else:
                        new_masters[id(p)] = m_cpu.to(p.device)
                    n_ok += 1
                    continue
                n_bad += 1
            new_masters[id(p)] = _new_master(p)
        # Load the optimizer state with fp32 PLACEHOLDERS in the param list (never touching the model params):
        # torch's load_state_dict casts floating state to the param's dtype/device (bitsandbytes' quantised state is
        # non-castable). Zero-size placeholders carry dtype+device without memory.
        loc = _locate(self)
        swapped = []
        for p in plist:
            if p.dtype != torch.float32:
                gi, pi = loc[id(p)]
                ph = torch.empty(0, dtype=torch.float32, device=p.device)
                self.param_groups[gi]["params"][pi] = ph
                swapped.append((p, ph, gi, pi))
        try:
            base_load_state_dict(sd)
        finally:
            for p, ph, gi, pi in swapped:
                self.param_groups[gi]["params"][pi] = p
                if ph in self.state:
                    self.state[p] = self.state.pop(ph)
        self._fp32_master.clear()
        self._fp32_master.update(new_masters)
        if not masters:
            logging.warning("[fp32-master %s] checkpoint has no fp32 master: masters derived from the live bf16 weights",
                            self._fp32_master_name)
        else:
            logging.info("[fp32-master %s] restored %d masters; %d did not match the live weights (re-derived)",
                         self._fp32_master_name, n_ok, n_bad)

    opt.step = types.MethodType(step, opt)
    opt.state_dict = types.MethodType(state_dict, opt)
    opt.load_state_dict = types.MethodType(load_state_dict, opt)
    return opt
