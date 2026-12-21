"""Weight-update guard (2026-12-11, v2): fail FAST if a module that should train has stopped moving, a frozen one moved,
or the data-parallel ranks have diverged.

Motivation: bf16 params + 8-bit AdamW at lr 1e-5 silently rounded away ~72 % of the student's and fake score's updates
for an entire 8-node run; and the first fp32-master fix silently disconnected DDP's all-reduce (each rank trained its
own model). Loss curves and gradient norms looked normal both times. This guard measures what matters.

Per window (every ``every`` distinct trainer steps), for each trainable module with a known optimizer:
  * n = number of optimizer steps the module actually took in the window (from the optimizer's per-param 'step' state).
    n == 0 -> the window is skipped for that module (e.g. GAN before its start step, CARN with every pair rejected),
    but ``max_idle_windows`` consecutive idle windows FAIL (an optimizer that never steps is a bug);
  * CHANGE test: the fraction of sampled weights that changed must be >= ``min_frac`` per |w| bucket. Weights with an
    fp32 master (utils/master_weights) are tested on the MASTER values (the bf16 view only flips at rounding midpoints);
  * MAGNITUDE test: median |delta| of the sampled (master) weights must be >= ``min_move`` * lr * sqrt(n) (Adam moves a
    weight ~lr per step; noisy steps add like a random walk). Weight decay alone on a zero gradient moves them
    ~lr*wd*|w| per step -> caught. fp32 modules whose window moved NOTHING (all-zero gradients) count as idle;
  * live bf16 weights must equal their masters' rounding (in-place writes would otherwise be silently undone);
Frozen modules: every sampled element bit-identical to the first snapshot.
Cross-rank (``rank_checksum``): a checksum of the sampled live weights of every module is compared across ranks with
all_reduce MIN/MAX -- every call for the first ``early_steps`` steps, then every window. Any difference = divergence.
All failures are all-reduced so EVERY rank raises together (``abort``).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

BUCKETS: Tuple[float, ...] = (0.0, 1e-3, 1e-2, float("inf"))


class UpdateGuardError(RuntimeError):
    pass


def _bucket_names() -> List[str]:
    return [(f"{lo:g}-{hi:g}" if hi != float("inf") else f">={lo:g}") for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:])]


def _opt_step_count(opt, params) -> Optional[int]:
    """Max per-param 'step' in the optimizer state over the given params (torch: tensor/float; bnb: int)."""
    if opt is None:
        return None
    best = None
    for p in params:
        st = opt.state.get(p)
        if not st or "step" not in st:
            continue
        v = st["step"]
        v = int(v.item()) if torch.is_tensor(v) else int(v)
        best = v if best is None else max(best, v)
    return 0 if best is None else best


def _opt_lr(opt) -> Optional[float]:
    if opt is None or not opt.param_groups:
        return None
    return float(max(g.get("lr", 0.0) for g in opt.param_groups))


class _Sampler:
    def __init__(self, module: torch.nn.Module, per_module: int, seed: int, trainable_only: bool):
        params = [(n, p) for n, p in module.named_parameters()
                  if p.is_floating_point() and (p.requires_grad or not trainable_only)]
        total = sum(p.numel() for _, p in params)
        self.entries: List[Tuple[str, torch.nn.Parameter, torch.Tensor]] = []
        if total == 0:
            return
        g = torch.Generator().manual_seed(seed)
        for n, p in params:
            k = max(1, min(p.numel(), int(round(per_module * p.numel() / total))))
            # randint (with replacement, then de-duplicated): randperm over a 1.4B-param model cost ~27 s per module
            idx = (torch.randint(0, p.numel(), (k,), generator=g).unique() if k < p.numel()
                   else torch.arange(p.numel()))
            self.entries.append((n, p, idx))

    @property
    def params(self):
        return [p for _, p, _ in self.entries]

    def live(self) -> List[torch.Tensor]:
        with torch.no_grad():
            return [p.detach().reshape(-1)[idx.to(p.device)].to("cpu", copy=True) for _, p, idx in self.entries]

    def masters(self, opt) -> List[Optional[torch.Tensor]]:
        store = getattr(opt, "_fp32_master", None) if opt is not None else None
        out = []
        with torch.no_grad():
            for _, p, idx in self.entries:
                m = store.get(id(p)) if store is not None else None
                out.append(None if m is None else m.reshape(-1)[idx.to(m.device)].to("cpu", copy=True))
        return out


class UpdateGuard:
    def __init__(self, trainable: Dict[str, torch.nn.Module], frozen: Optional[Dict[str, torch.nn.Module]] = None, *,
                 optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None, every: int = 20,
                 min_frac: float = 0.9, min_move: float = 0.02, max_idle_windows: int = 5,
                 per_module: int = 200_000, abort: bool = True, rank_checksum: bool = True, early_steps: int = 10,
                 seed: int = 20261211, max_resyncs: int = 0, move_patience: int = 1):
        self.every, self.abort = int(every), bool(abort)
        self.min_frac, self.min_move, self.max_idle = float(min_frac), float(min_move), int(max_idle_windows)
        self.rank_checksum, self.early_steps = bool(rank_checksum), int(early_steps)
        self.opts = dict(optimizers or {})
        self.tr = {k: _Sampler(m, per_module, seed + i, True) for i, (k, m) in enumerate(trainable.items()) if m is not None}
        self.fr = {k: _Sampler(m, per_module, seed + 1000 + i, False) for i, (k, m) in enumerate((frozen or {}).items())
                   if m is not None}
        for k, s in self.tr.items():
            if not s.entries:
                raise UpdateGuardError(f"[update-guard] module {k!r} was declared trainable but has NO trainable params")
        self._prev_live = {k: s.live() for k, s in self.tr.items()}
        self._prev_master = {k: s.masters(self.opts.get(k)) for k, s in self.tr.items()}
        self._prev_steps = {k: _opt_step_count(self.opts.get(k), s.params) for k, s in self.tr.items()}
        self._idle = {k: 0 for k in self.tr}
        self._frozen0 = {k: s.live() for k, s in self.fr.items()}
        self._last_step: Optional[int] = None
        self._n = 0
        # 2026-12-12 (run 1 j9290113 died at step 199 on an unattributed 2/20 checksum mismatch): name the diverged
        # module(s); with max_resyncs > 0, broadcast rank 0's live weights + fp32 masters + optimizer state for them and
        # continue (abort only after more than max_resyncs resync events). move_patience: the MAGNITUDE test fails only
        # after that many consecutive low windows (Adam's step shrinks transiently when a gradient falls below its
        # running RMS; a frozen module stays low and is still caught).
        self.max_resyncs, self.move_patience = int(max_resyncs), max(1, int(move_patience))
        self._resyncs = 0
        self._low_move = {k: 0 for k in self.tr}

    # ------------------------------------------------------------------------------------------------------------
    def _module_check(self, k, s, logs, fails, names):
        opt = self.opts.get(k)
        live, mst = s.live(), s.masters(opt)
        n_now = _opt_step_count(opt, s.params)
        n_prev = self._prev_steps.get(k)
        n_win = (n_now - n_prev) if (n_now is not None and n_prev is not None) else None
        logs[f"guard/{k}/opt_steps_in_window"] = float(n_win) if n_win is not None else -1.0
        try:
            if n_win == 0:
                self._idle[k] += 1
                if self._idle[k] >= self.max_idle:
                    fails.append(f"{k}: its optimizer took NO step in {self._idle[k]} consecutive windows")
                return
            lr0 = _opt_lr(opt)
            if lr0 is not None and lr0 == 0.0:
                fails.append(f"{k}: declared trainable but its optimizer lr is 0")
                return
            cur, prev, mags, desync = [], [], [], 0
            for j, (_, p, _) in enumerate(s.entries):
                pm = self._prev_master[k][j]
                if mst[j] is not None and pm is not None:
                    cur.append(mst[j]); prev.append(pm); mags.append(pm.abs())
                    desync += int((mst[j].to(p.dtype) != live[j]).sum())
                elif mst[j] is None:
                    cur.append(live[j].float()); prev.append(self._prev_live[k][j].float())
                    mags.append(self._prev_live[k][j].float().abs())
            if desync:
                fails.append(f"{k}: {desync} sampled bf16 weights differ from their fp32 master's rounding")
            logs[f"guard/{k}/master_desync"] = float(desync)
            if not cur:
                return
            c, q, mag = torch.cat(cur), torch.cat(prev), torch.cat(mags)
            changed, delta = (c != q), (c - q).abs()
            if not bool(changed.any()) and all(mm is None for mm in mst):
                # review r2 #3: fp32 module whose steps all had exactly-zero gradients (e.g. CARN with every pair
                # rejected, zero-anchor backward): Adam with beta1=0, wd=0 moves nothing. Treat as idle, not a failure
                # (still fails after max_idle_windows consecutive idle windows).
                self._idle[k] += 1
                logs[f"guard/{k}/zero_movement_window"] = 1.0
                if self._idle[k] >= self.max_idle:
                    fails.append(f"{k}: no weight moved in {self._idle[k]} consecutive windows "
                                 f"(optimizer steps happen but gradients are all zero, or lr is 0)")
                return
            self._idle[k] = 0          # the module moved in this window
            for b, (lo, hi) in enumerate(zip(BUCKETS[:-1], BUCKETS[1:])):
                m = (mag >= lo) & (mag < hi)
                n = int(m.sum())
                if n == 0:
                    continue
                frac = float(changed[m].float().mean())
                logs[f"guard/{k}/changed_frac_{names[b]}"] = frac
                if n >= 64 and frac < self.min_frac:
                    fails.append(f"{k}: only {100 * frac:.1f}% of sampled weights with |w| in [{lo:g},{hi:g}) changed "
                                 f"(n={n}, need >= {100 * self.min_frac:.0f}%)")
            lr = _opt_lr(opt)
            med = float(delta.median())
            logs[f"guard/{k}/median_abs_delta"] = med
            if lr and n_win:
                # review r2 #2: noise-driven Adam steps add like a random walk (~lr*sqrt(n)), drift like lr*n. Normalise
                # by lr*sqrt(n): a healthy run gives ~0.1-1+; weight decay alone on zero grads gives ~1e-3 or less.
                ratio = med / (lr * float(n_win) ** 0.5)
                logs[f"guard/{k}/move_over_lr_sqrtsteps"] = ratio
                self._low_move[k] = (self._low_move[k] + 1) if ratio < self.min_move else 0
                if ratio < self.min_move and self._low_move[k] < self.move_patience:
                    logging.warning("[update-guard] %s: low movement %.4f x lr*sqrt(steps) (< %g), window %d/%d "
                                    "before failing", k, ratio, self.min_move, self._low_move[k], self.move_patience)
                elif ratio < self.min_move:
                    fails.append(f"{self._low_move[k]} consecutive windows: " + f"{k}: median |delta w| = {med:.3e} over {n_win} optimizer steps at lr {lr:g} "
                                 f"(= {ratio:.4f} x lr*sqrt(steps), need >= {self.min_move}); weights are barely moving")
        finally:
            self._prev_live[k], self._prev_master[k], self._prev_steps[k] = live, mst, n_now

    def _rank_checksum(self, logs, fails):
        if not (self.rank_checksum and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        sums, order = [], sorted(self.tr) + sorted(self.fr)
        for k in order:
            s = self.tr.get(k) or self.fr.get(k)
            v = torch.cat([x.double() for x in s.live()])
            sums += [float(v.sum()), float((v * torch.arange(1, v.numel() + 1, dtype=torch.float64)).sum())]
        dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        t = torch.tensor(sums, dtype=torch.float64, device=dev)
        lo, hi = t.clone(), t.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN); dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        bad = int((lo != hi).sum())
        logs["guard/rank_checksum_mismatch"] = float(bad)
        if bad:
            mism = (lo != hi).nonzero().flatten().tolist()
            mods = sorted({order[i // 2] for i in mism})
            detail = "; ".join(f"{order[i // 2]}[{'sum' if i % 2 == 0 else 'wsum'}] min={float(lo[i]):.10g} "
                               f"max={float(hi[i]):.10g} mine={float(t[i]):.10g}" for i in mism)
            logging.error("[update-guard] rank %d: DIVERGED modules %s :: %s", dist.get_rank(), mods, detail)
            for k in mods:
                logs[f"guard/{k}/rank_diverged"] = 1.0
            if self._resyncs < self.max_resyncs:
                self._resyncs += 1
                self._resync(mods)
                logs["guard/resyncs"] = float(self._resyncs)
                logging.error("[update-guard] resync %d/%d: broadcast rank 0's weights+masters+optimizer state for %s",
                              self._resyncs, self.max_resyncs, mods)
                return
            fails.append(f"modules {mods}: " + f"data-parallel ranks DIVERGED: {bad}/{t.numel()} weight checksums differ across ranks "
                         f"(gradient all-reduce not working?)")

    @torch.no_grad()
    def _resync(self, mods):
        """Broadcast rank 0's live params, fp32 masters and optimizer state for the named modules (all ranks call this
        with the same list, in the same order -> matched collectives)."""
        dev = (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available()
               else torch.device("cpu"))
        def _bc(x):
            if not torch.is_tensor(x):
                return
            y = x.detach().to(dev, copy=True) if x.device != dev else x.detach()
            dist.broadcast(y, src=0)
            if y is not x:
                x.copy_(y.to(x.device))
        for k in mods:
            s = self.tr.get(k) or self.fr.get(k)
            opt = self.opts.get(k)
            store = getattr(opt, "_fp32_master", None) if opt is not None else None
            for _, p, _ in s.entries:
                _bc(p.data)
                if store is not None and id(p) in store:
                    _bc(store[id(p)])
                st = opt.state.get(p) if opt is not None else None
                if st:
                    for key in sorted(st):
                        _bc(st[key])
        dist.barrier()

    def _finish(self, step, logs, fails):
        nfail = len(fails)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            t = torch.tensor([float(nfail)], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)          # every rank learns that some rank failed
            nfail_any = int(t.item())
        else:
            nfail_any = nfail
        logs["guard/failures"] = float(nfail_any)
        if nfail_any:
            msg = ("[update-guard] FAILED at step %d:\n  " % int(step) + "\n  ".join(fails)) if fails else \
                  "[update-guard] FAILED at step %d on another rank (see that rank's log)" % int(step)
            logging.error(msg)
            if self.abort:
                raise UpdateGuardError(msg)
        return logs

    def maybe_check(self, step: int) -> Dict[str, float]:
        """Call ONCE per trainer step on EVERY rank (collectives inside) after all optimizers stepped."""
        if self._last_step is not None and int(step) == self._last_step:
            return {}
        self._last_step = int(step)
        self._n += 1
        window = (self._n % self.every == 0)
        early = self._n <= self.early_steps
        if not (window or early):
            return {}
        logs, fails, names = {}, [], _bucket_names()
        if window:
            for k, s in self.tr.items():
                self._module_check(k, s, logs, fails, names)
            for k, s in self.fr.items():
                moved = sum(int((c != q).sum()) for c, q in zip(s.live(), self._frozen0[k]))
                logs[f"guard/{k}/frozen_moved"] = float(moved)
                if moved:
                    fails.append(f"{k}: declared FROZEN but {moved} sampled weights changed")
        self._rank_checksum(logs, fails)
        return self._finish(step, logs, fails)
