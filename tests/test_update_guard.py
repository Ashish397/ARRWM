"""Tests for utils/update_guard.py: it must catch the Dec-11 bug (bf16 + tiny lr -> frozen large weights)."""
import pytest
import torch

from utils.master_weights import install_fp32_master
from utils.update_guard import UpdateGuard, UpdateGuardError


def _net(dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Linear(256, 256))
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.03)          # most |w| >= 1e-2, like the real DiT
    return m.to(dtype)


def _train(m, opt, guard, steps):
    x = torch.randn(64, 256, dtype=next(m.parameters()).dtype)
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        m(x).float().pow(2).mean().backward()
        opt.step()
        guard.maybe_check(s)


def test_guard_catches_bf16_rounding_bug():
    m = _net()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0)
    g = UpdateGuard({"student": m}, optimizers={"student": opt}, every=5)
    with pytest.raises(UpdateGuardError, match="student"):
        _train(m, opt, g, 20)


def test_guard_passes_with_fp32_masters():
    m = _net()
    opt = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0))
    g = UpdateGuard({"student": m}, optimizers={"student": opt}, every=5)
    _train(m, opt, g, 40)        # masters move every step even though the bf16 view flips only at rounding midpoints


def test_guard_catches_frozen_module_moving():
    tr, fr = _net(seed=1), _net(seed=2)
    opt = torch.optim.AdamW(list(tr.parameters()) + list(fr.parameters()), lr=1e-2)
    g = UpdateGuard({"student": tr}, frozen={"teacher": fr}, every=2)
    with pytest.raises(UpdateGuardError, match="teacher"):
        x = torch.randn(8, 256, dtype=torch.bfloat16)
        for s in range(4):
            opt.zero_grad()
            (tr(x).float().pow(2).mean() + fr(x).float().pow(2).mean()).backward()
            opt.step(); g.maybe_check(s)


def test_guard_rejects_module_without_trainable_params():
    m = _net()
    for p in m.parameters():
        p.requires_grad_(False)
    with pytest.raises(UpdateGuardError, match="NO trainable"):
        UpdateGuard({"student": m})


def test_guard_counts_distinct_steps_only():
    m = _net(torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    g = UpdateGuard({"student": m}, optimizers={"student": opt}, every=3, early_steps=0)
    x = torch.randn(8, 256)
    for _ in range(5):                      # same step number repeated (e.g. several fake updates per gen step)
        opt.zero_grad(); m(x).pow(2).mean().backward(); opt.step()
        assert g.maybe_check(7) == {}


def test_inplace_write_is_caught_at_the_next_step():
    m = _net()
    opt = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=1e-5))
    x = torch.randn(8, 256, dtype=torch.bfloat16)
    opt.zero_grad(); m(x).float().pow(2).mean().backward(); opt.step()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.5)                     # e.g. a late checkpoint load / EMA copy into the live model
    opt.zero_grad(); m(x).float().pow(2).mean().backward()
    w_before = [p.detach().clone() for p in m.parameters()]
    with pytest.raises(RuntimeError, match="no longer equal their fp32 master"):
        opt.step()
    for p, w in zip(m.parameters(), w_before):      # nothing was half-applied
        assert torch.equal(p.detach(), w) and p.dtype == torch.bfloat16


def test_fp32_module_without_master_passes_and_frozen_lr0_fails():
    m = _net(torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    _train(m, opt, UpdateGuard({"carn": m}, every=4), 8)
    m2 = _net(torch.float32)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=0.0)      # "trainable" but lr 0 -> must fail
    with pytest.raises(UpdateGuardError, match="lr is 0"):
        _train(m2, opt2, UpdateGuard({"carn": m2}, optimizers={"carn": opt2}, every=4), 8)
    m3 = _net(torch.float32)                                 # unknown optimizer + no movement -> idle limit fails
    opt3 = torch.optim.AdamW(m3.parameters(), lr=0.0)
    with pytest.raises(UpdateGuardError, match="no weight moved"):
        _train(m3, opt3, UpdateGuard({"carn": m3}, every=2, max_idle_windows=3, early_steps=0), 8)


def test_weight_decay_alone_is_caught_by_magnitude_test():
    """Review M1: zero gradients + weight decay move every master a tiny bit -> change test passes, magnitude fails."""
    m = _net()
    opt = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=1e-5, weight_decay=0.01))
    g = UpdateGuard({"student": m}, optimizers={"student": opt}, every=4, early_steps=0)
    with pytest.raises(UpdateGuardError, match="barely moving"):
        for s in range(8):
            opt.zero_grad()
            for p in m.parameters():
                p.grad = torch.zeros_like(p)
            opt.step(); g.maybe_check(s)


def test_idle_module_is_skipped_then_fails():
    """Review M2: a module whose optimizer legitimately does not step is skipped, but not forever."""
    m = _net(torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randn(8, 256)
    opt.zero_grad(); m(x).pow(2).mean().backward(); opt.step()          # one step so state exists
    g = UpdateGuard({"gan": m}, optimizers={"gan": opt}, every=2, max_idle_windows=3, early_steps=0)
    for s in range(4):                                                  # 2 idle windows: fine
        assert g.maybe_check(s).get("guard/failures", 0.0) == 0.0
    with pytest.raises(UpdateGuardError, match="NO step"):
        for s in range(4, 8):
            g.maybe_check(s)


def test_zero_gradient_steps_are_idle_not_failures():
    """review r2 #3: an fp32 module stepping on all-zero grads (beta1=0, wd=0) moves nothing -> idle, then fails."""
    m = _net(torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.0, 0.999), weight_decay=0.0)
    x = torch.randn(8, 256)
    opt.zero_grad(); m(x).pow(2).mean().backward(); opt.step()
    g = UpdateGuard({"carn": m}, optimizers={"carn": opt}, every=2, max_idle_windows=3, early_steps=0)
    def zstep():
        opt.zero_grad()
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
    for s in range(4):
        zstep(); assert g.maybe_check(s).get("guard/failures", 0.0) == 0.0
    with pytest.raises(UpdateGuardError, match="no weight moved"):
        for s in range(4, 8):
            zstep(); g.maybe_check(s)


def test_falling_gradient_scale_does_not_false_abort():
    """review r2 #2: gradients shrinking 10x over training must not trip the magnitude test."""
    torch.manual_seed(0)
    m = _net()
    opt = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.0, 0.999), weight_decay=0.01))
    g = UpdateGuard({"fake": m}, optimizers={"fake": opt}, every=20, early_steps=0)
    for s in range(100):
        scale = 10.0 ** (-s / 100.0) if s < 60 else 0.1       # falls 10x, then a sudden extra drop
        opt.zero_grad()
        for p in m.parameters():
            p.grad = (torch.randn_like(p, dtype=torch.float32) * scale * 1e-3).to(p.dtype)
        opt.step(); g.maybe_check(s)


def _rank_worker(rank, world, port, diverge, out):
    import os
    import torch.distributed as dist
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    m = torch.nn.Linear(64, 64)
    if diverge and rank == 1:
        with torch.no_grad():
            m.weight[0, 0] += 1e-3
    g = UpdateGuard({"student": m}, every=100, early_steps=10, abort=False)
    logs = g.maybe_check(0)
    torch.save(logs, os.path.join(out, f"r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.parametrize("diverge", [False, True])
def test_rank_divergence_is_detected(diverge):
    import os, tempfile
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_rank_worker, args=(2, 29500 + int(diverge), diverge, d), nprocs=2, join=True)
        logs = [torch.load(os.path.join(d, f"r{k}.pt")) for k in range(2)]
    for lg in logs:                                       # BOTH ranks see the failure
        assert (lg["guard/failures"] > 0) == diverge
        assert (lg["guard/rank_checksum_mismatch"] > 0) == diverge
