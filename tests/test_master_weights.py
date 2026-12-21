"""Tests for utils/master_weights.py (fp32 master weights over bf16 params)."""
import copy

import pytest
import torch

from utils.master_weights import install_fp32_master


def _params(seed=0, n=3, shape=(64, 64), scale=0.01):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter((torch.randn(shape, generator=g) * scale).to(torch.bfloat16)) for _ in range(n)]


def _run(params, opt, steps, grad=1.0):
    for _ in range(steps):
        for p in params:
            p.grad = torch.full_like(p, grad)
        opt.step()
        opt.zero_grad(set_to_none=True)


def test_plain_bf16_adam_loses_small_updates():
    """The bug: |w| ~ 0.01, lr 1e-5 -> bf16 round-to-nearest discards the update."""
    p = [torch.nn.Parameter(torch.full((256,), 0.01, dtype=torch.bfloat16))]
    w0 = p[0].detach().clone()
    _run(p, torch.optim.AdamW(p, lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0), 100)
    assert torch.equal(p[0].detach(), w0)


def test_master_accumulates_small_updates():
    p = [torch.nn.Parameter(torch.full((256,), 0.01, dtype=torch.bfloat16))]
    opt = install_fp32_master(torch.optim.AdamW(p, lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0))
    _run(p, opt, 100)
    master = opt._fp32_master[id(p[0])]
    # constant positive grad -> Adam step ~ lr each step -> fp32 master moved by ~100 * 1e-5
    assert torch.allclose(master, torch.full_like(master, 0.01 - 100 * 1e-5), atol=2e-5)
    assert torch.equal(p[0].detach(), master.to(torch.bfloat16))     # bf16 weight = rounding of the true weight
    assert not torch.equal(p[0].detach(), torch.full((256,), 0.01, dtype=torch.bfloat16))
    assert p[0].dtype == torch.bfloat16 and p[0].grad is None


def test_chunking_matches_single_chunk():
    pa, pb = _params(1), _params(1)
    oa = install_fp32_master(torch.optim.AdamW(pa, lr=1e-3), chunk_numel=10 ** 9)
    ob = install_fp32_master(torch.optim.AdamW(pb, lr=1e-3), chunk_numel=100)   # one tensor per chunk
    for _ in range(5):
        for x, y in zip(pa, pb):
            gg = torch.randn_like(x, dtype=torch.float32).to(torch.bfloat16)
            x.grad, y.grad = gg.clone(), gg.clone()
        oa.step(); ob.step(); oa.zero_grad(); ob.zero_grad()
    for x, y in zip(pa, pb):
        assert torch.equal(oa._fp32_master[id(x)], ob._fp32_master[id(y)])


def test_param_groups_still_expose_model_params_for_clipping():
    p = _params(2)
    opt = install_fp32_master(torch.optim.AdamW(p, lr=1e-3))
    for x in p:
        x.grad = torch.ones_like(x)
    grads = [x for x in opt.param_groups[0]["params"] if x.grad is not None]     # the trainer's clip idiom
    assert len(grads) == 3 and all(x.dtype == torch.bfloat16 for x in grads)
    torch.nn.utils.clip_grad_norm_(grads, 1.0)
    opt.step()
    assert all(x.grad is not None and x.grad.dtype == torch.bfloat16 for x in p)   # grads restored untouched


def test_state_dict_roundtrip_restores_masters():
    p = _params(3)
    opt = install_fp32_master(torch.optim.AdamW(p, lr=1e-4))
    _run(p, opt, 7, grad=0.3)
    sd = copy.deepcopy(opt.state_dict())
    assert "fp32_master" in sd and len(sd["fp32_master"]) == 3
    q = [torch.nn.Parameter(x.detach().clone()) for x in p]
    opt2 = install_fp32_master(torch.optim.AdamW(q, lr=1e-4))
    opt2.load_state_dict(sd)
    for x, y in zip(p, q):
        assert torch.equal(opt._fp32_master[id(x)], opt2._fp32_master[id(y)])
    _run(p, opt, 3, grad=0.3); _run(q, opt2, 3, grad=0.3)
    for x, y in zip(p, q):
        assert torch.equal(x.detach(), y.detach())


def test_mismatched_master_is_rederived():
    p = _params(4)
    opt = install_fp32_master(torch.optim.AdamW(p, lr=1e-4))
    _run(p, opt, 2)
    sd = copy.deepcopy(opt.state_dict())
    q = [torch.nn.Parameter((x.detach().float() + 1.0).to(torch.bfloat16)) for x in p]   # different live weights
    opt2 = install_fp32_master(torch.optim.AdamW(q, lr=1e-4))
    opt2.load_state_dict(sd)
    assert all(torch.equal(opt2._fp32_master[id(y)], y.detach().float()) for y in q)   # refused -> derived from q
    _run(q, opt2, 1)
    for y in q:
        assert torch.equal(opt2._fp32_master[id(y)].to(torch.bfloat16), y.detach())


def test_legacy_checkpoint_without_master_loads():
    p = _params(5)
    base = torch.optim.AdamW(p, lr=1e-4)
    _run(p, base, 2)
    legacy = copy.deepcopy(base.state_dict())               # no fp32_master key
    opt = install_fp32_master(torch.optim.AdamW(p, lr=1e-4))
    opt.load_state_dict(legacy)
    _run(p, opt, 1)
    assert len(opt._fp32_master) == 3


def test_masters_created_lazily_after_late_weight_load():
    p = _params(6)
    opt = install_fp32_master(torch.optim.AdamW(p, lr=1e-4))
    with torch.no_grad():                                   # e.g. a checkpoint load AFTER the optimizer was built
        for x in p:
            x.copy_(torch.full_like(x, 0.05))
    _run(p, opt, 1, grad=0.0)
    for x in p:
        assert torch.allclose(opt._fp32_master[id(x)], torch.full(x.shape, 0.05), atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes 8-bit AdamW needs CUDA")
def test_bnb_adamw8bit_with_master_moves_large_weights():
    bnb = pytest.importorskip("bitsandbytes")
    dev = "cuda"
    w = torch.nn.Parameter(torch.full((4096,), 0.02, dtype=torch.bfloat16, device=dev))
    v = torch.nn.Parameter(torch.full((4096,), 0.02, dtype=torch.bfloat16, device=dev))
    o_plain = bnb.optim.AdamW8bit([w], lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0)
    o_mast = install_fp32_master(bnb.optim.AdamW8bit([v], lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0))
    for _ in range(200):
        w.grad = torch.full_like(w, 1.0); v.grad = torch.full_like(v, 1.0)
        o_plain.step(); o_mast.step(); o_plain.zero_grad(); o_mast.zero_grad()
    frac_plain = (w.detach() != 0.02).float().mean().item()
    frac_mast = (v.detach() != torch.tensor(0.02, dtype=torch.bfloat16)).float().mean().item()
    assert frac_plain < 0.01, frac_plain       # the bug reproduced with the real 8-bit kernel
    assert frac_mast > 0.99, frac_mast         # fixed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("offload", ["none", "cpu"])
def test_cuda_offload_matches_device_masters(offload):
    torch.manual_seed(0)
    base = [torch.nn.Parameter((torch.randn(300, 300, device="cuda") * 0.02).to(torch.bfloat16)) for _ in range(4)]
    ref = [torch.nn.Parameter(x.detach().clone()) for x in base]
    o_ref = install_fp32_master(torch.optim.AdamW(ref, lr=1e-5), chunk_numel=200_000)
    o_new = install_fp32_master(torch.optim.AdamW(base, lr=1e-5), chunk_numel=200_000, offload=offload)
    for _ in range(20):
        for a, b in zip(ref, base):
            g = torch.randn_like(a, dtype=torch.float32).to(torch.bfloat16)
            a.grad, b.grad = g.clone(), g.clone()
        o_ref.step(); o_new.step(); o_ref.zero_grad(); o_new.zero_grad()
    for a, b in zip(ref, base):
        assert torch.equal(a.detach(), b.detach())
        assert torch.equal(o_ref._fp32_master[id(a)].cpu(), o_new._fp32_master[id(b)].cpu())
    if offload == "cpu":
        assert all(m.device.type == "cpu" for m in o_new._fp32_master.values())
        sd = o_new.state_dict()
        q = [torch.nn.Parameter(x.detach().clone()) for x in base]
        o_q = install_fp32_master(torch.optim.AdamW(q, lr=1e-5), chunk_numel=200_000, offload="cpu")
        o_q.load_state_dict(sd)
        assert all(m.device.type == "cpu" for m in o_q._fp32_master.values())


# ---------------------------------------------------------------------------------------------------------------------
# v2 (expert review 2026-12-11): the master swap must NOT disconnect DDP's gradient all-reduce. Real multi-process DDP.
# ---------------------------------------------------------------------------------------------------------------------
import os
import tempfile

import torch.distributed as dist
import torch.multiprocessing as mp


def _ddp_worker(rank, world, port, outdir, use_master, do_load):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 64)).to(torch.bfloat16)
    ddp = torch.nn.parallel.DistributedDataParallel(net)
    calls = []

    def hook(state, bucket):
        calls.append(1)
        fut = dist.all_reduce(bucket.buffer(), async_op=True).get_future()
        return fut.then(lambda f: f.value()[0] / world)
    ddp.register_comm_hook(None, hook)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
    if use_master:
        opt = install_fp32_master(opt, chunk_numel=3000)            # several chunks
    per_backward, grads = [], []
    g = torch.Generator().manual_seed(100 + rank)                   # DIFFERENT data per rank
    for it in range(4):
        x = torch.randn(8, 64, generator=g).to(torch.bfloat16)
        opt.zero_grad(set_to_none=True)
        n0 = len(calls)
        ddp(x).float().pow(2).mean().backward()
        per_backward.append(len(calls) - n0)
        grads.append(torch.cat([p.grad.float().flatten() for p in net.parameters()]))
        opt.step()
        if do_load and it == 1:                                     # resume round-trip mid-run
            sd = opt.state_dict()
            opt.load_state_dict(sd)
    torch.save({"per_backward": per_backward, "grads": grads,
                "weights": torch.cat([p.detach().float().flatten() for p in net.parameters()])},
               os.path.join(outdir, f"r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.parametrize("do_load", [False, True])
def test_ddp_allreduce_survives_master_swap(do_load):
    world = 2
    with tempfile.TemporaryDirectory() as d:
        port = 29400 + (7 if do_load else 3)
        mp.spawn(_ddp_worker, args=(world, port, d, True, do_load), nprocs=world, join=True)
        r = [torch.load(os.path.join(d, f"r{k}.pt")) for k in range(world)]
    for k in range(world):
        assert all(n >= 1 for n in r[k]["per_backward"]), r[k]["per_backward"]      # all-reduce fired EVERY backward
    for it in range(4):
        assert torch.equal(r[0]["grads"][it], r[1]["grads"][it]), f"ranks' grads differ at iter {it}"
    assert torch.equal(r[0]["weights"], r[1]["weights"])                            # ranks stay in sync
