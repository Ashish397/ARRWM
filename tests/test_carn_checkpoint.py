"""Activation checkpointing in CARN F (ForwardNoiser) and G (ReverseNoiserMS) must be exact and save memory."""
import copy

import pytest
import torch

from model.forward_noiser import ForwardNoiser
from model.carn_reverse import ReverseNoiserMS


def _set_ckpt(m, on):
    for mod in m.modules():
        if hasattr(mod, "blocks"):
            mod.grad_checkpoint = on


def _grads(m, x, step):
    m.zero_grad(set_to_none=True)
    y = m(x, step)
    (y.float() ** 2).mean().backward()
    return y.detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("Net", [ForwardNoiser, ReverseNoiserMS])
def test_checkpoint_is_exact_cpu(Net):
    torch.manual_seed(0)
    a = Net(latent_channels=16, hidden_dim=32, num_blocks=4)
    for p in a.parameters():                      # non-zero init everywhere so every grad is exercised
        p.data.add_(torch.randn_like(p) * 0.01)
    b = copy.deepcopy(a)
    _set_ckpt(b, True)
    x = torch.randn(2, 3, 16, 16, 24, requires_grad=False)
    step = torch.tensor([1.0, 2.0])
    ya, ga = _grads(a, x, step)
    yb, gb = _grads(b, x, step)
    assert torch.equal(ya, yb)
    assert ga.keys() == gb.keys() and len(ga) > 0
    for k in ga:
        assert torch.allclose(ga[k], gb[k], atol=1e-6, rtol=1e-5), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="memory check needs CUDA")
def test_checkpoint_saves_memory_cuda():
    torch.manual_seed(0)
    a = ReverseNoiserMS(latent_channels=16, hidden_dim=512, num_blocks=4).cuda()
    x = torch.randn(4, 3, 16, 60, 104, device="cuda")
    step = torch.ones(4, device="cuda")
    peaks = {}
    for on in (False, True):
        _set_ckpt(a, on)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = a(x, step)
        (y.float() ** 2).mean().backward()
        torch.cuda.synchronize()
        peaks[on] = (torch.cuda.max_memory_allocated() - base) / 1e9
        a.zero_grad(set_to_none=True); del y
    assert peaks[True] < 0.6 * peaks[False], peaks
