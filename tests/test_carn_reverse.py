"""CPU tests for model/carn_reverse.py ReverseNoiserMS (small widths, fast)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model.carn_reverse import ReverseNoiserMS  # noqa: E402

HID = 32


def _net(hidden=HID, **kw):
    torch.manual_seed(0)
    return ReverseNoiserMS(latent_channels=16, hidden_dim=hidden, num_blocks=4, max_carn_step=16, levels=3, **kw)


def _perturb_zero_init(net, std=0.05):
    with torch.no_grad():
        for p in (net.out_proj.weight, net.out_proj.bias, net.stats_mlp[-1].weight, net.stats_mlp[-1].bias):
            p.normal_(0.0, std)


def test_identity_at_init():
    net = _net()
    x = torch.randn(2, 3, 16, 15, 26)
    step = torch.tensor([0, 7])
    with torch.no_grad():
        y = net(x, step, residual=True)
        d = net(x, step, residual=False)
    assert torch.equal(y, x)
    assert torch.count_nonzero(d) == 0


@pytest.mark.parametrize("shape", [(2, 3, 16, 60, 104), (1, 3, 16, 15, 26), (1, 2, 16, 7, 9)])
def test_shapes(shape):
    net = _net()
    _perturb_zero_init(net)
    x = torch.randn(*shape)
    with torch.no_grad():
        y = net(x, torch.full((shape[0],), 3, dtype=torch.long))
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_shape_validation():
    net = _net()
    with pytest.raises(ValueError):
        net(torch.randn(2, 16, 15, 26), torch.tensor([0, 0]))
    with pytest.raises(ValueError):
        net(torch.randn(2, 3, 16, 15, 26), torch.tensor([0]))


def test_gradients_reach_all_params():
    net = _net()
    _perturb_zero_init(net)
    x = torch.randn(2, 3, 16, 15, 26)
    target = torch.randn_like(x)
    loss = (net(x, torch.tensor([1, 4])) - target).square().mean()
    loss.backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing


def test_global_path_fits_per_channel_affine():
    """Only the stats path is trained (U-Net frozen at its zero output): target = a*x + b per channel."""
    torch.manual_seed(1)
    net = _net(hidden=64)
    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith("stats_mlp"))
    a = (0.5 + torch.rand(16)).view(1, 1, 16, 1, 1)
    b = (torch.rand(16) - 0.5).view(1, 1, 16, 1, 1)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=3e-3)
    g = torch.Generator().manual_seed(2)

    def batch():
        # Random per-(sample, frame, channel) level and contrast so the fit must generalise.
        off = torch.randn(4, 2, 16, 1, 1, generator=g) * 0.5
        sc = torch.exp(torch.randn(4, 2, 16, 1, 1, generator=g) * 0.3)
        x = off + sc * torch.randn(4, 2, 16, 8, 12, generator=g)
        return x, a * x + b

    step = torch.zeros(4, dtype=torch.long)
    x0, t0 = batch()
    with torch.no_grad():
        loss0 = (net(x0, step) - t0).square().mean().item()
    for _ in range(400):
        x, t = batch()
        loss = (net(x, step) - t).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss1 = (net(x0, step) - t0).square().mean().item()
    print(f"affine fit: loss {loss0:.4e} -> {loss1:.4e} (x{loss0 / loss1:.0f})")
    assert loss1 < loss0 / 100.0


def test_carn_step_conditioning_changes_output():
    net = _net()
    _perturb_zero_init(net)
    x = torch.randn(1, 3, 16, 15, 26)
    with torch.no_grad():
        y0 = net(x, torch.tensor([0]), residual=False)
        y5 = net(x, torch.tensor([5]), residual=False)
        y5b = net(x, torch.tensor([5]), residual=False)
    assert torch.equal(y5, y5b)
    assert (y0 - y5).abs().max() > 1e-4
