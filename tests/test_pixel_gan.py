"""CPU tests for model/pixel_gan.py (mock frozen feature extractor; tiny shapes)."""
from __future__ import annotations

import inspect
import os

import pytest
import torch
import torch.nn as nn

import model.pixel_gan as pg
from model.pixel_gan import PixelGAN

B, FR, H, W = 2, 3, 64, 96
CROP = (32, 48)


class MockTrunk(nn.Module):
    """Two taps (stride 1 and 2), like relu1_2 / relu2_2, random but fixed."""

    tap_channels = [4, 8]

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.c1 = nn.Conv2d(3, 4, 3, padding=1)
        self.c2 = nn.Conv2d(4, 8, 3, padding=1)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)

    def forward(self, x):
        a = torch.relu(self.c1(x))
        b = torch.relu(self.c2(nn.functional.max_pool2d(a, 2)))
        return [a, b]


def make_gan(**kw):
    torch.manual_seed(0)
    args = dict(scales=3, crop_hw=CROP, crops_per_image=2, frames_per_clip=2, gamma=1.0,
                feature_extractor=MockTrunk())
    args.update(kw)
    return PixelGAN(**args)


def clips(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, FR, 3, H, W, generator=g) * 2 - 1


def test_shapes_and_finite():
    gan = make_gan()
    real, fake = clips(1), clips(2)
    rc, fc = gan.sample_crops(real, fake, torch.Generator().manual_seed(3))
    n = B * 2 * 2  # clips * frames_per_clip * crops_per_image
    assert rc.shape == fc.shape == (n, 3, *CROP)
    assert gan.logits(rc).shape == (n,)
    dl, dlogs = gan.d_loss(rc, fc)
    gl, glogs = gan.g_loss(rc, fc)
    assert dl.dim() == 0 and gl.dim() == 0
    assert torch.isfinite(dl) and torch.isfinite(gl)
    for k in ("d_real", "d_fake", "d_loss", "r1", "r2"):
        assert k in dlogs and torch.isfinite(torch.tensor(dlogs[k]))
    assert dlogs["r1"] > 0 and dlogs["r2"] > 0
    assert "g_loss" in glogs
    # frozen extractor, trainable head only
    assert all(not p.requires_grad for p in gan.features.parameters())
    assert {id(p) for p in gan.parameters() if p.requires_grad} == {id(p) for p in gan.head_parameters()}
    gan.train()
    assert not gan.features.training


def test_r1_equals_r2_when_real_equals_fake():
    gan = make_gan()
    x = clips(1)
    rc, fc = gan.sample_crops(x, x.clone(), torch.Generator().manual_seed(3))
    _, logs = gan.d_loss(rc, fc)
    assert logs["r1"] == pytest.approx(logs["r2"], rel=1e-6)
    assert logs["d_real"] == pytest.approx(logs["d_fake"], rel=1e-6)


def test_gradient_routing():
    gan = make_gan()
    real = clips(1).requires_grad_(True)
    fake = clips(2).requires_grad_(True)
    rc, fc = gan.sample_crops(real, fake, torch.Generator().manual_seed(3))

    # G pass: grad reaches fake pixels (through the crop stack), not D, not real
    gl, _ = gan.g_loss(rc, fc)
    gl.backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    assert real.grad is None
    assert all(p.grad is None for p in gan.head_parameters())
    assert all(p.grad is None for p in gan.features.parameters())

    # D pass: grad reaches D's head, never the generator-side inputs
    fake.grad = None
    rc, fc = gan.sample_crops(real, fake, torch.Generator().manual_seed(3))
    dl, _ = gan.d_loss(rc, fc)
    dl.backward()
    grads = [p.grad for p in gan.head_parameters()]
    assert all(g is not None for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    assert fake.grad is None and real.grad is None
    assert all(p.grad is None for p in gan.features.parameters())


def test_r1_r2_are_exact_input_gradients():
    gan = make_gan(gamma=2.0)
    rc, fc = gan.sample_crops(clips(1), clips(2), torch.Generator().manual_seed(3))
    _, logs = gan.d_loss(rc, fc)
    for crops, key in ((rc, "r1"), (fc, "r2")):
        x = crops.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(gan.logits(x).sum(), x)
        want = 0.5 * 2.0 * g.pow(2).flatten(1).sum(1).mean()   # R3GAN: summed over C,H,W, no resolution division
        assert logs[key] == pytest.approx(want.item(), rel=1e-5)


def test_shared_crop_locations():
    gan = make_gan()
    real, fake = clips(1), clips(2)
    rc, fc = gan.sample_crops(real, fake, torch.Generator().manual_seed(7))
    plan = gan.crop_plan(B, FR, H, W, torch.Generator().manual_seed(7))
    assert len(plan) == rc.shape[0]
    assert gan.frame_indices(FR) == [0, 2]  # evenly spaced, first and last
    h, w = CROP
    for i, (b, f, y, x) in enumerate(plan):
        assert torch.equal(rc[i], real[b, f, :, y:y + h, x:x + w])
        assert torch.equal(fc[i], fake[b, f, :, y:y + h, x:x + w])
    # locations actually vary across crops
    assert len({(y, x) for _, _, y, x in plan}) > 1


def test_no_augmentation_path():
    gan = make_gan()
    real, fake = clips(1), clips(2)
    # same generator seed -> identical crops; crops are raw slices (checked above)
    a = gan.sample_crops(real, fake, torch.Generator().manual_seed(5))
    b = gan.sample_crops(real, fake, torch.Generator().manual_seed(5))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    # D is a deterministic function of its input: no stochastic transform
    torch.manual_seed(123)
    l1 = gan.logits(a[0])
    torch.manual_seed(456)
    l2 = gan.logits(a[0])
    assert torch.equal(l1, l2)
    # no augmentation code anywhere in the module
    src = inspect.getsource(pg).lower()
    code = src.split('"""', 2)[2]  # skip module docstring
    for tok in ("flip(", "roll(", "rot90", "jitter", "randn", "rand(", "interpolate", "augment", "translate"):
        assert tok not in code, tok
    assert not any("aug" in n.lower() for n in dir(gan))


def test_dcstd_hides_exposure_and_contrast():
    gan = make_gan()
    rc, _ = gan.sample_crops(clips(1), clips(2), torch.Generator().manual_seed(3))
    shifted = (rc * 0.5 + 0.2)  # global contrast + exposure change, still inside [-1, 1]
    assert torch.allclose(gan.logits(rc), gan.logits(shifted), atol=1e-4)


_VGG = os.path.expanduser("~/.cache/torch/hub/checkpoints/vgg16-397923af.pth")


@pytest.mark.skipif(not os.path.isfile(_VGG), reason="local VGG16 checkpoint not present")
def test_real_vgg_smoke():
    gan = PixelGAN(crop_hw=CROP, crops_per_image=1, frames_per_clip=2)
    assert gan.features.tap_names == ["relu1_2", "relu2_2"]
    assert len(gan.head.stat.tap_channels) == 6  # 2 taps x 3 scales
    rc, fc = gan.sample_crops(clips(1), clips(2), torch.Generator().manual_seed(0))
    dl, logs = gan.d_loss(rc, fc)
    assert torch.isfinite(dl) and logs["r1"] > 0


def test_crop_equal_to_whole_region():
    """2026-12-10: D scores the whole decoded region (crop size == frame size, one crop per image)."""
    gan = make_gan()
    gan.crop_hw = (H, W)
    gan.crops_per_image = 1
    rc, fc = gan.sample_crops(clips(1), clips(2), torch.Generator().manual_seed(5))
    assert tuple(rc.shape[-2:]) == (H, W) and tuple(fc.shape[-2:]) == (H, W)
    dl, logs = gan.d_loss(rc, fc)
    assert torch.isfinite(dl) and logs["r1"] > 0


# ---- 2026-12-11: bigger D (wider stat head + spatial patch head) and multi-step D over frame groups ----
def test_patch_head_shapes_grads_and_capacity():
    small = make_gan()
    big = make_gan(stat_proj=32, stat_hidden=256, patch_taps=("relu1_2", "relu2_2"), patch_dim=16)
    n_small = sum(p.numel() for p in small.head_parameters())
    n_big = sum(p.numel() for p in big.head_parameters())
    assert n_big > n_small and len(big.head.patch) == 2
    rc, fc = big.sample_crops(clips(1), clips(2), torch.Generator().manual_seed(0))
    d = big.logits(rc)
    assert d.shape == (rc.shape[0],) and torch.isfinite(d).all()
    dl, logs = big.d_loss(rc, fc)
    dl.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in big.head.patch.parameters())
    assert big.features.c1.weight.grad is None          # frozen trunk untouched


def test_patch_head_r1_is_exact_input_gradient():
    big = make_gan(patch_taps=("relu2_2",), patch_dim=16, gamma=2.0)
    rc, fc = big.sample_crops(clips(3), clips(4), torch.Generator().manual_seed(1))
    x = rc.detach().clone().requires_grad_(True)
    (gx,) = torch.autograd.grad(big.logits(x).sum(), x)
    want = 0.5 * 2.0 * gx.pow(2).flatten(1).sum(1).mean()
    _, logs = big.d_loss(rc, fc)
    assert abs(logs["r1"] - float(want)) <= 1e-5 * max(1.0, float(want))


def test_explicit_frame_groups():
    gan = make_gan(frames_per_clip=1)
    real, fake = clips(5), clips(6)
    rc, fc = gan.sample_crops(real, fake, torch.Generator().manual_seed(2), frames=[0, 2])
    assert rc.shape[0] == B * 2 * gan.crops_per_image
    plan = gan.crop_plan(B, FR, H, W, torch.Generator().manual_seed(2), frames=[0, 2])
    assert sorted({f for _, f, _, _ in plan}) == [0, 2]


def test_default_head_param_count_unchanged():
    """Defaults (no patch taps, proj 32 / hidden 128) keep the original stat head size."""
    from model.ladd_pixel_features import LaddPixelStatHead
    gan = make_gan()
    ref = LaddPixelStatHead([4, 8] * 3, proj_dim=32, hidden_dim=128, centered=True, signed_sqrt=True, seed=20260826)
    assert sum(p.numel() for p in gan.head_parameters()) == sum(p.numel() for p in ref.parameters())
