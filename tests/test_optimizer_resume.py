"""Resume of generator / fake optimizers (2026-12-11): config hyper-parameters win, 8-bit -> torch drops moments."""
import ast
import functools
import logging
import types

import torch

from utils.master_weights import install_fp32_master

_SRC = open("trainer/causal_rolling_staircase_train.py").read()
_ns = {"logging": logging}
for node in ast.parse(_SRC).body:            # import just the two helpers (the trainer module pulls in the world)
    if isinstance(node, ast.FunctionDef) and node.name in ("_is_bnb_optimizer_state", "load_optimizer_state_for_resume"):
        exec(compile(ast.Module([node], []), "trainer", "exec"), _ns)
load = _ns["load_optimizer_state_for_resume"]


def _model():
    torch.manual_seed(0)
    return torch.nn.Linear(16, 8).to(torch.bfloat16)


def _train(opt, m, n=3):
    for _ in range(n):
        m(torch.randn(4, 16, dtype=torch.bfloat16)).float().pow(2).mean().backward()
        opt.step(); opt.zero_grad()


def test_lr_from_config_and_moments_kept():
    m = _model()
    old = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.0, 0.999)), name="g", offload="none")
    _train(old, m)
    sd = old.state_dict()
    new = install_fp32_master(functools.partial(torch.optim.AdamW, fused=True)(m.parameters(), lr=2e-6,
                                                                               betas=(0.0, 0.999)), name="g", offload="none")
    load(new, sd, "generator")
    g = new.param_groups[0]
    assert g["lr"] == 2e-6 and g["fused"] is True
    st = next(iter(new.state.values()))
    assert st["exp_avg_sq"].dtype == torch.float32 and float(st["exp_avg_sq"].abs().sum()) > 0
    _train(new, m, 1)                        # steps fine after resume


def test_8bit_checkpoint_into_torch_adamw_resets_moments_keeps_masters():
    m = _model()
    tmp = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=1e-5), name="g", offload="none")
    _train(tmp, m)
    sd = tmp.state_dict()
    masters = sd["fp32_master"]
    # fake a bitsandbytes state dict: quantised state, different group keys
    sd["state"] = {k: {"step": 3, "state1": torch.zeros(4, dtype=torch.uint8), "qmap1": torch.zeros(256)}
                   for k in sd["state"]}
    sd["param_groups"] = [dict(sd["param_groups"][0], optim_bits=8, percentile_clipping=100)]
    new = install_fp32_master(torch.optim.AdamW(m.parameters(), lr=2e-6, betas=(0.0, 0.999)), name="g", offload="none")
    load(new, sd, "generator")
    assert len(new.state) == 0
    assert "optim_bits" not in new.param_groups[0] and new.param_groups[0]["lr"] == 2e-6
    restored = list(new._fp32_master.values())
    assert any(torch.equal(r, mm) for r in restored for mm in masters.values())   # masters restored, not re-derived
    _train(new, m, 1)
    st = next(iter(new.state.values()))
    assert st["exp_avg"].dtype == torch.float32
