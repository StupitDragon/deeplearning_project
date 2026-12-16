"""验证新增模块的初始等价性、训练梯度和断点兼容性。"""
import sys
from pathlib import Path

import pytest
import torch

PAPER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PAPER / "reproduction"), str(PAPER / "upstream")]

from arch import build_network, describe_arch, param_count
from configs import training_fingerprint
from model import dual_band_freq_loss


@pytest.mark.parametrize("variant,extra,position", [
    ("wave", 1444, 4), ("simplegate", 3889, 4), ("direction", 1153, 2),
    ("dynamic", 393, 5), ("neighbors", 1153, 5),
])
def test_module(variant, extra, position):
    cfg = {"arch": {"variant": variant}}
    torch.manual_seed(1234)
    base = build_network({}, 3)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(1234)
    net = build_network(cfg, 3)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert param_count(net) - param_count(base) == extra
    assert net.position == position
    assert describe_arch(cfg)["receptive_field"] is None
    x = torch.rand(1, 3, 21, 23)
    y = torch.rand_like(x)
    assert torch.equal(base(x), net(x))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = dual_band_freq_loss(x - net(x), y)
        loss.backward()
        opt.step()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in net.block.parameters())
    clone = build_network(cfg, 3)
    clone.load_state_dict(net.state_dict())
    assert torch.equal(clone(x), net(x))
    assert not torch.equal(net(x), base(x))


def test_distinct_hashes():
    assert len({training_fingerprint({"arch": {"variant": v}})
                for v in ("wave", "simplegate", "direction", "dynamic", "neighbors", "baseline")}) == 6
