import pytest
import torch

from persian_fusion.lora_merge import merge_lora_into


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.ModuleDict({"to_q": torch.nn.Linear(6, 5, bias=False)})])


def test_merge_matches_lora_forward():
    torch.manual_seed(0)
    m = Tiny(); w0 = m.blocks[0]["to_q"].weight.detach().clone()
    a, b = torch.randn(2, 6), torch.randn(5, 2)
    sd = {"transformer.blocks.0.to_q.lora_A.weight": a, "transformer.blocks.0.to_q.lora_B.weight": b}
    assert merge_lora_into(m, sd, scale=0.7) == 1
    x = torch.randn(3, 6)
    want = x @ w0.T + 0.7 * (x @ a.T @ b.T)
    assert torch.allclose(m.blocks[0]["to_q"](x), want, atol=1e-5)


def test_missing_module_raises():
    sd = {"transformer.nope.lora_A.weight": torch.zeros(2, 6), "transformer.nope.lora_B.weight": torch.zeros(5, 2)}
    with pytest.raises(KeyError):
        merge_lora_into(Tiny(), sd)
