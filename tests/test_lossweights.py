import torch

from persian_fusion.lossweights import pf_parse_source_weights, pf_source_sigma_weights


def test_parse():
    assert pf_parse_source_weights("r:1,0.3; s:1,3;t:1,0") == {"r": (1.0, 0.3), "s": (1.0, 3.0), "t": (1.0, 0.0)}
    assert pf_parse_source_weights(None) == {}


def test_weights_by_source_and_sigma():
    cov = torch.zeros(1, 1, 1, 2, 2); cov[..., 0, 0] = 1.0   # one text cell
    table = pf_parse_source_weights("r:1,0.3;s:1,3;t:1,0")
    w = pf_source_sigma_weights([cov] * 4, ["r", "s", "t", "s"], torch.tensor([0.1, 0.1, 0.1, 0.9]), table, 0.4)
    assert w.shape == (4, 1, 1, 2, 2)
    assert torch.allclose(w[:, 0, 0, 0, 0], torch.tensor([0.3, 3.0, 0.0, 1.0]))  # low sigma: LO; high sigma: HI
    assert torch.all(w[:, 0, 0, 1, 1] == 1.0)                                    # paper stays 1


def test_unknown_source_is_neutral():
    cov = torch.ones(1, 1, 1, 1, 1)
    assert pf_source_sigma_weights([cov], ["x"], torch.tensor([0.1]), {}, 0.4).item() == 1.0
