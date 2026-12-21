"""Checkpoint-B loss weighting by data source and noise level (used by scripts/train_lora_qwenimage21.py).

Real manuscript labels can be wrong at the letter level, synthetic renders are exact, style-only crops claim no text.
Low sigma (little noise) is where the model learns letter shapes and dots; high sigma is layout and stroke style. So
the text area of each sample is weighted HI above --pf_sigma_split and LO below it, per source.
"""

from __future__ import annotations

import torch


def pf_parse_source_weights(spec):
    """[PF] 'r:1,0.3;s:1,3;t:1,0' -> {'r': (1.0, 0.3), ...}"""
    out = {}
    for part in (spec or "").split(";"):
        if part.strip():
            k, v = part.split(":")
            hi, lo = (float(x) for x in v.split(","))
            out[k.strip()] = (hi, lo)
    return out


def pf_source_sigma_weights(covs, srcs, sigmas, table, split):
    """[PF] Per-sample weight maps 1 + (alpha - 1) * text coverage, alpha = table[src] HI if sigma > split else LO."""
    maps = []
    for cov, src, sg in zip(covs, srcs, sigmas.tolist()):
        hi, lo = table.get(src, (1.0, 1.0))
        alpha = hi if sg > split else lo
        maps.append(1.0 + (alpha - 1.0) * cov)
    return torch.cat(maps, dim=0)


