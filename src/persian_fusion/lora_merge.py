"""Merge a saved LoRA (diffusers/peft key format) into a model's base weights in place.

Used to train checkpoint B on top of checkpoint A: A is folded into the transformer, then a fresh LoRA is trained.
Keys look like ``transformer.<module path>.lora_A.weight`` / ``.lora_B.weight``; the update is
``W += scale * B @ A`` with ``scale = alpha / rank`` (our runs use alpha = rank, so 1.0).
"""

from __future__ import annotations

import torch


def merge_lora_into(model: torch.nn.Module, state: dict, scale: float = 1.0, prefix: str = "transformer.") -> int:
    """Add ``scale * B @ A`` to each targeted Linear's weight. Returns the number of merged modules.

    Raises KeyError if a LoRA key names a module the model doesn't have (a silent partial merge would be worse).
    """
    mods = dict(model.named_modules())
    n = 0
    for k, a in state.items():
        if not k.endswith(".lora_A.weight"):
            continue
        name = k[: -len(".lora_A.weight")]
        if name.startswith(prefix):
            name = name[len(prefix):]
        b = state[k.replace(".lora_A.weight", ".lora_B.weight")]
        if name not in mods:
            raise KeyError(f"LoRA targets missing module {name!r}")
        w = mods[name].weight
        with torch.no_grad():
            delta = (b.float().to(w.device) @ a.float().to(w.device)) * scale
            w.copy_((w.float() + delta).to(w.dtype))
        n += 1
    return n
