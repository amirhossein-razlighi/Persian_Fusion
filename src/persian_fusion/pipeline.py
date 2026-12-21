"""Generate Persian text images with the released checkpoints, several seeds at a time, ranked by a reader.

    from persian_fusion.pipeline import PersianFusion
    pf = PersianFusion("B")                                  # downloads weights on first use
    results = pf.generate("بیا که ما سپر انداختیم اگر جنگ است", seeds=8)
    results[0].image.save("best.png")                        # sorted: most readable first

Checkpoints (best settings from the evaluation, docs/stage0/results.md):

    A  everyday Persian (plain paper, signs, scenes). LoRA on Qwen-Image-2.1, strength 1.0 (0.7 is baked in).
    B  calligraphy (manuscript lines of Persian poetry). Checkpoint A merged underneath + the B LoRA at strength 0.5.

Neither is reliable on every attempt: generate several seeds and keep the best. The reader ranks by readability
only; pick the most beautiful of the top few by eye.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from persian_fusion.prompts import Prompt, prompt_a, prompt_b

BASE_MODEL = "Qwen/Qwen-Image-2.1"
HF_REPO = "AmirHossein-razlighi/persian-fusion"
STEPS = 40  # Qwen-Image-2.1 model card default; all evaluation used 40

FILES = {
    "A": "checkpoint_A/pytorch_lora_weights.safetensors",
    "B": "checkpoint_B/pytorch_lora_weights.safetensors",
    "reader_print": "readers/reader_print.pt",       # PF-reader v2 (print typefaces) - ranks checkpoint A
    "reader_calligraphy": "readers/reader_calligraphy.pt",  # PF-reader v4 (calligraphy) - ranks checkpoint B
}
CHECKPOINTS = {
    "A": {"base": None, "lora": "A", "strength": 1.0, "reader": "reader_print"},
    "B": {"base": "A", "lora": "B", "strength": 0.5, "reader": "reader_calligraphy"},
}


def weight_path(name: str, weights: str | None = None) -> str:
    """Resolve a file in a local weights directory or download it from the public repository."""
    root = weights
    if root:
        p = Path(root) / FILES[name]
        if not p.exists():
            raise FileNotFoundError(f"{p} not found (expected the layout of the Hugging Face repo)")
        return str(p)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, FILES[name])


@dataclass
class Result:
    image: Image.Image
    seed: int
    text: str
    prompt: str
    score: float | None = None  # reader character error rate (0 = read exactly); None if not ranked
    meta: dict = field(default_factory=dict)


class PersianFusion:
    """One loaded checkpoint. Strength can change between calls (adapters are not fused)."""

    def __init__(self, checkpoint: str = "A", weights: str | None = None, device: str | None = None,
                 dtype: str = "bfloat16", offload: bool = False):
        import torch
        from diffusers import DiffusionPipeline

        if checkpoint not in CHECKPOINTS:
            raise ValueError(f"checkpoint must be one of {list(CHECKPOINTS)}")
        self.checkpoint, self.cfg, self.weights = checkpoint, CHECKPOINTS[checkpoint], weights
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = DiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=getattr(torch, dtype))
        names = []
        if self.cfg["base"]:
            self.pipe.load_lora_weights(weight_path(self.cfg["base"], weights), adapter_name="base")
            names.append("base")
        self.pipe.load_lora_weights(weight_path(self.cfg["lora"], weights), adapter_name="main")
        names.append("main")
        self._adapters = names
        self.set_strength(self.cfg["strength"])
        if offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)
        self._reader = None

    def set_strength(self, strength: float) -> None:
        """Strength of this checkpoint's own LoRA (B keeps checkpoint A underneath at 1.0)."""
        w = [1.0, strength] if len(self._adapters) == 2 else [strength]
        self.pipe.set_adapters(self._adapters, adapter_weights=w)
        self.strength = strength

    @property
    def reader(self):
        if self._reader is None:
            from persian_fusion.reader import Reader
            self._reader = Reader(weight_path(self.cfg["reader"], self.weights), device=self.device)
        return self._reader

    def build_prompt(self, text: str, **opts) -> Prompt:
        return prompt_b(text, **opts) if self.checkpoint == "B" else prompt_a(text, **opts)

    def generate(self, text: str, seeds: int | list[int] = 4, seed: int = 0, strength: float | None = None,
                 steps: int = STEPS, rank: bool = True, progress=None, **prompt_opts) -> list[Result]:
        """Generate ``seeds`` attempts (or the listed seeds) for one text; sorted most-readable first if ``rank``.

        ``prompt_opts`` go to the prompt builder: A -> kind, typeface, ink, paper, scene; B -> paper, script.
        ``progress(i, n)`` is called after each image."""
        import torch

        if strength is not None and strength != self.strength:
            self.set_strength(strength)
        p = self.build_prompt(text, **prompt_opts)
        seed_list = list(range(seed, seed + seeds)) if isinstance(seeds, int) else list(seeds)
        out = []
        for i, s in enumerate(seed_list):
            g = torch.Generator(self.device if self.device != "mps" else "cpu").manual_seed(s)
            img = self.pipe(prompt=p.prompt, width=p.width, height=p.height, num_inference_steps=steps,
                            generator=g).images[0]
            r = Result(img, s, p.text, p.prompt, meta={"checkpoint": self.checkpoint, "strength": self.strength,
                                                         "steps": steps, "kind": p.kind})
            if rank:
                r.score = round(self.reader.score(img, p.text), 4)
            out.append(r)
            if progress:
                progress(i + 1, len(seed_list))
        if rank:
            out.sort(key=lambda r: r.score)
        return out
