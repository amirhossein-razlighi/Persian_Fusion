"""OCR backends for scoring generated images against their reference text.

* ``tesseract`` — fast CPU baseline. Needs the Persian model
  (``brew install tesseract-lang`` on macOS, ``fas.traineddata`` elsewhere).
  Good on Naskh-like print, weak on Nastaliq.
* ``vlm`` (alias ``qwen-vl``) — any chat vision-language model via
  ``transformers`` (default Qwen2.5-VL-7B-Instruct; Qwen3-VL works too), with a
  prompt that states Persian reading order. Much better on calligraphy. Meant
  for a GPU.

Every backend maps a PIL image to a string; scoring lives in ``text.cer``.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

from PIL import Image

PROMPTS = {
    # v1: the original English instruction.
    "v1": (
        "Transcribe the Persian text in this image exactly, letter by letter, "
        "keeping each line on its own line. Output only the text."
    ),
    # v2: states Persian reading order explicitly. In testing, v1 read the
    # left half-line first in 24/84 renders and reversed words in 10.
    "v2": (
        "This image contains Persian (Farsi) text, possibly calligraphy such as Nastaliq. "
        "Persian is read right to left. In classical verse each line (بیت) has two halves "
        "(مصراع): the RIGHT half is read first, then the LEFT half. "
        "Transcribe the text exactly, letter by letter, in correct reading order: "
        "write each half-line on its own line, right half first. Use standard Persian letters "
        "(ی and ک). Do not translate, explain or add anything. Output only the Persian text."
    ),
}
# v3: keeps the reading order but drops the بیت/مصراع vocabulary (which primed
# Qwen3-VL to emit "بیت اول:" labels and invent verse), and
# forbids completing text from memory.
PROMPTS["v3"] = (
    "Read the Persian (Farsi) text in this image. It may be calligraphy such as Nastaliq, "
    "and may be laid out in several lines or in two half-lines side by side. Persian is read "
    "from right to left; when two pieces of text sit side by side, read the right one first. "
    "Copy exactly the letters you see, line by line, in reading order, using standard Persian "
    "letters (ی and ک). Do not add titles, labels, numbering, explanations or a translation. "
    "Do not complete or guess text from memory: if a part is unreadable, write … for that part. "
    "Output only the transcription."
)
PROMPT = PROMPTS["v3"]


class OCR(Protocol):
    name: str

    def __call__(self, image: Image.Image, max_new_tokens: int | None = None) -> str: ...


class TesseractOCR:
    name = "tesseract"

    def __init__(self, lang: str = "fas", psm: int = 6):
        if shutil.which("tesseract") is None:
            raise RuntimeError("tesseract not found on PATH")
        langs = subprocess.run(
            ["tesseract", "--list-langs"], capture_output=True, text=True, check=True
        ).stdout.split()
        if lang not in langs:
            raise RuntimeError(
                f"tesseract has no {lang!r} model (have {langs[2:]}); "
                "install it with `brew install tesseract-lang` or add fas.traineddata to TESSDATA_PREFIX"
            )
        self.lang, self.psm = lang, psm

    def __call__(self, image: Image.Image, max_new_tokens: int | None = None) -> str:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "in.png"
            image.convert("L").save(p)
            out = subprocess.run(
                ["tesseract", str(p), "stdout", "-l", self.lang, "--psm", str(self.psm)],
                capture_output=True,
                text=True,
                check=True,
            )
        return out.stdout.strip()


class VLMOCR:
    """Any chat VLM supported by ``transformers.AutoModelForImageTextToText``
    (Qwen2.5-VL, Qwen3-VL, ...)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        prompt: str = "v3",
        max_new_tokens: int = 256,
        repetition_penalty: float = 1.0,
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.prompt = PROMPTS.get(prompt, prompt)  # a version key or a literal prompt
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.name = f"vlm:{model_id.split('/')[-1]}:{prompt if prompt in PROMPTS else 'custom'}"

    def __call__(self, image: Image.Image, max_new_tokens: int | None = None) -> str:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")},
            {"type": "text", "text": self.prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                repetition_penalty=self.repetition_penalty,
            )
        new = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()


QwenVLOCR = VLMOCR  # backwards-compatible name


def get(name: str, **kwargs) -> OCR:
    if name == "tesseract":
        return TesseractOCR(**kwargs)
    if name in ("qwen-vl", "qwen", "vlm"):
        return VLMOCR(**kwargs)
    raise KeyError(f"unknown OCR backend {name!r} (tesseract, vlm)")
