"""JSONL manifests: one record per image, shared by rendering, generation and scoring.

Required keys: ``id``, ``text`` (reference, misras separated by ``\\n``) and
``image`` (path relative to the manifest file). Anything else (style, layout,
model, seed, prompt, ocr, cer, ...) is free-form metadata.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path


def read(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(path: str | Path, records: Iterable[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path
