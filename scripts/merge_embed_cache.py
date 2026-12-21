"""Merge per-shard trainer embedding caches into the one cache of the full dataset.

    python scripts/merge_embed_cache.py --full data/stage0/train_v2_centered --caption-ext .pf.txt \
        --shards CACHE_q0.pt CACHE_q1.pt CACHE_q2.pt CACHE_q3.pt --out FULL_CACHE.pt

Caching 60k images on one GPU takes ~70 min, so the cache is built as four
shards in parallel (contiguous quarters of the sorted image list, one GPU each) and merged here. The trainer
(`train_lora_qwenimage21.py --embed_cache`) checks names, captions and buckets against the dataset it builds, so the
merged cache must list images in the full dataset's sorted order and carry its bucket list (order of first
appearance). This script checks both before writing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

IMG = {".png", ".jpg", ".jpeg", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="dataset dir with img/ (the full training set)")
    ap.add_argument("--caption-ext", default=".txt")
    ap.add_argument("--shards", nargs="+", required=True, help="shard caches, in the order of the sorted image list")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = sorted(p for p in (Path(args.full) / "img").iterdir() if p.is_file() and p.suffix.lower() in IMG)
    names = [p.name for p in paths]
    merged = {"names": [], "captions": [], "latents": [], "embeds": [], "masks": []}
    buckets: list = []
    for f in args.shards:
        c = torch.load(f, map_location="cpu", weights_only=False)
        for k in merged:
            merged[k] += c[k]
        for b in c["buckets"]:
            if b not in buckets:
                buckets.append(b)
        print(f"{f}: {len(c['names'])} entries, buckets {c['buckets']}", flush=True)
        del c
    if merged["names"] != names:
        raise SystemExit("merged names do not match the full dataset's sorted image list")
    caps = [p.with_suffix(args.caption_ext).read_text(encoding="utf-8").strip() for p in paths]
    if merged["captions"] != caps:
        raise SystemExit("merged captions do not match the full dataset's caption files")
    # the trainer's bucket list is the order of first appearance over the full sorted list; recompute it from the
    # latent shapes (h, w in latent cells x 16)
    first = []
    for lat in merged["latents"]:
        hw = (lat.shape[-2] * 16, lat.shape[-1] * 16)
        if hw not in first:
            first.append(hw)
    if sorted(first) != sorted(buckets):
        raise SystemExit(f"bucket sets differ: shards {buckets} vs latents {first}")
    merged["buckets"] = first
    tmp = args.out + ".tmp"
    torch.save(merged, tmp)
    os.replace(tmp, args.out)
    print(f"wrote {len(names)} entries, buckets {first} -> {args.out}")


if __name__ == "__main__":
    main()
