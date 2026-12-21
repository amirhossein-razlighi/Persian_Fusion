"""Diagnostic: flow-matching loss of the base model vs a LoRA on fixed (image, noise, timestep) triples.

    python scripts/loss_probe.py --data data/stage0/train_overfit48 --heldout data/stage0/train_v0 \
        --lora ckpt/s0_overfit48/checkpoint-400

Overfit test (2026-12-03): after 400 steps on 48 word images, the LoRA wrote those same words *worse* than the base
model. This separates the two explanations: if the LoRA's loss on its own training images (same noise, same sigma)
is lower than the base's, optimisation works and the problem is at generation; if it is not lower, the training
updates are broken. Uses the trainer's exact forward: packed latents, img_shapes, img_mask, timestep / 1000,
target = noise - x, latents normalised as (x - mean) / std.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen-Image-2.1")
    ap.add_argument("--data", required=True, help="dir with img/*.png + .txt (the LoRA's training images)")
    ap.add_argument("--heldout", default=None, help="a train dir (train.jsonl) to draw held-out words from")
    ap.add_argument("--n-heldout", type=int, default=48)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    args = ap.parse_args()

    from diffusers import DiffusionPipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline

    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    vae, tr = pipe.vae, pipe.transformer
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).cuda()
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).cuda()

    def items(paths):
        out = []
        for p in paths:
            img = Image.open(p).convert("RGBA")
            x = torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1).permute(2, 0, 1)[None, :, None]
            cap = Path(p).with_suffix(".txt").read_text(encoding="utf-8").strip()
            out.append((x, cap))
        return out

    train = items(sorted(str(p) for p in Path(args.data, "img").glob("*.png")))
    sets = {"train": train}
    if args.heldout:
        seen = {Path(p).name for p in Path(args.data, "img").glob("*.png")}
        rows = [json.loads(l) for l in open(Path(args.heldout) / "train.jsonl", encoding="utf-8")]
        rows = [r for r in rows if r["tier"] == "word" and Path(r["image"]).name not in seen]
        pick = random.Random(9).sample(rows, args.n_heldout)
        sets["heldout"] = items([str(Path(args.heldout) / r["image"]) for r in pick])

    # encode everything once (latents + prompt embeddings), fixed noise per (item, sigma)
    enc = {}
    for name, its in sets.items():
        enc[name] = []
        for i, (x, cap) in enumerate(its):
            with torch.no_grad():
                z = vae.encode(x.cuda().to(torch.bfloat16)).latent_dist.mode()
                z = ((z - mean) / std).to(torch.bfloat16)
                pe, pm = pipe.encode_prompt(prompt=cap)[:2]
            g = torch.Generator("cuda").manual_seed(1000 + i)
            noises = [torch.randn(z.shape, generator=g, device="cuda", dtype=torch.bfloat16) for _ in args.sigmas]
            enc[name].append((z, pe, pm, noises))

    def loss_of(z, pe, pm, n, s):
        h, w = z.shape[3], z.shape[4]
        zt = (1 - s) * z + s * n
        packed = QwenImage21Pipeline._pack_latents(zt, 1, z.shape[1], h, w)
        img_mask = torch.cat([torch.zeros(1, pe.shape[1], dtype=torch.bool, device="cuda"),
                              torch.ones(1, (h * w) // 4, dtype=torch.bool, device="cuda")], dim=1)
        with torch.no_grad():
            pred = tr(hidden_states=packed, encoder_hidden_states=pe, encoder_hidden_states_mask=pm,
                      timestep=torch.tensor([s * 1000.0], device="cuda", dtype=torch.bfloat16) / 1000,
                      img_shapes=[[(1, h, w)]], img_mask=img_mask, return_dict=False)[0]
        pred = pred[:, -packed.shape[1]:]
        pred = QwenImage21Pipeline._unpack_latents(pred, h * 16, w * 16, 16)
        return float(((pred.float() - (n - z).float()) ** 2).mean())

    def table(tag):
        res = {}
        for name, its in enc.items():
            for k, s in enumerate(args.sigmas):
                res[(name, s)] = float(np.mean([loss_of(z, pe, pm, ns[k], s) for z, pe, pm, ns in its]))
        print(tag, {f"{n}@{s}": round(v, 4) for (n, s), v in res.items()}, flush=True)
        return res

    base = table("base")
    pipe.load_lora_weights(args.lora, adapter_name="lora")
    lora = table("lora")
    print("\nsigma  set      base     lora     lora-base")
    for (n, s) in base:
        print(f"{s:5.2f}  {n:8s} {base[(n, s)]:.4f}  {lora[(n, s)]:.4f}  {lora[(n, s)] - base[(n, s)]:+.4f}")


if __name__ == "__main__":
    main()
