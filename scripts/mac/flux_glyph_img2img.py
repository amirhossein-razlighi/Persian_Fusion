"""Glyph-guided FLUX.1 image-to-image on Apple silicon (mlx-diffuser).

Render the exact Persian text, VAE-encode the rendering, noise it to
``strength``, and let FLUX restyle it under a style prompt. Low strength
keeps the letters (correct but plain); high strength gives the model freedom
(beautiful but it may misspell). Sweep ``--strength`` and score with
``scripts/score.py`` to find the sweet spot per style.

    uv sync --extra mac
    uv run python scripts/mac/flux_glyph_img2img.py \
        --flux checkpoints/flux1-schnell --text-id rumi-01 --style nastaliq \
        --prompt "Persian Nastaliq calligraphy in gold ink on aged marbled paper, illuminated manuscript" \
        --strength 0.6 0.75 0.9 --out outputs/flux_img2img

mlx-diffuser's FluxPipeline is text-to-image only, so this script reuses its
components and runs a truncated rectified-flow schedule:
``x_sigma = (1 - sigma) * z + sigma * noise``, starting at sigma = schedule[k].
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
from mlx_diffuser import FluxPipeline, to_pil
from mlx_diffuser.pipelines.flux import _pack_latents, _prepare_image_ids, _unpack_latents
from mlx_diffuser.utils import prepare_image

from persian_fusion import manifest, render
from persian_fusion.fonts import REPO_ROOT


def img2img(
    pipe: FluxPipeline,
    init_image,
    prompt: str,
    *,
    strength: float,
    height: int,
    width: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    max_sequence_length: int,
) -> mx.array:
    if not 0.0 < strength <= 1.0:
        raise ValueError("strength must be in (0, 1]")
    t5, pooled = pipe.encode_prompt(prompt, max_sequence_length)

    x = prepare_image(init_image, height=height, width=width, dtype=mx.float32)
    z = pipe.vae.encode(x).mode()
    z = (z - pipe.vae.shift_factor) * pipe.vae.scaling_factor  # inverse of the decode transform

    lh, lw = height // 8, width // 8
    ph, pw = lh // 2, lw // 2
    c = pipe.vae.config.latent_channels
    sigmas = pipe._sigma_schedule(steps, ph * pw)
    begin = steps - max(1, min(steps, round(steps * strength)))
    sigmas = sigmas[begin:]
    s0 = sigmas[0]
    noise = mx.random.normal(z.shape, key=mx.random.key(seed))
    latents = _pack_latents((1.0 - s0) * z + s0 * noise)  # fp32, as in FluxPipeline

    img_ids = _prepare_image_ids(ph, pw)
    txt_ids = mx.zeros((t5.shape[1], 3))
    guidance = None
    if pipe.transformer.config.guidance_embeds:
        guidance = mx.full((1,), guidance_scale, dtype=mx.float32)

    pipe.scheduler.set_sigmas(sigmas)
    for t in pipe.scheduler.timesteps:
        v = pipe.transformer(
            latents, mx.broadcast_to(t, (1,)), t5, pooled, img_ids, txt_ids, guidance=guidance
        )
        latents = pipe.scheduler.step(v, t, latents)
        mx.eval(latents)

    latents = _unpack_latents(latents, ph, pw, c)
    out = latents.astype(mx.float32) / pipe.vae.scaling_factor + pipe.vae.shift_factor
    image = pipe.vae.decode(out, tile=True, tile_latent=48, overlap_latent=8)
    mx.eval(image)
    return image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flux", required=True, help="diffusers-format FLUX.1 folder")
    ap.add_argument("--dev", action="store_true", help="FLUX.1-dev (guidance, more steps)")
    ap.add_argument("--texts", default=str(REPO_ROOT / "data/seed_texts.jsonl"))
    ap.add_argument("--text-id", nargs="*", default=None, help="ids from --texts (default: all)")
    ap.add_argument("--style", default="nastaliq")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--strength", type=float, nargs="+", default=[0.75])
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/flux_img2img"))
    args = ap.parse_args()

    steps = args.steps or (28 if args.dev else 4)
    items = [r for r in manifest.read(args.texts) if not args.text_id or r["id"] in args.text_id]
    pipe = FluxPipeline.from_diffusers(args.flux)
    out = Path(args.out)
    records = []
    for item in items:
        layout = "beyt" if item["text"].count("\n") == 1 else "stack"
        cond = render.render(item["text"], args.style, width=args.width, height=args.height, layout=layout)
        cond_rel = f"cond/{item['id']}_{args.style}.png"
        render.save(cond, out / cond_rel)
        for s in args.strength:
            t0 = time.time()
            img = img2img(
                pipe, cond, args.prompt, strength=s, height=args.height, width=args.width,
                steps=steps, guidance_scale=args.guidance, seed=args.seed,
                max_sequence_length=512 if args.dev else 256,
            )
            rel = f"{item['id']}_{args.style}_s{s:.2f}_seed{args.seed}.png"
            to_pil(img[0]).save(out / rel)
            records.append({
                **item, "image": rel, "cond": cond_rel, "style": args.style, "strength": s,
                "seed": args.seed, "steps": steps, "prompt": args.prompt,
                "model": "flux1-dev" if args.dev else "flux1-schnell",
            })
            print(f"{rel}  ({time.time() - t0:.0f}s)")
    manifest.write(out / "manifest.jsonl", records)


if __name__ == "__main__":
    main()
