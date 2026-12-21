"""Stage 0, E2 "latent font": correct-by-construction text, restyled by the base model (no training).

    python scripts/latent_font.py --prompts data/stage0/eval/eval_prompts.jsonl \
        --renders data/stage0/eval/floor --strengths 0.5 0.7 0.85 --out outputs/stage0/e2

For each eval prompt, the perfect HarfBuzz render of its text (``<renders>/img/<id>.png``, same size as the prompt)
is VAE-encoded, noised to ``strength`` (flow matching: z = (1-s) x + s n) and denoised by Qwen-Image-2.1 with the
prompt over the remaining part of its own 40-step schedule (SDEdit). Low strength keeps the letters and changes
little; high strength frees the style and starts to lose the text. Writes ``s<strength>/img`` +
``s<strength>/manifest.jsonl`` per strength, for ``score.py`` and for visual review.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from persian_fusion import manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen-Image-2.1")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--renders", required=True, help="dir with img/<prompt id>.png perfect renders")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.5, 0.7, 0.85])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from diffusers import DiffusionPipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps
    from PIL import Image

    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    sc = pipe.scheduler.config
    full = np.linspace(1.0, 1 / args.steps, args.steps)
    prompts = [p for p in manifest.read(args.prompts) if not args.ids or p["id"] in args.ids]
    for s in args.strengths:
        out = Path(args.out) / f"s{s:g}"
        (out / "img").mkdir(parents=True, exist_ok=True)
        rows = []
        for p in prompts:
            W, H = p["width"], p["height"]
            img = Image.open(Path(args.renders) / "img" / f"{p['id']}.png").convert("RGBA").resize((W, H))  # this VAE takes RGBA
            x = pipe.image_processor.preprocess(img, width=W, height=H).unsqueeze(2).to("cuda", torch.bfloat16)
            g = torch.Generator("cuda").manual_seed(args.seed)
            with torch.no_grad():
                z = pipe._encode_vae_image(x, g)  # normalised, (1, C, 1, h, w)
            c, h, w = z.shape[1], z.shape[3], z.shape[4]
            # the pipeline shifts its sigmas by resolution (mu) and stretches them to a terminal value; both are
            # per-element given the list's last entry, so a tail of the schedule keeps its values. Pick the tail
            # whose first *shifted* sigma is closest to the strength and noise to exactly that sigma.
            mu = calculate_shift(h * w, sc.get("base_image_seq_len", 256), sc.get("max_image_seq_len", 4096),
                                 sc.get("base_shift", 0.5), sc.get("max_shift", 1.15))
            retrieve_timesteps(pipe.scheduler, args.steps, "cuda", sigmas=full, mu=mu)
            shifted = pipe.scheduler.sigmas[:-1].float().cpu().numpy()
            k = int(np.argmin(np.abs(shifted - s)))
            tail = full[k:]
            retrieve_timesteps(pipe.scheduler, len(tail), "cuda", sigmas=tail, mu=mu)
            s0 = float(pipe.scheduler.sigmas[0])
            assert abs(s0 - shifted[k]) < 1e-4, (s0, shifted[k])
            noise = torch.randn(z.shape, generator=g, device="cuda", dtype=z.dtype)
            zt = (1 - s0) * z + s0 * noise
            lat = pipe._pack_latents(zt.squeeze(2), 1, c, h, w)
            t = time.perf_counter()
            im = pipe(prompt=p["prompt"], width=W, height=H, num_inference_steps=len(tail), sigmas=list(tail),
                      latents=lat, generator=g).images[0]
            rel = f"img/{p['id']}_s{args.seed}.png"
            im.save(out / rel)
            rows.append({"id": f"{p['id']}_s{args.seed}", "prompt_id": p["id"], "style": p.get("family", "-"),
                         "text": p["text"], "prompt": p["prompt"], "image": rel, "seed": args.seed, "width": W,
                         "height": H, "model": args.model, "e2_strength": s, "e2_sigma0": round(s0, 4),
                         "e2_steps": len(tail), "seconds": round(time.perf_counter() - t, 1)})
            print(f"s={s:g} sigma0={s0:.3f} steps={len(tail)} {rel} {rows[-1]['seconds']}s", flush=True)
            manifest.write(out / "manifest.jsonl", rows)


if __name__ == "__main__":
    main()
