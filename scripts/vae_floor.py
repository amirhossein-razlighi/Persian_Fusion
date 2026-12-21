"""Stage 0, E0: what the Qwen-Image-2.1 VAE alone keeps of Persian text, by text size.

    python scripts/vae_floor.py --vocab data/stage0/vocab.json --out outputs/stage0/vae_floor

No generation: perfect HarfBuzz renders (black ink on white, 1024x1024) of held-out words and phrases at several text
heights are encoded and decoded by the VAE (latent mode). Writes ``orig/`` and ``recon/`` images with one manifest
each (``manifest.orig.jsonl``, ``manifest.recon.jsonl``) for ``score.py``, plus ``sheet_<script>.png``: per size, the
original over the reconstruction, cropped to the text so a dot loss is visible by eye. Any training that wants text
at a size the VAE cannot reconstruct is wasted, so this sets the smallest usable text height.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from make_stage0 import _font  # noqa: E402

from persian_fusion import render  # noqa: E402

HEIGHTS = [24, 32, 48, 64, 96, 160]  # text line height in px on a 1024 canvas


def place(text: str, script: str, px: int, font) -> tuple[Image.Image, tuple[int, int, int, int]]:
    mask = render.render_mask(text, script, size=200, layout="stack", font=font)
    s = min(px / mask.shape[0], 0.9 * 1024 / mask.shape[1])
    w, h = max(1, int(mask.shape[1] * s)), max(1, int(mask.shape[0] * s))
    m = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.LANCZOS), np.float32) / 255.0
    x, y = (1024 - w) // 2, (1024 - h) // 2
    out = np.full((1024, 1024), 255.0, np.float32)
    out[y:y + h, x:x + w] *= 1 - m
    return Image.fromarray(out.astype(np.uint8)).convert("RGB"), (x, y, x + w, y + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--model", default="Qwen/Qwen-Image-2.1")
    ap.add_argument("--n-words", type=int, default=12)
    ap.add_argument("--n-phrases", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--heights", type=int, nargs="+", default=HEIGHTS)
    args = ap.parse_args()

    from diffusers import AutoencoderKLQwenImage21

    v = json.loads(Path(args.vocab).read_text())
    rng = random.Random(7)
    texts = rng.sample(v["words_eval"], args.n_words) + rng.sample(v["phrases_eval"], args.n_phrases)
    out = Path(args.out)
    for d in ("orig", "recon"):
        (out / d).mkdir(parents=True, exist_ok=True)
    dev = args.device
    heights = args.heights
    vae = AutoencoderKLQwenImage21.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.bfloat16).to(dev).eval()

    rows, sheet_rows = [], {"modern": [], "naskh": []}
    for script in ("modern", "naskh"):
        for ti, text in enumerate(texts):
            font = _font(script, random.Random(ti))
            if render.missing_chars(text, font):
                continue
            for px in heights:
                img, box = place(text, script, px, font)
                x = torch.from_numpy(np.asarray(img.convert("RGBA"), np.float32) / 127.5 - 1.0)
                x = x.permute(2, 0, 1)[None, :, None].to(dev, torch.bfloat16)
                with torch.no_grad():
                    z = vae.encode(x).latent_dist.mode()
                    y = vae.decode(z, return_dict=False)[0]
                y = ((y[0, :3, 0].float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                rec = Image.fromarray(y)
                pid = f"{script}-{ti:02d}-h{px:03d}"
                img.save(out / "orig" / f"{pid}.png"); rec.save(out / "recon" / f"{pid}.png")
                kind = "word" if ti < args.n_words else "phrase"
                for d in ("orig", "recon"):
                    rows.append({"id": pid, "style": f"{d}-h{px:03d}", "text": text, "image": f"{d}/{pid}.png",
                                 "script": script, "kind": kind, "height_px": px, "font": font.spec.filename, "src": d})
                if ti < 4:
                    pad = max(6, px // 3)
                    b = (max(0, box[0] - pad), max(0, box[1] - pad), min(1024, box[2] + pad), min(1024, box[3] + pad))
                    sheet_rows[script].append((px, ti, img.crop(b), rec.crop(b)))
    for d in ("orig", "recon"):
        (out / f"manifest.{d}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["src"] == d), encoding="utf-8")

    # contact sheet per script: rows = heights, columns = 4 words, each cell = original over reconstruction,
    # cells upscaled so a 24 px word is as large on screen as a 96 px one
    for script, cells in sheet_rows.items():
        if not cells:
            continue
        cw, ch = 460, 300
        sheet = Image.new("RGB", (cw * 4 + 120, ch * len(heights)), "white")
        dr = ImageDraw.Draw(sheet)
        for (px, ti, a, b) in cells:
            r, c = heights.index(px), ti
            for k, im in enumerate((a, b)):
                s = min((cw - 10) / im.width, (ch / 2 - 8) / im.height)
                im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.Resampling.NEAREST)
                sheet.paste(im, (120 + c * cw + 5, r * ch + k * ch // 2 + 4))
            dr.line([(120 + c * cw, r * ch), (120 + c * cw, (r + 1) * ch)], fill=(180, 180, 180))
            dr.line([(0, (r + 1) * ch - 1), (sheet.width, (r + 1) * ch - 1)], fill=(120, 120, 120))
            dr.text((8, r * ch + 8), f"{px}px\ntop: font\nbottom: VAE", fill="black")
        sheet.save(out / f"sheet_{script}.png")
    print(f"{len(rows) // 2} renders x (orig, recon) -> {out}")


if __name__ == "__main__":
    main()
