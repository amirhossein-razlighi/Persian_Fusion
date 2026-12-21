"""Synthetic LoRA training data: correct Persian calligraphy on styled backgrounds.

    python scripts/make_synth.py --texts data/ganjoor/texts.jsonl \
        --backgrounds outputs/bg/manifest.scored.pair.jsonl --n 4000 --out data/synth_v1

Text comes from real verse (Ganjoor couplets) and is shaped with HarfBuzz, so
every letter is right by construction. Backgrounds are text-free images made
by the base model itself (``data/bg_prompts.jsonl`` via ``generate.py``),
filtered to those where OCR reads nothing. The model learns to put the
*exact* text of the caption into scenes it already knows how to paint.

Layouts: single word, one misra, a beyt with halves side by side, two
stacked lines, and diagonal chalipa. Writes ``img/NNNNNN.png``, a ``.txt``
caption next to each image (kohya / ai-toolkit / DiffSynth style) and
``train.jsonl`` (image, caption, text, ...). ``text`` is the exact Persian,
so ``score.py`` can grade the training images themselves.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from persian_fusion import fonts, manifest, render
from persian_fusion.text import normalize

# Background kinds: where text may go (x0, y0, x1, y1 as fractions), inks, caption scene.
KINDS = {
    "plain": dict(box=(0.08, 0.08, 0.92, 0.92), inks=["black", "black", "black", "dark brown"],
                  scene="Persian calligraphy on a sheet of paper"),
    "marbled": dict(box=(0.10, 0.08, 0.90, 0.92), inks=["black", "black", "dark brown"],
                    scene="Persian calligraphy on marbled ebru paper"),
    "frame": dict(box=(0.30, 0.28, 0.70, 0.72), inks=["black", "black", "dark brown"],
                  scene="an illuminated Persian album page (muraqqa) with calligraphy in its central panel"),
    "tile": dict(box=(0.14, 0.30, 0.86, 0.70), inks=["white", "white", "cream"],
                 scene="a Persian tilework inscription on cobalt blue glazed tiles"),
    # real blank manuscript paper (scripts/make_paper_bank.py, upscaled to 1024): checkpoint B, style close to the real lines
    "manuscript": dict(box=(0.06, 0.10, 0.94, 0.90), inks=["black", "black", "black", "dark brown"],
                       scene="A line of Persian calligraphy from an old manuscript, on aged paper"),
    "dark": dict(box=(0.10, 0.10, 0.90, 0.90), inks=["gold", "white"],
                 scene="Persian calligraphy on dark paper"),
}
INK_RGB = {"black": (18, 14, 12), "dark brown": (52, 32, 20), "gold": (200, 160, 78),
           "white": (245, 242, 232), "cream": (236, 224, 196)}
SCRIPTS = {"nastaliq": "Nastaliq", "naskh": "Naskh", "ruqaa": "Ruqaa", "kufi": "Kufic",
           "display": "bold display lettering", "modern": "a modern Persian typeface"}
STYLE_WEIGHTS = {"nastaliq": 0.6, "naskh": 0.15, "ruqaa": 0.08, "kufi": 0.07, "display": 0.05, "modern": 0.05}
LAYOUTS = {"word": 0.15, "misra": 0.25, "beyt": 0.25, "stack": 0.15, "chalipa": 0.20}
LAYOUT_PHRASE = {
    "word": "as a single word", "misra": "in a single line",
    "beyt": "as one verse, its two half-lines side by side", "stack": "in two lines",
    "chalipa": "written diagonally in chalipa style",
}
FONT_OVERRIDE: dict[str, "fonts.ResolvedFont"] = {}  # --font STYLE=FILE (e.g. held-out fonts for validation)


def font_for(style: str) -> "fonts.ResolvedFont":
    return FONT_OVERRIDE.get(style) or fonts.resolve(style)


_WORD = re.compile(r"[؀-ۿ‌]{3,}")


def pick(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def pick_text(rng: random.Random, couplets: list[str], layout: str) -> str:
    c = rng.choice(couplets)
    misras = [m for m in c.split("\n") if m.strip()]
    if layout == "word":
        words = _WORD.findall(c)
        return rng.choice(words) if words else misras[0]
    if layout == "misra":
        return rng.choice(misras)
    return "\n".join(misras[:2])


def chalipa_mask(lines: list[str], style: str, size: int, rng: random.Random) -> tuple[np.ndarray, int]:
    """Chalipa: parallel diagonal lines. Stack the misras (each later one shifted a
    little to the left, as calligraphers stagger them), then rotate the whole block
    counter-clockwise. Returns the mask and the unrotated line height in px."""
    angle = rng.uniform(18, 30)
    flat = [render.render_mask(ln, style, size=size, font=font_for(style)) for ln in lines]
    line_h = max(m.shape[0] for m in flat)
    gap = int(line_h * rng.uniform(0.35, 0.6))
    shift = int(line_h * rng.uniform(0.3, 1.0))
    width = max(m.shape[1] + i * shift for i, m in enumerate(flat))
    block = np.zeros((sum(m.shape[0] for m in flat) + gap * (len(flat) - 1), width), np.uint8)
    y = 0
    for i, m in enumerate(flat):
        x = width - m.shape[1] - i * shift  # right-aligned (RTL), staggered left
        block[y : y + m.shape[0], x : x + m.shape[1]] = m
        y += m.shape[0] + gap
    rot = Image.fromarray(block).rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    return np.asarray(rot), line_h


def text_mask(text: str, style: str, layout: str, rng: random.Random) -> tuple[np.ndarray, int]:
    """Mask plus the height of one line of text in mask px (for the size check)."""
    size = 160
    lines = text.split("\n")
    if layout == "chalipa" and len(lines) == 2:
        return chalipa_mask(lines, style, size, rng)
    if layout == "beyt" and len(lines) == 2:
        m = render.render_mask(text, style, size=size, layout="beyt", font=font_for(style))
        return m, m.shape[0]
    m = render.render_mask(text, style, size=size, layout="stack", font=font_for(style))
    return m, int(m.shape[0] / len(lines))


def layout_weights(box_px: tuple[int, int]) -> dict[str, float]:
    """Wide layouts (beyt side by side, long misra) only where the box is wide."""
    aspect = box_px[0] / box_px[1]
    w = dict(LAYOUTS)
    if aspect < 1.4:
        w["beyt"], w["misra"] = 0.03, 0.12
    if aspect > 2.2:
        w["stack"], w["chalipa"] = 0.08, 0.05
    return w


def fit_scale(mask: np.ndarray, box_px: tuple[int, int], fill: float) -> float:
    return min(box_px[0] * fill / mask.shape[1], box_px[1] * fill / mask.shape[0])


def composite(bg: Image.Image, mask: np.ndarray, box: tuple, ink: tuple, rng: random.Random,
              fill: float) -> Image.Image:
    W, H = bg.size
    bx0, by0, bx1, by1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
    s = fit_scale(mask, (bx1 - bx0, by1 - by0), fill)
    w, h = max(1, int(mask.shape[1] * s)), max(1, int(mask.shape[0] * s))
    m = Image.fromarray(mask).resize((w, h), Image.Resampling.LANCZOS)
    m = m.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    a = np.asarray(m, np.float32) / 255.0
    # ink texture: low-frequency opacity variation, like a reed pen running dry
    noise = np.asarray(Image.fromarray((np.random.default_rng(rng.randrange(2**31)).random(
        (max(2, h // 24), max(2, w // 24))) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
        np.float32) / 255.0
    a *= rng.uniform(0.86, 0.98) * (0.86 + 0.14 * noise)
    x = rng.randint(bx0, max(bx0, bx1 - w))
    y = rng.randint(by0, max(by0, by1 - h))
    out = np.asarray(bg.convert("RGB"), np.float32).copy()
    region = out[y : y + h, x : x + w]
    a = a[: region.shape[0], : region.shape[1], None]
    region[:] = region * (1 - a) + np.array(ink, np.float32) * a
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def caption(kind: str, style: str, ink: str, layout: str, text: str) -> str:
    quoted = " ".join(f"«{ln}»" for ln in text.split("\n"))
    half = ", as two half-lines" if "\n" in text else ""
    return (f"{KINDS[kind]['scene'].capitalize()}. The calligraphy is {SCRIPTS[style]} in {ink} ink, "
            f"{LAYOUT_PHRASE[layout]}. It reads exactly, in Persian{half}: {quoted}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True, help="texts.jsonl from build_ganjoor.py (couplets)")
    ap.add_argument("--backgrounds", required=True,
                    help="scored background manifest; records with cer == 0 (OCR read nothing) are used")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="jsonl files whose poems are held out (e.g. eval_texts.jsonl): no couplet from those poems is used")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--font", action="append", default=[], metavar="STYLE=FILE",
                    help="use this font file (a FONTS entry) for STYLE instead of the first installed one")
    ap.add_argument("--styles", nargs="*", default=None, help="only these font styles (default: all available)")
    ap.add_argument("--min-line-frac", type=float, default=0.06,
                    help="reject samples whose line height is below this fraction of the image height")
    ap.add_argument("--fill", type=float, nargs=2, default=(0.6, 0.95), metavar=("LO", "HI"),
                    help="text block fills this fraction of the text box (uniform)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bg_path = Path(args.backgrounds)
    bgs = [r for r in manifest.read(bg_path) if r.get("cer", 0) == 0 and r.get("style") in KINDS]
    if not bgs:
        raise SystemExit("no usable backgrounds (need kind in KINDS and cer == 0)")
    held_out = {r.get("poem_url") for f in args.exclude for r in manifest.read(f)} - {None}
    couplets = []
    for r in manifest.read(args.texts):
        if r.get("poem_url") in held_out:
            continue
        t = normalize(r["text"], keep_diacritics=False)
        if t.count("\n") == 1 and 10 <= len(t) <= 80:
            couplets.append(t)
    for spec_arg in args.font:
        st, fn = spec_arg.split("=", 1)
        spec = next(sp for sp in fonts.FONTS[st] if sp.filename == fn)
        path = fonts.find(spec)
        if path is None:
            raise SystemExit(f"font {fn} for {st} is not installed")
        FONT_OVERRIDE[st] = fonts.ResolvedFont(spec, path)
    styles = {s: w for s, w in STYLE_WEIGHTS.items() if s in fonts.available_styles()
              and (args.styles is None or s in args.styles)}
    print(f"{len(bgs)} backgrounds, {len(couplets)} couplets ({len(held_out)} poems held out), "
          f"styles {list(styles)}")

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows, skipped, too_small = [], 0, 0
    while len(rows) < args.n:
        bg = rng.choice(bgs)
        bg_img = Image.open(bg_path.parent / bg["image"])
        kind, style = bg["style"], pick(rng, styles)
        box = KINDS[kind]["box"]
        box_px = (int((box[2] - box[0]) * bg_img.width), int((box[3] - box[1]) * bg_img.height))
        layout = pick(rng, layout_weights(box_px))
        text = pick_text(rng, couplets, layout)
        if render.missing_chars(text, font_for(style)):
            skipped += 1
            continue
        mask, line_px = text_mask(text, style, layout, rng)
        fill = rng.uniform(*args.fill)
        if line_px * fit_scale(mask, box_px, fill) < args.min_line_frac * bg_img.height:
            too_small += 1  # letters would be too small to learn from; draw a new sample
            continue
        ink = rng.choice(KINDS[kind]["inks"])
        img = composite(bg_img, mask, box, INK_RGB[ink], rng, fill)
        stem = f"img/{len(rows):06d}"
        img.save(out / f"{stem}.png")
        cap = caption(kind, style, ink, layout, text)
        (out / f"{stem}.txt").write_text(cap, encoding="utf-8")
        rows.append({"id": f"synth-{len(rows):06d}", "image": f"{stem}.png", "caption": cap, "text": text,
                     "style": kind, "font_style": style, "font": font_for(style).spec.filename, "layout": layout, "ink": ink, "bg": bg["id"]})
        if len(rows) % 500 == 0:
            print(f"{len(rows)}/{args.n}")
    manifest.write(out / "train.jsonl", rows)
    print(f"wrote {len(rows)} images to {out} ({skipped} skipped for missing glyphs, "
          f"{too_small} for too-small text)")


if __name__ == "__main__":
    main()
