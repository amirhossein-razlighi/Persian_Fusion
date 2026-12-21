"""Render the seed texts in every installed style -> images + manifest.jsonl.

    uv run python scripts/render_seed.py --out outputs/renders

These clean renders serve two purposes: conditioning images for the model, and
an OCR calibration set (OCR error on clean renders is the floor any generated
image can reach).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from persian_fusion import fonts, manifest, render
from persian_fusion.fonts import REPO_ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default=str(REPO_ROOT / "data/seed_texts.jsonl"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/renders"))
    ap.add_argument("--styles", nargs="*", default=None, help="default: all installed")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    args = ap.parse_args()

    out = Path(args.out)
    styles = args.styles or fonts.available_styles()
    records = []
    for item in manifest.read(args.texts):
        layout = "beyt" if item["text"].count("\n") == 1 else "stack"
        for style in styles:
            font = fonts.resolve(style)
            miss = render.missing_chars(item["text"], font)
            if miss:
                print(f"skip  {item['id']} / {style}: {font.path.name} lacks {miss}")
                continue
            # Single-line beyts are wide, so render them on a wide canvas.
            h = args.height // 2 if layout == "beyt" else args.height
            img = render.render(item["text"], style, width=args.width, height=h, layout=layout)
            rel = f"{style}/{item['id']}.png"
            render.save(img, out / rel)
            records.append(
                {**item, "image": rel, "style": style, "font": font.path.name, "layout": layout}
            )
    manifest.write(out / "manifest.jsonl", records)
    print(f"wrote {len(records)} images to {out} (styles: {', '.join(styles)})")


if __name__ == "__main__":
    main()
