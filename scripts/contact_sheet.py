"""Tile the images of one or more manifests into a labelled contact sheet.

    python scripts/contact_sheet.py run1/manifest.scored.X.jsonl run2/manifest.scored.X.jsonl \
        --by prompt_id --out bench_sheet.jpg

With several manifests, every row is one prompt (``--by`` key) and every
column is a manifest (e.g. a model), so models are compared side by side.
Labels show the manifest's folder name and the CER when scored. Output is a
JPEG small enough to view anywhere (``--cell`` px per image).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from persian_fusion import manifest


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--by", default="prompt_id", help="row key (records sharing it go in one row)")
    ap.add_argument("--seed", type=int, default=None, help="only this seed (default: first record per row)")
    ap.add_argument("--labels", nargs="*", default=None, help="column labels (default: manifest folder names)")
    ap.add_argument("--cell", type=int, default=384)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cols = []
    for ci, m in enumerate(args.manifests):
        path = Path(m)
        recs = OrderedDict()
        for r in manifest.read(path):
            if args.seed is not None and r.get("seed") != args.seed:
                continue
            recs.setdefault(r.get(args.by, r["id"]), r)
        label = (args.labels[ci] if args.labels and ci < len(args.labels)
                 else path.parent.name if path.parent.name not in ("", ".") else path.stem)
        cols.append((label, path.parent, recs))
    keys = list(OrderedDict.fromkeys(k for _, _, recs in cols for k in recs))

    cell, pad, head = args.cell, 6, 28
    lab = 22
    W = pad + len(cols) * (cell + pad) + 60
    H = head + len(keys) * (cell + lab + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    f, fs = _font(16), _font(13)
    for j, (label, _, _) in enumerate(cols):
        d.text((60 + pad + j * (cell + pad), 6), label[:40], fill="black", font=f)
    for i, k in enumerate(keys):
        y = head + i * (cell + lab + pad)
        d.text((4, y + cell // 2), str(k)[:7], fill="black", font=f)
        for j, (_, root, recs) in enumerate(cols):
            x = 60 + pad + j * (cell + pad)
            r = recs.get(k)
            if r is None:
                continue
            im = Image.open(root / r["image"]).convert("RGB")
            im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
            info = f"cer {r['cer']:.2f}" if "cer" in r else ""
            d.text((x, y + cell + 3), info, fill="crimson", font=fs)
    sheet.save(args.out, quality=85)
    print(f"{len(keys)} rows x {len(cols)} cols -> {args.out} ({W}x{H})")


if __name__ == "__main__":
    main()
