"""Bank of real, text-free manuscript paper patches (for placing real line crops on real paper, not a flat fill).

    python scripts/make_paper_bank.py --pages data/ext_real/pages_ext.jsonl --root data/ext_real \
        --n-pages 3000 --out data/paper_bank

Round 2 of checkpoint B placed each half-line on a flat median-colour canvas and the model learned to draw flat pink /
purple fills. Here, for each sampled page, windows from the page are kept only if they are blank paper: almost no
dark ink, little edge energy, no saturated paint (miniatures, gold rulings). Writes ``patches/NNNNNN.jpg`` (512 px) and
``bank.jsonl`` with each patch's mean colour (for colour matching to a crop's own paper).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image


def is_blank_paper(a: np.ndarray) -> bool:
    """a: float RGB window. Blank paper = no ink, low edge energy, low saturation spread."""
    lum = a @ np.array([0.299, 0.587, 0.114])
    if lum.mean() < 90:                      # dark: binding, background, painting
        return False
    if (lum < lum.mean() * 0.6).mean() > 0.002:   # ink strokes
        return False
    gx = np.abs(np.diff(lum, axis=1)).mean(); gy = np.abs(np.diff(lum, axis=0)).mean()
    if gx + gy > 5.0:                        # text, rulings, borders
        return False
    sat = a.max(-1) - a.min(-1)
    if np.percentile(sat, 99) - np.percentile(sat, 1) > 55 or (sat > 70).mean() > 0.005:   # paint, gold
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="jsonl with image paths (relative to --root)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-pages", type=int, default=3000)
    ap.add_argument("--win", type=float, default=0.18, help="window side as a fraction of the page's short side")
    ap.add_argument("--per-page", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in open(args.pages, encoding="utf-8")]
    rng.shuffle(rows)
    out = Path(args.out); (out / "patches").mkdir(parents=True, exist_ok=True)
    bank, n = [], 0
    for r in rows[: args.n_pages]:
        try:
            im = Image.open(Path(args.root) / r["image"]).convert("RGB")
        except Exception:
            continue
        a = np.asarray(im).astype(np.float32)
        h, w = a.shape[:2]
        s = int(args.win * min(h, w))
        if s < 96:
            continue
        got = 0
        for _ in range(40):
            y, x = rng.randrange(0, h - s), rng.randrange(0, w - s)
            win = a[y:y + s, x:x + s]
            if is_blank_paper(win):
                p = Image.fromarray(win.astype(np.uint8)).resize((512, 512), Image.LANCZOS)
                name = f"{n:06d}.jpg"; p.save(out / "patches" / name, quality=92)
                bank.append({"patch": f"patches/{name}", "mean": [round(float(v), 1) for v in win.reshape(-1, 3).mean(0)],
                             "src": r["image"]})
                n += 1; got += 1
                if got >= args.per_page:
                    break
    (out / "bank.jsonl").write_text("".join(json.dumps(b) + "\n" for b in bank), encoding="utf-8")
    print(f"{n} paper patches from {min(len(rows), args.n_pages)} pages -> {out}")


if __name__ == "__main__":
    main()
