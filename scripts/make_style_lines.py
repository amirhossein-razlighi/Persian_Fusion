"""Style-only real manuscript lines (no text label) for checkpoint B's curriculum.

    python scripts/make_style_lines.py --pages data/ext_real/pages_ext.jsonl --root data/ext_real \
        --paper-bank data/paper_bank --per-item 30 --out data/style_lines

The external pages (Chester Beatty, Commons, Cleveland, Smithsonian) have no reliable line text (the pilot's line
matching was ~50-60 % correct), but they carry dozens of hands, papers and illuminations. Rows are found with the
classical ink-profile detector, filtered (aspect, ink density, no paint), trimmed and placed on real paper like the
labelled lines. The caption describes only the look and never claims words; training gives these samples no
text-region weight, so they teach style, not spelling.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from localize_text import detect_classical  # noqa: E402
from make_real_lines import PaperBank, ink_mask, place, trim_rows  # noqa: E402


def good_row(a: np.ndarray) -> bool:
    h, w = a.shape[:2]
    if h < 20 or not 2.0 <= w / h <= 14:
        return False
    ink = ink_mask(a).mean()
    if not 0.04 <= ink <= 0.35:
        return False
    sat = a.max(-1) - a.min(-1)
    return (sat > 90).mean() < 0.08   # paintings / heavy illumination


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--paper-bank", default=None)
    ap.add_argument("--per-item", type=int, default=30, help="max rows per manuscript/item")
    ap.add_argument("--per-page", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rnd = random.Random(args.seed); rng = np.random.default_rng(args.seed); bank = PaperBank(args.paper_bank)
    pages = [json.loads(l) for l in open(args.pages, encoding="utf-8")]
    rnd.shuffle(pages)
    out = Path(args.out); (out / "img").mkdir(parents=True, exist_ok=True)
    rows, per_item, i = [], {}, 0
    for r in pages:
        if per_item.get(r["artifact"], 0) >= args.per_item:
            continue
        try:
            full = Image.open(Path(args.root) / r["image"]).convert("RGB")
        except Exception:
            continue
        small = full.copy(); small.thumbnail((1600, 1600)); f = full.width / small.width
        boxes = detect_classical(small); rnd.shuffle(boxes)
        got = 0
        for b in boxes:
            pad = int(0.15 * (b[3] - b[1]))
            a = np.asarray(full.crop((max(0, int((b[0] - pad) * f)), max(0, int((b[1] - pad) * f)),
                                      min(full.width, int((b[2] + pad) * f)), min(full.height, int((b[3] + pad) * f))))
                           ).astype(np.float32)
            y0, y1 = trim_rows(a); a = a[y0:y1]
            if not good_row(a):
                continue
            img, paper = place(a, rng, bank)
            cap = (f"A line of Persian calligraphy from an old manuscript, in black ink on {paper} paper, in a single "
                   f"line, written by a classical scribe.")
            name = f"{i:06d}"; i += 1
            img.save(out / "img" / f"{name}.png"); (out / "img" / f"{name}.txt").write_text(cap, encoding="utf-8")
            rows.append({"id": f"st-{name}", "image": f"img/{name}.png", "caption": cap, "text": None, "style_only": True,
                         "artifact": r["artifact"], "page": r["id"], "width": img.width, "height": img.height})
            per_item[r["artifact"]] = per_item.get(r["artifact"], 0) + 1
            got += 1
            if got >= args.per_page or per_item[r["artifact"]] >= args.per_item:
                break
    (out / "train.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(f"{len(rows)} style rows from {len(per_item)} items -> {out}")


if __name__ == "__main__":
    main()
