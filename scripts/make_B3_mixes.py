"""Checkpoint B round 3: curriculum stage mixes + a simple-mix baseline, with text masks and source prefixes.

    python scripts/make_B3_mixes.py --out data/B3

Sources (file-name prefix = source letter read by the trainer's --pf_source_weights):
  r  realC_lines   cleaned Ganjoor manuscript half-lines (labels can be off by a word or a letter)
  g  gt_lines      HPMD / MAKHZAN exact line transcriptions (minus the reader's held-out manuscripts)
  s  synthC_nast   synthetic Nastaliq on real paper (exact)
  t  style_lines   style-only rows, caption claims no text (no mask -> no text area)
Each mix gets img/ (symlinks to the image and its .txt caption) and masks/ (ink mask PNGs, same names) and train.jsonl.
Lines whose text is a half-line of the held-out test poems (probe_calligB) are dropped everywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from make_real_lines import ink_mask

MIXES = {  # name: {source: count}
    "S1_style": {"r": 4000, "t": 2400, "s": 1600},
    "S2_letters": {"s": 8400, "r": 2400, "g": 1200},
    "S3_polish": {"s": 2400, "r": 2000, "g": 1000, "t": 600},
    "BASE": {"s": 6000, "r": 3600, "g": 1800, "t": 600},
}
MIXES_LONG = {"BL": {"s": 30000, "r": 10638, "g": 4881, "t": 2000}}  # long run: all clean data, simple mix


def load(src_dir: Path, exclude_ids: set[str]) -> list[dict]:
    rows = [json.loads(l) for l in open(src_dir / "train.jsonl", encoding="utf-8")]
    return [{**r, "_dir": str(src_dir)} for r in rows if r["id"] not in exclude_ids]


def mask_for(img_path: Path, cache: Path) -> Path:
    out = cache / (img_path.parent.parent.name + "__" + img_path.stem + ".png")
    if not out.exists():
        a = np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32)
        Image.fromarray((ink_mask(a) * 255).astype(np.uint8)).save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--heldout", default=None, help="probe_calligB.jsonl (texts never trained on)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--long", action="store_true", help="build the long-run mix (MIXES_LONG) + 4 contiguous shard dirs")
    args = ap.parse_args()
    D = Path(args.data).resolve()
    held = set()
    if args.heldout:
        for l in open(args.heldout, encoding="utf-8"):
            held |= {h.strip() for h in json.loads(l)["text"].split("\n")}
    gt_val = {json.loads(l)["id"] for l in open(D / "gt_lines" / "val.jsonl", encoding="utf-8")}
    src = {
        "r": load(D / "realC_lines", set()),
        "g": load(D / "gt_lines", gt_val),
        "s": [r for k in range(3) for r in load(D / f"synthC_nast_{k}", set())],
        "t": load(D / "style_lines", set()),
    }
    for k in src:
        before = len(src[k])
        src[k] = [r for r in src[k] if not (r.get("text") and any(h.strip() in held for h in r["text"].split("\n")))]
        print(f"{k}: {len(src[k])} rows ({before - len(src[k])} dropped as held-out test text)")
    cache = Path(args.out).resolve() / "_maskcache"; cache.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for name, spec in (MIXES_LONG if args.long else MIXES).items():
        out = Path(args.out) / name
        (out / "img").mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(exist_ok=True)
        rows = []
        for k, n in spec.items():
            pick = rng.sample(src[k], min(n, len(src[k])))
            for r in pick:
                img = Path(r["_dir"]) / r["image"]
                stem = f"{k}{Path(r['_dir']).name}_{img.stem}"
                for ext in (".png", ".txt"):
                    d = out / "img" / f"{stem}{ext}"
                    if not d.exists():
                        os.symlink(img.with_suffix(ext), d)
                if k != "t" and not args.long:  # the long run uses the plain loss: no masks needed
                    m = out / "masks" / f"{stem}.png"
                    if not m.exists():
                        os.symlink(mask_for(img, cache), m)
                rows.append({**{kk: v for kk, v in r.items() if kk != "_dir"}, "image": f"img/{stem}.png", "source": k})
        (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(name, len(rows), {k: sum(r["source"] == k for r in rows) for k in spec})
        if args.long:  # contiguous chunks of the sorted image list, for 4 parallel embedding-cache jobs + merge
            names = sorted(f.stem for f in (out / "img").glob("*.png"))
            q = (len(names) + 3) // 4
            for j in range(4):
                sd = Path(args.out) / f"{name}_q{j}" / "img"; sd.mkdir(parents=True, exist_ok=True)
                for n in names[j * q:(j + 1) * q]:
                    for ext in (".png", ".txt"):
                        d = sd / f"{n}{ext}"
                        if not d.exists():
                            os.symlink(os.readlink(out / "img" / f"{n}{ext}"), d)


if __name__ == "__main__":
    main()
