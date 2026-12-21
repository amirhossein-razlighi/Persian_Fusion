"""Stage 6 data: manuscript excerpt blocks from Stage 5 line pairs.

    python scripts/make_real_blocks.py data/real_lines/run1 --pages data/ganjoor/pages_all_downloaded.jsonl \
        --out data/real_v1

Stage 5 crops are single lines (median aspect ~8.6:1), far wider than any bucket the model is used to. Here
vertically adjacent accepted lines of the same page column are joined into blocks of up to ``--max-lines`` lines
(aspect ~1.5-3:1), cut from the full-resolution scan with a margin, so each image looks like a manuscript excerpt.
The caption lists every line's exact Ganjoor text in reading order, in the synth caption style. Lines shorter than
``--min-line-px`` (full-resolution px) are dropped. Writes ``img/NNNNNN.png`` + ``.txt`` captions and ``train.jsonl``.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image


def caption(lines: list[str], hand: str | None) -> str:
    halves = [h for ln in lines for h in ln.split("\n") if h.strip()]
    quoted = " ".join(f"«{h}»" for h in halves)
    n = len(halves)
    layout = "as one verse, its two half-lines side by side" if n == 2 and len(lines) == 1 else \
        f"in {len(lines)} lines" if len(lines) > 1 else "in a single line"
    return (f"An excerpt of a Persian manuscript page with handwritten calligraphy. The calligraphy is Nastaliq in "
            f"black ink on aged paper, {layout}. It reads exactly, in Persian, as {n} half-lines: {quoted}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="Stage 5 output dir with pairs*.jsonl")
    ap.add_argument("--pages", required=True, help="page manifest the run used (image paths relative to it)")
    ap.add_argument("--max-lines", type=int, default=3)
    ap.add_argument("--min-line-px", type=int, default=80)
    ap.add_argument("--max-side", type=int, default=1600, help="detection copy size used by localize_text")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pm = Path(args.pages)
    pages = {json.loads(l)["id"]: json.loads(l) for l in open(pm, encoding="utf-8")}
    files = [f for f in sorted(glob.glob(f"{args.run_dir}/pairs*.jsonl")) if ".partial." not in f]  # partial = in-progress copies
    pairs = [json.loads(l) for f in files for l in open(f, encoding="utf-8")]
    keys = {(p["page"], tuple(p["box"])) for p in pairs}
    if len(keys) != len(pairs):
        raise SystemExit(f"duplicate pairs across {files}")
    by_page = defaultdict(list)
    for p in pairs:
        by_page[p["page"]].append(p)
    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows, dropped_small = [], 0
    for pid, ps in sorted(by_page.items()):
        pg = pages[pid]
        full = Image.open(pm.parent / pg["image"]).convert("RGB")
        f = max(full.size) / args.max_side if max(full.size) > args.max_side else 1.0  # box coords are on the 1600 copy
        ps = sorted(ps, key=lambda p: (p["box"][1], -p["box"][2]))
        hs = sorted(p["box"][3] - p["box"][1] for p in ps)
        med_h = hs[len(hs) // 2]
        blocks, cur = [], []
        for p in ps:
            if (p["box"][3] - p["box"][1]) * f < args.min_line_px:
                dropped_small += 1
                continue
            if cur:
                last = cur[-1]["box"]
                b = p["box"]
                ov = min(last[2], b[2]) - max(last[0], b[0])
                same_col = ov > 0.5 * min(last[2] - last[0], b[2] - b[0])
                close = b[1] - last[3] < 1.5 * med_h
                if not (same_col and close) or len(cur) >= args.max_lines:
                    blocks.append(cur); cur = []
            cur.append(p)
        if cur:
            blocks.append(cur)
        for blk in blocks:
            x0 = min(p["box"][0] for p in blk); y0 = min(p["box"][1] for p in blk)
            x1 = max(p["box"][2] for p in blk); y1 = max(p["box"][3] for p in blk)
            m = 0.25 * med_h
            crop = full.crop((max(0, int((x0 - m) * f)), max(0, int((y0 - m) * f)),
                              min(full.width, int((x1 + m) * f)), min(full.height, int((y1 + m) * f))))
            lines = [p["text"] for p in blk]
            n = len(rows); stem = f"img/{n:06d}"
            crop.save(out / f"{stem}.png")
            cap = caption(lines, pg.get("hand"))
            (out / f"{stem}.txt").write_text(cap, encoding="utf-8")
            rows.append({"id": f"real-{n:06d}", "image": f"{stem}.png", "caption": cap, "text": "\n".join(lines),
                         "lines": len(blk), "page": pid, "artifact": pg["artifact"], "hand": pg.get("hand"),
                         "max_line_cer": max(p["cer"] for p in blk), "style": "manuscript", "font_style": "nastaliq",
                         "width": crop.width, "height": crop.height})
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    from collections import Counter
    import statistics
    asp = [r["width"] / r["height"] for r in rows]
    print(f"{len(pairs)} pairs -> {len(rows)} blocks ({dropped_small} lines < {args.min_line_px} px dropped); "
          f"lines per block {dict(Counter(r['lines'] for r in rows))}; aspect median {statistics.median(asp):.2f}; "
          f"artifacts {dict(Counter(r['artifact'] for r in rows))}")


if __name__ == "__main__":
    main()
