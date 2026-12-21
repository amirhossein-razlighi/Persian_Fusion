"""Exact line-level ground truth from published HTR datasets -> training lines on real paper (checkpoint B data).

    python scripts/make_gt_lines.py --hpmd data/ext_real/hpmd/persian_handwritten_dataset/dataset \
        --makhzan data/ext_real/makhzan --paper-bank data/paper_bank --out data/gt_lines

* HPMD (CC BY-NC 4.0): Transkribus PAGE XML, Shekasteh / Nastaliq / Naskh, text normalised by its authors.
* OpenITI MAKHZAN (CC BY-NC-SA 4.0): ALTO v4 in one zip per document; only Persian documents with a manual
  transcription layer are used (metadata TSV).
Each line polygon's bounding box is cropped (small pad), trimmed to its ink band and placed large on real paper with
make_real_lines.place, so these lines look like the Ganjoor-derived ones. Caption names the script from the metadata.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from make_real_lines import PaperBank, place, trim_rows

SCRIPT_NAME = {"nastaliq": "Nastaliq", "shikaste": "Shekasteh", "shekasteh": "Shekasteh", "naskh": "Naskh"}
PAGE_NS = "{http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15}"
ALTO_NS = "{http://www.loc.gov/standards/alto/ns-v4#}"


def bbox(points: list[tuple[float, float]], pad: float, W: int, H: int) -> tuple[int, int, int, int]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    h = max(ys) - min(ys)
    p = pad * h
    return (max(0, int(min(xs) - p)), max(0, int(min(ys) - p)), min(W, int(max(xs) + p)), min(H, int(max(ys) + p)))


def parse_points(s: str) -> list[tuple[float, float]]:
    """PAGE 'x,y x,y ...' or ALTO 'x y x y ...' / 'x,y x,y'."""
    nums = [float(v) for v in re.split(r"[ ,]+", s.strip()) if v]
    return list(zip(nums[0::2], nums[1::2]))


def hpmd_lines(root: Path):
    import xml.etree.ElementTree as ET
    styles = {r["page"]: r["style"] for r in csv.DictReader(open(root.parent / "dataset.csv"))} \
        if (root.parent / "dataset.csv").exists() else {}
    for xml in sorted(root.glob("*/*.xml")):
        img = xml.with_suffix(".jpg")
        if not img.exists():
            continue
        t = ET.parse(xml)
        for tl in t.iter(PAGE_NS + "TextLine"):
            c = tl.find(PAGE_NS + "Coords"); u = tl.find(f"{PAGE_NS}TextEquiv/{PAGE_NS}Unicode")
            if c is None or u is None or not (u.text or "").strip():
                continue
            yield {"img": img, "points": parse_points(c.get("points")), "text": u.text.strip(),
                   "script": styles.get(xml.stem, "nastaliq"), "source": "hpmd", "doc": xml.stem}


def makhzan_lines(root: Path):
    import xml.etree.ElementTree as ET
    meta = list(csv.DictReader(open(next(root.glob("*Metadata*.tsv")), encoding="utf-8"), delimiter="\t"))
    keep = {(r["Doc ID"], r["Doc Part ID"]): r for r in meta
            if r["Language"] == "Persian" and r["Transcription Layer Name"] == "manual"}
    docs = sorted({d for d, _ in keep})
    z = zipfile.ZipFile(next(root.glob("*Data*.zip")))
    for d in docs:
        inner = zipfile.ZipFile(io.BytesIO(z.read(f"Doc{d}.zip")))
        names = set(inner.namelist())
        for x in sorted(n for n in names if n.endswith(".xml")):
            part = Path(x).stem.split("_")[-1]
            if (d, part) not in keep:
                continue
            jpg = x[:-4] + ".jpg"
            if jpg not in names:
                continue
            t = ET.fromstring(inner.read(x))
            img = Image.open(io.BytesIO(inner.read(jpg))).convert("RGB")
            for tl in t.iter(ALTO_NS + "TextLine"):
                text = " ".join(s.get("CONTENT", "") for s in tl.iter(ALTO_NS + "String")).strip()
                poly = tl.find(f"{ALTO_NS}Shape/{ALTO_NS}Polygon")
                if not text or poly is None:
                    continue
                yield {"img": img, "points": parse_points(poly.get("POINTS")), "text": text,
                       "script": keep[(d, part)]["Script"], "source": "makhzan", "doc": f"{d}_{part}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hpmd", default=None)
    ap.add_argument("--makhzan", default=None)
    ap.add_argument("--paper-bank", default=None)
    ap.add_argument("--min-chars", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed); bank = PaperBank(args.paper_bank)
    gens = ([hpmd_lines(Path(args.hpmd))] if args.hpmd else []) + ([makhzan_lines(Path(args.makhzan))] if args.makhzan else [])
    rows, i, cache = [], 0, {}
    for g in gens:
        for L in g:
            if len(L["text"].replace(" ", "")) < args.min_chars:
                continue
            im = L["img"] if isinstance(L["img"], Image.Image) else cache.setdefault(L["img"], Image.open(L["img"]).convert("RGB"))
            if len(cache) > 4:
                cache.pop(next(iter(cache)))
            b = bbox(L["points"], 0.15, im.width, im.height)
            if b[2] - b[0] < 40 or b[3] - b[1] < 12:
                continue
            a = np.asarray(im.crop(b)).astype(np.float32)
            y0, y1 = trim_rows(a)
            img, paper = place(a[y0:y1], rng, bank)
            script = SCRIPT_NAME.get(L["script"].lower(), "Nastaliq")
            cap = (f"A line of Persian calligraphy from an old manuscript. The calligraphy is {script} in black ink on "
                   f"{paper} paper, in a single line. It reads exactly, in Persian: «{L['text']}»")
            name = f"{i:06d}"; i += 1
            img.save(out / "img" / f"{name}.png"); (out / "img" / f"{name}.txt").write_text(cap, encoding="utf-8")
            rows.append({"id": f"gt-{name}", "image": f"img/{name}.png", "caption": cap, "text": L["text"],
                         "source": L["source"], "doc": L["doc"], "script": script, "width": img.width, "height": img.height})
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    from collections import Counter
    print(f"{len(rows)} lines -> {out}", Counter((r["source"], r["script"]) for r in rows))


if __name__ == "__main__":
    main()
