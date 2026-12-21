"""Build the Persian Fusion dataset as Hugging Face Parquet subsets (one config per source / licence).

    python scripts/build_hf_dataset.py --out release/dataset --licences data/manuscript_licences.json

Configs (each ``data/<config>/train-XXXXX-of-NNNNN.parquet``, images embedded as JPEG):

    synthetic_print        printed Persian words / phrases / lines rendered with OFL fonts (checkpoint A data)
    synthetic_calligraphy  calligraphic poetry lines rendered with OFL fonts on public-domain / CC0 paper textures
    manuscript_lines       line crops from digitised manuscripts whose holders allow redistribution, with the
                           Ganjoor text the line was matched to (per-row licence + attribution)
    manuscript_line_refs   the same for manuscripts we may not redistribute: no image, only links + box + text
    hpmd_lines             line crops + transcriptions from HPMD (CC BY-NC 4.0)
    makhzan_lines          Persian line crops + transcriptions from OpenITI MAKHZAN (CC BY-NC-SA 4.0)
    style_lines            unlabelled line crops from openly licensed museum / Commons pages (per-row licence)

Unlike the training copies (lines placed on paper textures of mixed provenance), released line images are plain
crops of the original page around the detected line.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

D = Path("data")


def jpeg(img: Image.Image, q: int = 92, max_side: int = 2048) -> dict:
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    b = io.BytesIO(); img.save(b, "JPEG", quality=q, optimize=True)
    return {"bytes": b.getvalue(), "path": None}


PART = {"k": 0, "n": 1}


def mine(i: int) -> bool:
    """Row/page i belongs to this worker (--part / --nparts); checked before any image work."""
    return i % PART["n"] == PART["k"]


def rows(path: Path):
    for l in open(path, encoding="utf-8"):
        if l.strip():
            yield json.loads(l)


# ---------------------------------------------------------------- synthetic
def gen_synthetic_print():
    root = D / "stage0" / "train_v2_centered"
    for i, r in enumerate(rows(root / "train.jsonl")):
        if not mine(i):
            continue
        img = root / r["image"]
        pf = img.with_suffix(".pf.txt")
        yield {"image": jpeg(Image.open(img), q=95), "text": r["text"], "kind": r["tier"],
               "typeface": r["font_style"], "font": r["font"], "ink": r["ink"], "background": r["bg"],
               "caption": r["caption"], "caption_letter_shapes": pf.read_text(encoding="utf-8") if pf.exists() else None}


def gen_synthetic_calligraphy():
    src = {json.loads(l)["id"]: json.loads(l)["src"] for l in open(D / "paper_bank" / "bg_manifest_open.jsonl")}
    lic = paper_licences()
    i = -1
    for d in sorted(glob.glob(str(D / "release" / "synth_cal_*"))):
        for r in rows(Path(d) / "train.jsonl"):
            i += 1
            if not mine(i):
                continue
            s = src.get(r["bg"], "")
            yield {"image": jpeg(Image.open(Path(d) / r["image"]), q=92), "text": r["text"], "layout": r["layout"],
                   "ink": r["ink"], "font": r["font"], "caption": r["caption"],
                   "paper_texture_source": lic.get(s, {}).get("url"), "paper_texture_licence": lic.get(s, {}).get("licence")}


def paper_licences() -> dict:
    out = {}
    for source in ("commons", "cleveland", "smithsonian", "chester_beatty"):
        f = D / "ext_real" / source / "items.jsonl"
        if not f.exists():
            continue
        items = {r["item_id"]: r for r in rows(f)}
        for p in rows(D / "ext_real" / source / "pages.jsonl"):
            it = items.get(p["item_id"], {})
            out[f"{source}/{p['path']}"] = {"licence": it.get("licence"), "url": it.get("url") or p.get("canvas_id"),
                                            "attribution": it.get("attribution"), "title": it.get("title")}
    return out


# ---------------------------------------------------------------- user-facing licence / credit strings
LICENCE_NAMES = {
    "PD-outside-UK (BL standard label; item-level statement not re-verified)":
        "Public domain outside the UK; British Library images, non-commercial use",
    "PUL no-copyright-claimed; non-commercial research use (no CC licence)":
        "No copyright claimed by Princeton University Library; non-commercial research use",
    "PDM-1.0": "Public Domain Mark 1.0", "CC0-1.0": "CC0 1.0", "CC0": "CC0 1.0",
    "CC-BY-4.0": "CC BY 4.0", "CC-BY-NC-4.0": "CC BY-NC 4.0", "PD": "Public domain",
}


def clean_licence(s: str | None) -> str | None:
    if not s:
        return s
    if s in LICENCE_NAMES:
        return LICENCE_NAMES[s]
    if s.startswith("PDM-1.0"):
        return "Public Domain Mark 1.0"
    return s


def licence_class(audit_class: str | None = None, licence: str | None = None) -> str:
    """"open" (commercial use allowed by the source) or "non-commercial"."""
    if audit_class:
        return "open" if audit_class == "OPEN" else "non-commercial"
    return "non-commercial" if licence and "NC" in licence else "open"


def clean_attribution(s: str | None, source: str | None = None) -> str | None:
    """Commons / museum credit lines without wiki markup, boilerplate or line breaks."""
    if not s:
        return s
    s = re.sub(r"\{\{.*?\}\}", " ", s, flags=re.S)
    s = re.sub(r"\{\{.*$", " ", s, flags=re.S)          # template cut off by an earlier truncation
    s = re.sub(r"This (image|file) (has been extracted from another file|was donated to Wikimedia Commons[^.]*)\.?",
               " ", s)
    s = re.sub(r"\s+", " ", s).strip(" /;,")
    if len(s) > 300:
        s = s[:297].rsplit(" ", 1)[0] + "..."
    if source == "commons" and "Commons" not in s:
        s = f"{s} (via Wikimedia Commons)" if s else "Wikimedia Commons"
    return s


# ---------------------------------------------------------------- manuscripts (Ganjoor-linked)
def _manuscript_pairs(lic: dict, want: set[str]):
    pages = {r["id"]: r for r in rows(D / "ganjoor" / "pages_all_downloaded.jsonl")}
    for run in ("run1", "run2"):
        for f in sorted(glob.glob(str(D / "real_lines" / run / "pairs_shard*.jsonl"))):
            if ".partial." in f:
                continue
            for p in rows(Path(f)):
                L = lic.get(p["artifact"])
                if not L or L["class"] not in want:
                    continue
                pg = pages.get(p["page"], {})
                halves = [h for h in p["text"].split("\n") if h]
                yield p, pg, L, halves, Path(D / "real_lines" / run)


def gen_manuscript_lines(lic: dict):
    for p, pg, L, halves, run in _manuscript_pairs(lic, {"OPEN", "NC"}):
        yield {"image": jpeg(Image.open(run / p["crop"])), "text": "\n".join(halves), "half_lines": halves,
               "manuscript": p["artifact"], "page": p["page"], "institution": L.get("institution"),
               "shelfmark": L.get("shelfmark"), "licence": clean_licence(L.get("licence")),
               "licence_class": licence_class(L["class"]), "attribution": L.get("attribution"),
               "source_url": L.get("source_url"), "ganjoor_page_url": pg.get("page_url"),
               "match_cer": p["cer"]}


def gen_manuscript_line_refs(lic: dict):
    for p, pg, L, halves, run in _manuscript_pairs(lic, {"RESTRICTED_OR_UNCLEAR"}):
        yield {"text": "\n".join(halves), "half_lines": halves, "manuscript": p["artifact"], "page": p["page"],
               "institution": L.get("institution"), "source_url": L.get("source_url"),
               "ganjoor_page_url": pg.get("page_url"), "page_image_url": pg.get("image_url"),
               "box_xyxy": p["box"], "box_note": "pixels of the page image downscaled to a 1600 px long side",
               "match_cer": p["cer"]}


# ---------------------------------------------------------------- HTR datasets
SCRIPT_NAMES = {"shikaste": "shekasteh"}  # MAKHZAN and HPMD spell the script differently

def gen_htr(source: str):
    from make_gt_lines import bbox, hpmd_lines, makhzan_lines
    it = hpmd_lines(D / "ext_real" / "hpmd" / "persian_handwritten_dataset" / "dataset") if source == "hpmd" \
        else makhzan_lines(D / "ext_real" / "makhzan")
    cache = {}
    for L in it:
        if len(L["text"].replace(" ", "")) < 4:
            continue
        im = L["img"] if isinstance(L["img"], Image.Image) else cache.setdefault(L["img"], Image.open(L["img"]).convert("RGB"))
        if len(cache) > 4:
            cache.pop(next(iter(cache)))
        b = bbox(L["points"], 0.15, im.width, im.height)
        if b[2] - b[0] < 40 or b[3] - b[1] < 12:
            continue
        # the published line polygons are already tight: crop their box (+15 % pad), no further trimming
        yield {"image": jpeg(im.crop(b)), "text": L["text"], "script": SCRIPT_NAMES.get(L["script"], L["script"]),
               "document": L["doc"], "polygon": [list(map(float, xy)) for xy in L["points"]]}


# ---------------------------------------------------------------- style lines (no text)
OPEN_STYLE = {"CC0", "CC0 1.0", "Public domain", "PD", "CC BY 4.0", "CC BY 3.0", "CC BY 2.0", "CC BY-SA 4.0",
              "CC BY-SA 3.0", "CC BY-SA 2.5", "CC BY-SA 2.0"}


def gen_style_lines(lic: dict, per_item: int = 30):
    from localize_text import detect_classical
    from make_real_lines import trim_rows
    from make_style_lines import good_row
    pl = paper_licences()
    cb_open = lic.get("_chester_beatty", {}).get("class") == "OPEN"
    counts = {}
    for i, r in enumerate(rows(D / "ext_real" / "pages_ext.jsonl")):
        if not mine(i):
            continue
        info = pl.get(r["image"], {})
        licence = "CC BY 4.0" if r["source"] == "chester_beatty" and cb_open else info.get("licence")
        if licence not in OPEN_STYLE or counts.get(r["artifact"], 0) >= per_item:
            continue
        try:
            full = Image.open(D / "ext_real" / r["image"]).convert("RGB")
        except Exception:
            continue
        small = full.copy(); small.thumbnail((1600, 1600)); f = full.width / small.width
        for b in detect_classical(small)[:3]:
            pad = int(0.15 * (b[3] - b[1]))
            a = np.asarray(full.crop((max(0, int((b[0] - pad) * f)), max(0, int((b[1] - pad) * f)),
                                      min(full.width, int((b[2] + pad) * f)), min(full.height, int((b[3] + pad) * f)))))
            y0, y1 = trim_rows(a.astype(np.float32))
            a = a[y0:y1]
            if not good_row(a.astype(np.float32)):
                continue
            counts[r["artifact"]] = counts.get(r["artifact"], 0) + 1
            yield {"image": jpeg(Image.fromarray(a)), "source": r["source"], "item": r["artifact"].split(":", 1)[-1],
                   "title": info.get("title"), "licence": clean_licence(licence), "licence_class": licence_class(licence=licence),
                   "attribution": clean_attribution(info.get("attribution"), r["source"]),
                   "source_url": info.get("url")}


# ---------------------------------------------------------------- metadata-only fix of a built config
def relabel(name: str, out: Path, lic: dict) -> None:
    """Re-apply the licence / credit cleaners to an already built config without re-encoding its images."""
    import datasets as hf
    cls = {a: v["class"] for a, v in lic.items() if not a.startswith("_")}

    def fix(r):
        if name in ("hpmd_lines", "makhzan_lines"):
            r["script"] = SCRIPT_NAMES.get(r["script"], r["script"])
        elif name == "manuscript_lines":
            r["licence"] = clean_licence(lic[r["manuscript"]]["licence"])
            r["licence_class"] = licence_class(cls[r["manuscript"]])
        else:
            raw = {v: k for k, v in LICENCE_NAMES.items()}.get(r["licence"], r["licence"])
            r["licence"] = clean_licence(raw)
            r["licence_class"] = licence_class(licence=raw)
            r["attribution"] = clean_attribution(r["attribution"], r["source"])
        return r

    feats = FEATURES[name].copy()
    feats["image"] = hf.Image(decode=False)
    for f in sorted((out / "data" / name).glob("*.parquet")):
        ds = hf.Dataset.from_parquet(str(f), cache_dir=str(Path("cache") / f"hf_relabel_{name}"))
        cols = [c for c in ds.column_names if c != "image"]
        if "licence_class" in feats and "licence_class" not in ds.column_names:
            ds = ds.add_column("licence_class", [""] * len(ds))
        ds = ds.cast_column("image", hf.Image(decode=False))
        ds = ds.map(fix, features=feats, desc=f.name).select_columns(list(feats))
        ds.cast(FEATURES[name]).to_parquet(str(f) + ".tmp")
        os.replace(str(f) + ".tmp", f)
        print(f"relabelled {f.name}: {len(ds)} rows ({len(cols)} fields)", flush=True)


# ---------------------------------------------------------------- writer
def write(name: str, gen, out: Path, shard_rows: int, limit: int = 0, part: int = 0, nparts: int = 1):
    import itertools

    import datasets as hf
    g = (lambda: itertools.islice(gen(), limit)) if limit else gen  # parts are selected inside the generators
    # one cache dir per config/part: parallel workers must not share the generator cache
    ds = hf.Dataset.from_generator(g, features=FEATURES[name],
                                   cache_dir=str(Path("cache") / f"hf_build_{name}_{part}_{limit}"))
    n = max(1, -(-len(ds) // shard_rows))
    d = out / "data" / name; d.mkdir(parents=True, exist_ok=True)
    tag = f"p{part}-" if nparts > 1 else ""
    for i in range(n):
        ds.shard(n, i, contiguous=True).to_parquet(str(d / f"train-{tag}{i:05d}-of-{n:05d}.parquet"))
    print(f"{name}: {len(ds)} rows, {n} shards", flush=True)
    return len(ds)


def features():
    import datasets as hf
    S, I, F, Seq = hf.Value("string"), hf.Image(), hf.Value("float32"), hf.Sequence
    return {
        "synthetic_print": hf.Features({"image": I, "text": S, "kind": S, "typeface": S, "font": S, "ink": S,
                                        "background": S, "caption": S, "caption_letter_shapes": S}),
        "synthetic_calligraphy": hf.Features({"image": I, "text": S, "layout": S, "ink": S, "font": S, "caption": S,
                                              "paper_texture_source": S, "paper_texture_licence": S}),
        "manuscript_lines": hf.Features({"image": I, "text": S, "half_lines": Seq(S), "manuscript": S, "page": S,
                                         "institution": S, "shelfmark": S, "licence": S, "licence_class": S, "attribution": S,
                                         "source_url": S, "ganjoor_page_url": S, "match_cer": F}),
        "manuscript_line_refs": hf.Features({"text": S, "half_lines": Seq(S), "manuscript": S, "page": S,
                                             "institution": S, "source_url": S, "ganjoor_page_url": S,
                                             "page_image_url": S, "box_xyxy": Seq(hf.Value("int32")), "box_note": S,
                                             "match_cer": F}),
        "hpmd_lines": hf.Features({"image": I, "text": S, "script": S, "document": S, "polygon": Seq(Seq(F))}),
        "makhzan_lines": hf.Features({"image": I, "text": S, "script": S, "document": S, "polygon": Seq(Seq(F))}),
        "style_lines": hf.Features({"image": I, "source": S, "item": S, "title": S, "licence": S, "licence_class": S,
                                    "attribution": S,
                                    "source_url": S}),
    }


FEATURES: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--licences", required=True, help="manuscript_licences.json from the licence audit")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--shard-rows", type=int, default=2500)
    ap.add_argument("--limit", type=int, default=0, help="rows per config (0 = all); for quick tests")
    ap.add_argument("--part", type=int, default=0, help="this worker's part (rows i with i %% nparts == part)")
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--relabel", action="store_true", help="only rewrite licence / credit fields of built configs")
    args = ap.parse_args()
    FEATURES.update(features())
    PART.update(k=args.part, n=args.nparts)
    lic = json.load(open(args.licences, encoding="utf-8"))
    gens = {
        "synthetic_print": gen_synthetic_print,
        "synthetic_calligraphy": gen_synthetic_calligraphy,
        "manuscript_lines": lambda: gen_manuscript_lines(lic),
        "manuscript_line_refs": lambda: gen_manuscript_line_refs(lic),
        "hpmd_lines": lambda: gen_htr("hpmd"),
        "makhzan_lines": lambda: gen_htr("makhzan"),
        "style_lines": lambda: gen_style_lines(lic),
    }
    out = Path(args.out)
    if args.relabel:
        for name in args.configs or ["manuscript_lines", "style_lines", "makhzan_lines"]:
            relabel(name, out, lic)
        return
    counts = {}
    for name in args.configs or list(gens):
        counts[name] = write(name, gens[name], out, args.shard_rows, args.limit, args.part, args.nparts)
    tag = "_".join(args.configs) if args.configs else "all"
    (out / f"counts_{tag}_p{args.part}.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
