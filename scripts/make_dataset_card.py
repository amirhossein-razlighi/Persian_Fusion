"""Write the Hugging Face dataset card (README.md) for the built dataset: YAML configs, gating, per-config licence and
row counts, usage, and the per-manuscript credit table from the licence audit.

    python scripts/make_dataset_card.py --dataset release/dataset --licences data/manuscript_licences.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_hf_dataset import clean_licence  # noqa: E402

REPO = "AmirHossein-razlighi/persian-fusion-data"
CONFIGS = [
    ("synthetic_print", "CC BY 4.0", "Printed Persian words, phrases and lines rendered with OFL fonts in many inks, on "
     "plain colours or blank paper, with two captions (plain, and with the letters in their joined shapes). Training data of checkpoint A."),
    ("synthetic_calligraphy", "CC BY 4.0", "Calligraphic lines of classical Persian poetry rendered with OFL fonts on "
     "paper textures cut from public-domain / CC0 manuscript scans."),
    ("manuscript_lines", "per row (CC0 / PD / CC BY-NC)", "Lines cropped from digitised Persian manuscripts, each paired "
     "with the verse text it was matched to. Only manuscripts whose holders allow redistribution."),
    ("manuscript_line_refs", "CC BY-NC-SA 4.0 (text + metadata)", "The same kind of line pairs for manuscripts whose "
     "scans we may not redistribute: no image, only links to the page, the line box and the text."),
    ("hpmd_lines", "CC BY-NC 4.0", "Line crops and transcriptions derived from the Persian Historical Manuscript Dataset "
     "(HPMD), mostly Shekasteh."),
    ("makhzan_lines", "CC BY-NC-SA 4.0", "Persian line crops and transcriptions derived from OpenITI MAKHZAN."),
    ("style_lines", "per row (PD / CC0 / CC BY / CC BY-SA)", "Unlabelled calligraphy lines cropped from openly licensed "
     "museum and Wikimedia Commons images, for style learning. No text labels."),
]


def count(ds: Path, cfg: str) -> int:
    import pyarrow.parquet as pq
    return sum(pq.ParquetFile(f).metadata.num_rows for f in glob.glob(str(ds / "data" / cfg / "*.parquet")))


def size_mb(ds: Path, cfg: str) -> float:
    return sum(Path(f).stat().st_size for f in glob.glob(str(ds / "data" / cfg / "*.parquet"))) / 2**20


def size_str(mb: float) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB" if mb >= 1 else f"{mb * 1024:.0f} KB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--licences", required=True)
    args = ap.parse_args()
    ds = Path(args.dataset)
    lic = json.load(open(args.licences, encoding="utf-8"))
    present = [c for c in CONFIGS if glob.glob(str(ds / "data" / c[0] / "*.parquet"))]
    n = {c[0]: count(ds, c[0]) for c in present}
    mb = {c[0]: size_mb(ds, c[0]) for c in present}
    total = sum(n.values())
    size_cat = "100K<n<1M" if total >= 100_000 else "10K<n<100K"

    yaml = ["---", "license: cc-by-nc-sa-4.0", "language:", "- fa", "pretty_name: Persian Fusion",
            f"size_categories:", f"- {size_cat}", "task_categories:", "- text-to-image", "- image-to-text",
            "tags:", "- persian", "- farsi", "- calligraphy", "- manuscripts", "- handwritten-text-recognition",
            "- synthetic", "- poetry",
            "extra_gated_prompt: >-",
            "  This dataset is for non-commercial research. Some subsets carry their own, stricter terms",
            "  (see the licence column of each subset and each row's licence and attribution fields).",
            "  By requesting access you agree to use it only for non-commercial purposes, to credit the sources",
            "  as listed, and not to present generated calligraphy as historical manuscripts or as the work of a",
            "  real calligrapher.",
            "extra_gated_fields:", "  Name: text", "  Affiliation: text",
            "  I will use this dataset for non-commercial purposes only: checkbox",
            "  I will credit the sources listed in the dataset card: checkbox",
            "configs:"]
    for i, (c, _, _) in enumerate(present):
        yaml += [f"- config_name: {c}", "  data_files:", "  - split: train", f"    path: data/{c}/*.parquet"]
        if i == 0:
            yaml.append("  default: true")
    yaml.append("---")

    rows_md = "\n".join(f"| `{c}` | {n[c]:,} | {size_str(mb[c])} | {l} | {d} |" for c, l, d in present)
    cred = []
    for a, v in sorted(((a, v) for a, v in lic.items() if not a.startswith("_")), key=lambda kv: -kv[1].get("pairs", 0)):
        where = {"OPEN": "images", "NC": "images (non-commercial)", "RESTRICTED_OR_UNCLEAR": "links only"}[v["class"]]
        url = v.get("source_url") or ""
        if not url.startswith("http") or "t.me/" in url:
            url = f"https://museum.ganjoor.net/items/{a}"
        shelf = (v.get("shelfmark") or "").split(" - ")[0].replace("n/a (", "(")
        cred.append(f"| `{a}` | {v.get('institution') or ''} | {shelf} | {clean_licence(v.get('licence')) or ''} | "
                    f"{where} | {url} |")
    card = "\n".join(yaml) + f"""

# Persian Fusion dataset

Images of Persian text paired with the exact text they show: synthetic print and calligraphy, and real lines from
digitised manuscripts of classical Persian poetry. It was built to train image models that write **correct** Persian
(the [Persian Fusion](https://github.com/amirhossein-razlighi/Persian_Fusion) checkpoints), and it is also usable for
Persian handwritten / calligraphic text recognition.

**{total:,} rows** in {len(present)} subsets. Non-commercial research use; every row that comes from a third-party
source says where it came from and under which terms.

## Subsets

| Config | Rows | Size | Licence | Contents |
|---|---|---|---|---|
{rows_md}

## Usage

```python
from datasets import load_dataset

lines = load_dataset("{REPO}", "manuscript_lines", split="train")
row = lines[0]
row["image"]          # PIL image of one manuscript line
row["text"]           # the verse it shows (half-lines separated by a newline)
row["licence"], row["attribution"], row["source_url"]

# keep only rows whose source also allows commercial use
open_lines = lines.filter(lambda r: r["licence_class"] == "open")

# large subsets: stream instead of downloading everything
synth = load_dataset("{REPO}", "synthetic_print", split="train", streaming=True)
for ex in synth.take(3):
    print(ex["text"], ex["typeface"])
```

Access is gated: log in (`huggingface-cli login`) and accept the terms on the dataset page first.

## Fields

- **synthetic_print**: `image`, `text`, `kind` (word / phrase / line), `typeface`, `font`, `ink`, `background`,
  `caption`, `caption_letter_shapes` (the caption plus the text in Arabic presentation forms, one code point per
  letter shape).
- **synthetic_calligraphy**: `image`, `text` (half-lines separated by a newline), `layout`, `ink`, `font`, `caption`,
  `paper_texture_source`, `paper_texture_licence`.
- **manuscript_lines**: `image`, `text`, `half_lines`, `manuscript`, `page`, `institution`, `shelfmark`, `licence`,
  `licence_class` (`open` or `non-commercial`), `attribution`, `source_url` (the holding institution), `ganjoor_page_url`, `match_cer` (character error rate between
  a machine reading of the crop and the matched text; the readers are rough on calligraphy, so 0.3-0.4 is typical
  and lower means a more certain match).
- **manuscript_line_refs**: no image; `text`, `half_lines`, `manuscript`, `page`, `institution`, `source_url`,
  `ganjoor_page_url`, `page_image_url`, `box_xyxy` (in the page image downscaled to a 1600 px long side), `match_cer`.
- **hpmd_lines**, **makhzan_lines**: `image`, `text`, `script`, `document`, `polygon` (the published line polygon in
  the original page).
- **style_lines**: `image`, `source`, `item`, `title`, `licence`, `licence_class`, `attribution`,
  `source_url`. No text.

## How it was made

- **Synthetic** text is shaped with HarfBuzz and rendered with SIL OFL fonts, so the text in every image is exactly
  the label. The blank-paper backgrounds of `synthetic_print` ("light paper") are photos of empty sheets generated
  with Qwen-Image-2512 (Apache 2.0) and kept only when no text was found on them. Print texts are everyday Persian
  vocabulary; calligraphy texts are classical couplets from the Ganjoor
  corpus (ganjoor.net). A small set of test poems was held out of everything.
- **Manuscript lines**: page scans of poetry manuscripts linked from the Ganjoor museum were searched for text lines;
  each line was read by two vision-language models and matched to the poem shown on that page. Only confident matches
  were kept. A by-eye check of random pairs found about 87 % exact and most of the rest off by one word, typically a
  scribe's variant reading (for example «کعبه» for «قبله») or a word clipped at the edge. Use `match_cer` to filter.
- **HPMD / MAKHZAN lines** are crops of the published line polygons with their published transcriptions (HPMD's
  transcriptions are normalised by its authors).
- **Style lines** were found by an ink-profile line detector on openly licensed images; some are illuminations or
  margins rather than clean text.

## Licences and credit

The dataset as a whole is released under **CC BY-NC-SA 4.0**. Stricter or different upstream terms win for their
rows:

- `synthetic_print`, `synthetic_calligraphy`: our renders, CC BY 4.0 (fonts: SIL OFL; print paper backgrounds:
  generated with Qwen-Image-2512, Apache 2.0; calligraphy paper textures: public domain / CC0 scans, source in each
  row).
- `manuscript_lines`: the licence of each holding institution, in each row; a non-commercial row (e.g. British
  Library, Princeton, Bodleian, Cambridge) may only be used non-commercially. Our text pairing is CC BY-NC-SA 4.0.
- `manuscript_line_refs`: only text and metadata; the scans stay with their holders.
- `hpmd_lines`: CC BY-NC 4.0, from HPMD (github.com/saeed5959/persian_handwritten_dataset); the holding libraries'
  terms also apply.
- `makhzan_lines`: CC BY-NC-SA 4.0, from OpenITI MAKHZAN (doi: zenodo 16410106).
- `style_lines`: per row (public domain, CC0, CC BY, CC BY-SA); CC BY-SA rows stay share-alike.

### Manuscripts

| Manuscript | Holder | Shelfmark | Licence | In this dataset | Source |
|---|---|---|---|---|---|
""" + "\n".join(cred) + f"""

Chester Beatty images: CC BY 4.0, © The Trustees of the Chester Beatty Library, Dublin. Walters Art Museum: CC0.
Library of Congress: no known restrictions. University of Michigan Library (via HathiTrust): public domain.

### Takedown

If you hold rights in any image here and want it removed, open an issue at
github.com/amirhossein-razlighi/Persian_Fusion/issues and it will be removed.

## Limitations

Manuscript labels can differ from the image by a word (scribal variants) and some crops clip a word; the style subset
is noisy; Shekasteh comes almost only from HPMD; most manuscripts are Hafez, Saadi, Ferdowsi and Rumi. The synthetic
subsets use a handful of fonts, so models trained only on them learn those fonts' letter shapes.

## Citation

```bibtex
@misc{{persianfusion2026,
  title  = {{Persian Fusion: correct Persian text and calligraphy for image generation}},
  author = {{Razlighi, Amirhossein}},
  year   = {{2026}},
  url    = {{https://huggingface.co/datasets/{REPO}}}
}}
```

Please also cite HPMD and OpenITI MAKHZAN if you use those subsets.
"""
    (ds / "README.md").write_text(card, encoding="utf-8")
    print(f"card: {total:,} rows; " + ", ".join(f"{c} {n[c]:,}" for c in n))


if __name__ == "__main__":
    main()
