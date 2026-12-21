"""Build manifests from Ganjoor: verse texts, manuscript text pages, illustrated pages.

    # verse corpus (for prompts / synthetic renders)
    python scripts/build_ganjoor.py texts --cat /hafez/ghazal /saadi/divan/ghazals --out data/ganjoor/texts.jsonl
    # manuscript pages linked to those poems (real calligraphy + exact text)
    python scripts/build_ganjoor.py pages --cat /hafez/ghazal --out data/ganjoor/pages_hafez.jsonl
    # every illustrated page (نگاره) in the museum, with the poems on it
    python scripts/build_ganjoor.py illustrated --out data/ganjoor/illustrated.jsonl

Manifests hold URLs and metadata only. Fetch images with
``scripts/download_images.py``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from persian_fusion import manifest
from persian_fusion.ganjoor import Ganjoor

_HAND = re.compile(r"به خط\s+([^،,»]+)")


def _poem_urls(g: Ganjoor, cats: list[str], limit: int | None) -> list[str]:
    """Poem urls under each section, recursing into nested sub-sections
    (Masnavi daftars, Shahnameh stories, Khamseh books, Bustan babs, ...)."""
    urls: list[str] = []
    seen: set[str] = set()

    def walk(cat: str) -> None:
        cat = cat.rstrip("/")
        if cat in seen or (limit and len(urls) >= limit):
            return
        seen.add(cat)
        c = g.category(cat)["cat"]
        urls.extend(f"{cat}/{p['urlSlug']}" for p in c.get("poems") or [])
        for child in c.get("children") or []:
            walk(child["fullUrl"])

    for cat in cats:
        walk(cat)
    return urls[:limit] if limit else urls


def cmd_texts(g: Ganjoor, args) -> list[dict]:
    rows = []
    for url in _poem_urls(g, args.cat, args.limit):
        p = g.poem(url)
        for c in p.couplets:
            rows.append({
                "id": f"{p.url.strip('/').replace('/', '-')}-c{c.index}",
                "text": c.text, "poet": p.poet_slug, "poem_url": p.url, "title": p.title,
            })
        print(f"{len(rows):>7}  {url}", file=sys.stderr)
    return rows


def cmd_pages(g: Ganjoor, args) -> list[dict]:
    pages: dict[str, dict] = {}
    for url in _poem_urls(g, args.cat, args.limit):
        p = g.poem(url)
        for ref in g.poem_images(p.id):
            key = f"{ref.artifact}/{ref.item}"
            rec = pages.setdefault(key, {
                "id": key.replace("/", "-"), "kind": "manuscript-text", "artifact": ref.artifact,
                "item": ref.item, "image_url": ref.original_url, "image_url_norm": ref.image_url,
                "page_url": ref.page_url, "source_title": ref.alt_text,
                "hand": (m.group(1).strip() if (m := _HAND.search(ref.alt_text)) else ""),
                "poems": [],
            })
            rec["poems"].append({"url": p.url, "title": p.title, "is_text_source": ref.is_text_source,
                                 "couplets": [c.misras for c in p.couplets]})
        print(f"{len(pages):>7} pages  {url}", file=sys.stderr)
    return list(pages.values())


def cmd_illustrated(g: Ganjoor, args) -> list[dict]:
    rows = []
    arts = g.artifacts()
    print(f"{len(arts)} artifacts", file=sys.stderr)
    for a in arts:
        fu = a["friendlyUrl"]
        detail = g.artifact(fu)
        n = sum(s["itemCount"] for s in detail.get("rTagSums") or [] if s.get("tagFriendlyUrl") == "illustrated")
        if not n:
            continue
        meta = {t.get("nameInEnglish"): [v.get("value") for v in t.get("values") or []]
                for t in detail.get("artifactTags") or []}
        for it in g.illustrated_items(fu)[: args.per_artifact]:
            item = g.item(fu, it["friendlyUrl"])
            poems = []
            for url in item.poem_links:
                try:
                    p = g.poem(url)
                    poems.append({"url": p.url, "title": p.title, "couplets": [c.misras for c in p.couplets]})
                except Exception as e:  # a link to a removed / renamed poem
                    print(f"  warn {url}: {e}", file=sys.stderr)
            rows.append({
                "id": f"{fu}-{item.item}", "kind": "negareh", "artifact": fu, "item": item.item,
                "image_url": item.image_url, "src_url": item.src_url, "width": item.width, "height": item.height,
                "source_title": a.get("name"), "hand": (meta.get("Hand") or [""])[0],
                "date": (meta.get("Date Statement") or [""])[0],
                "attribution": (meta.get("Attribution") or [""])[0],
                "folio": it.get("nameInEnglish"), "page_tags": item.tags, "poems": poems,
            })
        print(f"{len(rows):>7}  {fu} ({n} illustrated)", file=sys.stderr)
        if args.limit and len(rows) >= args.limit:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("texts", "pages"):
        s = sub.add_parser(name)
        s.add_argument("--cat", nargs="+", required=True, help="ganjoor section urls, e.g. /hafez/ghazal")
        s.add_argument("--limit", type=int, default=None, help="max poems")
    s = sub.add_parser("illustrated")
    s.add_argument("--limit", type=int, default=None, help="stop after this many pages")
    s.add_argument("--per-artifact", type=int, default=None)
    for s in sub.choices.values():
        s.add_argument("--out", required=True)
        s.add_argument("--cache", default=None)
        s.add_argument("--delay", type=float, default=0.35)
    args = ap.parse_args()

    g = Ganjoor(cache_dir=args.cache, delay=args.delay)
    rows = {"texts": cmd_texts, "pages": cmd_pages, "illustrated": cmd_illustrated}[args.cmd](g, args)
    manifest.write(Path(args.out), rows)
    print(f"wrote {len(rows)} records to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
