"""List candidate Persian (ideally poetry) items from open sources for harvest_iiif.py.

    python scripts/discover_ext_real.py chester_beatty
    python scripts/discover_ext_real.py cleveland smithsonian commons openn leiden

Writes ``data/ext_real/<source>/candidates.jsonl`` (one row per item,
fields as documented in harvest_iiif.py, plus ``poetry`` / ``est_pages``)
and ``candidates_summary.json`` (counts). Requests are polite (>= 1 s per
host, generic project User-Agent, backoff on 429/5xx, stop on 403).

Sources and how they are found:
  chester_beatty  IIIF collection "persiancollection" (viewer.cbl.ie), each manifest read
  cleveland       openaccess-api.clevelandart.org keyword queries, CC0 only
  smithsonian     NMAA/FSG metadata dumps on the public S3 bucket (no API key), CC0 media only
  commons         Wikimedia Commons category walk (Nastaliq, Persian calligraphy, ...)
  openn           OPenn <repo>_contents.csv + per-item TEI (language fa/per) -> web JPEGs
  leiden          Leiden Digital Collections search -> IIIF manifests
  loc             loc.gov JSON API (fo=json); currently behind a Cloudflare challenge (403)
  gallica         Gallica SRU; currently behind a Cloudflare challenge (403)
  bsb             no public search API: pass --ids FILE with bsb000xxxxx ids
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest_iiif import Blocked, Polite, Restricted, label_text, parse_manifest, meta_pick  # noqa: E402

# poet -> regex over romanised / Persian names and their best-known works
POETS = {
    "Hafez": r"\bh[aā]fe?[zẓ]|\bhafiz|ḥāfiẓ|حافظ",
    "Saadi": r"\bsa['`’ʿ]?d[iī]\b|gulist[aā]n|golest[aā]n|b[uū]st[aā]n|سعدی|گلستان|بوستان",
    "Ferdowsi": r"firdaws[iī]|firdaus[iī]|ferdows[iī]|sh[aā]hn[aā]m[ae]|shahnameh|فردوسی|شاهنامه",
    "Rumi": r"\br[uū]m[iī]\b|masnav[iī]|mathnaw[iī]|mawl[aā]n[aā]|مثنوی|مولوی|مولانا",
    "Nezami": r"ni[zẓ][aā]m[iī]|nez[aā]m[iī]|khamsa|kham[sṣ]eh|layl[aā] (and|va|u) majn[uū]n|khusraw (and|va|u) sh[iī]r[iī]n|haft paykar|نظامی|خمسه",
    "Jami": r"\bj[aā]m[iī]\b|haft awrang|y[uū]suf (and|va|u) zulaykh[aā]|baharist[aā]n|جامی",
    "Attar": r"['`ʿ]?a[tṭ][tṭ][aā]r\b|man[tṭ]iq al-[tṭ]ayr|عطار",
    "Khayyam": r"khayy[aā]m|خیام",
    "Amir Khosrow": r"am[iī]r khus?r(aw|au|o)|خسرو دهلوی",
    "Anvari": r"anvar[iī]|anwar[iī]",
    "Sanai": r"san[aā]['ʾ]?[iī]\b|hadiqat",
    "Hilali": r"hil[aā]l[iī]",
}
GENERIC_POETRY = r"\bd[iī]w[aā]n\b|\bd[iī]v[aā]n\b|ghazal|rub[aā]['ʿ]?[iī]|quatrain|couplet|verses?\b|poem|poetry|masnav|qasida|qa[sṣ][iī]da|انتخاب|غزل|رباعی|دیوان"


def guess_poet(text: str) -> tuple[str, bool]:
    """Return (poet name or '', looks-like-poetry) from free text (title + description)."""
    t = text or ""
    for poet, rx in POETS.items():
        if re.search(rx, t, re.I):
            return poet, True
    return "", bool(re.search(GENERIC_POETRY, t, re.I))


PERSIAN_RX = r"persian|\biran|safavid|timurid|qajar|nasta.?l[iī]q|farsi|fārsī|فارسی"


def out_dir(root: Path, source: str) -> Path:
    d = root / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def write(root: Path, source: str, rows: list[dict], note: str = "") -> None:
    d = out_dir(root, source)
    with (d / "candidates.jsonl").open("w") as f:
        for r in rows:
            r.setdefault("source", source)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {
        "source": source,
        "items": len(rows),
        "poetry_items": sum(bool(r.get("poetry")) for r in rows),
        "with_poet": sum(bool(r.get("poet")) for r in rows),
        "est_pages": sum(int(r.get("est_pages") or 0) for r in rows),
        "est_pages_poetry": sum(int(r.get("est_pages") or 0) for r in rows if r.get("poetry")),
        "licences": {},
        "note": note,
        "date": time.strftime("%Y-%m-%d"),
    }
    for r in rows:
        k = (r.get("licence") or r.get("rights") or "?")[:60]
        summ["licences"][k] = summ["licences"].get(k, 0) + 1
    (d / "candidates_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "licences"}, ensure_ascii=False))


# --------------------------------------------------------------------------- sources


def chester_beatty(net: Polite, args) -> tuple[list[dict], str]:
    col = net.get("https://viewer.cbl.ie/viewer/api/v1/collections/DC/persiancollection/").json()
    rows = []
    members = [m for m in col.get("members", []) if "Manifest" in str(m.get("@type"))]
    n_restricted = 0
    for i, m in enumerate(members, 1):
        url = m["@id"]
        pid = url.rstrip("/").split("/")[-2]
        try:
            pm = parse_manifest(net.get(url).json())
        except Blocked:
            raise
        except Restricted:
            n_restricted += 1
            continue
        except Exception as e:
            print(f"  {pid}: {e}")
            continue
        md = pm["metadata"]
        text = " ".join([pm["title"], md.get("Description", ""), md.get("Title", "")])
        poet, poetry = guess_poet(text)
        rows.append({
            "item_id": pid, "manifest": url, "title": pm["title"], "poet": poet, "poetry": poetry,
            "work": "", "language": md.get("Language", ""), "script": md.get("Script type", ""),
            "licence": "CC BY 4.0 (Chester Beatty open-access policy per SOURCES.md; manifest only says 'Copyright: Chester Beatty Library')",
            "rights": md.get("Copyright", ""), "attribution": "Chester Beatty Library, Dublin",
            "url": md.get("MD_LINK", ""), "est_pages": len(pm["canvases"]),
        })
        if i % 25 == 0:
            print(f"  {i}/{len(members)}", flush=True)
    return rows, f"IIIF v2 Goobi viewer; {n_restricted} of {len(members)} records 403 'restricted due to access conditions' (skipped); manifest licence is a placeholder ('iiif_license')"


CLEVELAND_Q = ["calligraphy", "Persian verses", "nastaliq", "Shahnama", "Hafiz", "Sa'di", "Jami", "Nizami", "Khamsa", "Divan", "album leaf", "Persian couplets", "manuscript"]


def cleveland(net: Polite, args) -> tuple[list[dict], str]:
    seen, rows = set(), []
    for q in CLEVELAND_Q:
        qs = urlencode({"q": q, "cc0": 1, "has_image": 1, "department": "Islamic Art", "limit": 1000})
        r = net.get("https://openaccess-api.clevelandart.org/api/artworks/?" + qs, accept="application/json")
        for a in r.json().get("data", []):
            if a["id"] in seen or a.get("share_license_status") != "CC0":
                continue
            text = " ".join([a.get("title") or "", " ".join(a.get("culture") or []), a.get("description") or "",
                             " ".join(i.get("inscription") or "" for i in a.get("inscriptions") or [])])
            if not re.search(PERSIAN_RX, text, re.I) or re.search(r"qur.?an|koran", a.get("title") or "", re.I):
                continue
            if a.get("type") not in ("Manuscript", "Calligraphy", "Drawing", "Painting", "Book Binding", None):
                continue
            imgs = a.get("images") or {}
            pr = imgs.get("print") or imgs.get("web") or {}
            if not pr.get("url"):
                continue
            seen.add(a["id"])
            poet, poetry = guess_poet(text)
            rows.append({
                "item_id": f"cma_{a['accession_number']}", "images": [{"url": pr["url"], "canvas_id": a["url"] if a.get("url") else str(a["id"]),
                                                                       "label": a.get("title", "")[:80], "fallbacks": [imgs.get("web", {}).get("url", "")] if imgs.get("web") else []}],
                "title": a.get("title"), "poet": poet, "poetry": poetry, "work": "", "language": "",
                "licence": "CC0", "rights": "CC0 (Cleveland Museum of Art Open Access)",
                "attribution": a.get("tombstone", "")[:300], "url": a.get("url", ""), "est_pages": 1,
                "culture": "; ".join(a.get("culture") or []), "type": a.get("type"),
            })
    return rows, "single images (print derivative ~3400 px), no IIIF"


def smithsonian(net: Polite, args) -> tuple[list[dict], str]:
    root = args.out_root / "smithsonian" / "_meta"
    if not any(root.glob("*/00.txt")):
        for unit in ("nmaa", "fsg"):
            d = root / unit
            d.mkdir(parents=True, exist_ok=True)
            for i in range(256):
                p = d / f"{i:02x}.txt"
                if not p.exists():
                    r = net.get(f"https://smithsonian-open-access.s3-us-west-2.amazonaws.com/metadata/edan/{unit}/{i:02x}.txt")
                    if r.status_code == 200:
                        p.write_bytes(r.content)
    seen, rows = set(), []
    def records():
        # saved api.si.edu responses (DEMO_KEY: 10 req/h, rows<=1000), e.g. q='unit_code:"NMAA" AND (Iran OR Persian OR Safavid OR Timurid)'
        for p in sorted(root.glob("api_*.json")):
            yield from json.loads(p.read_text()).get("rows", [])
        for p in sorted(root.glob("*/*.txt")):
            for line in p.read_text().splitlines():
                if line.strip():
                    yield json.loads(line)

    for rec in records():
        if True:
            c = rec.get("content", {})
            dnr = c.get("descriptiveNonRepeating", {})
            rid = dnr.get("record_ID") or rec.get("id")
            if rid in seen:
                continue
            ft = c.get("freetext", {})
            keep = [x["content"] for k in ("place", "date", "name", "topic", "culture", "physicalDescription", "objectRights") for x in ft.get(k, [])]
            keep += [x["content"] for x in ft.get("notes", []) if x.get("label") in ("Description", "Label", "Inscriptions", "School/Tradition", "Court", "Signatures")]
            place = " ".join(x["content"] for k in ("place", "culture") for x in ft.get(k, [])) + " " + " ".join(x["content"] for x in ft.get("date", []) if x.get("label") == "Period")
            text = rec.get("title", "") + " " + " ".join(keep)
            otype = " ".join(x["content"] for x in ft.get("objectType", []))
            if not (re.search(PERSIAN_RX, place + " " + text, re.I) or guess_poet(rec.get("title", ""))[0]):
                continue
            if not re.search(r"Painting|Manuscript|Calligraph|Album|Drawing", otype, re.I):
                continue
            if not re.search(r"calligraph|nasta.?l[iī]q|manuscript|folio|verses|poem|d[iī]v[aā]n|d[iī]w[aā]n|album|Shahnama|Khamsa|Gulistan|Bustan", text, re.I):
                continue
            media = [m for m in (dnr.get("online_media") or {}).get("media", [])
                     if m.get("type") == "Images" and (m.get("usage") or {}).get("access") == "CC0" and m.get("idsId")]
            if not media:
                continue
            seen.add(rid)
            title = (dnr.get("title") or {}).get("content", rec.get("title", ""))
            poet, poetry = guess_poet(text)
            names = "; ".join(f"{x['label']}: {x['content']}" for x in ft.get("name", []))
            title = re.sub(r"<[^>]+>", "", title)
            rows.append({
                "item_id": safe(rid),
                "images": [{"url": f"https://ids.si.edu/ids/deliveryService?id={m['idsId']}&max={args.max_side}",
                            "canvas_id": m["idsId"], "label": title[:80]} for m in media],
                "title": title, "poet": poet, "poetry": poetry, "work": "", "language": "", "names": names,
                "licence": "CC0", "rights": "CC0 (Smithsonian Open Access, per-media usage=CC0)",
                "attribution": f"National Museum of Asian Art, Smithsonian Institution, {rid}",
                "url": dnr.get("record_link", ""), "est_pages": len(media), "object_type": otype,
            })
    return rows, "from public S3 metadata dump (api.si.edu DEMO_KEY is limited to 10 req/h); images via ids.si.edu deliveryService max=2400"


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s))


COMMONS_ROOTS = ["Nastaliq", "Persian calligraphy", "Calligraphy of Iran", "Shikasta nastaliq script", "Calligraphic works by Mir Emad",
                 "Calligraphy by Mir Ali Heravi", "Divan of Hafez", "Calligraphy by Sultan Ali Mashhadi"]


def commons(net: Polite, args) -> tuple[list[dict], str]:
    api = "https://commons.wikimedia.org/w/api.php"

    def members(cat, typ):
        out, cont = [], {}
        while True:
            p = {"action": "query", "list": "categorymembers", "cmtitle": "Category:" + cat, "cmtype": typ,
                 "cmlimit": 500, "format": "json", "maxlag": 5, **cont}
            d = net.get(api + "?" + urlencode(p))
            if d.status_code != 200:
                print(f"  {cat}: HTTP {d.status_code}")
                return out
            d = d.json()
            out += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
            if "continue" not in d:
                return out
            cont = d["continue"]

    files, seen_cats = {}, set()
    frontier = [(c, 0) for c in COMMONS_ROOTS]
    while frontier:
        cat, depth = frontier.pop(0)
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        for f in members(cat, "file"):
            files.setdefault(f, cat)
        if depth < args.commons_depth:
            for sc in members(cat, "subcat"):
                name = sc.split(":", 1)[1]
                if not re.search(r"font|typeface|sign|logo|stamp|coin|banknote|tile|building|mosque|tomb|inscriptions? (on|in) build|graffiti", name, re.I):
                    frontier.append((name, depth + 1))
    print(f"  {len(files)} files in {len(seen_cats)} categories")
    rows, titles = [], [t for t in files if re.search(r"\.(jpe?g|png|tiff?)$", t, re.I)]
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        d = net.get(api + "?" + urlencode({"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                                           "iiprop": "url|size|extmetadata", "iiurlwidth": args.max_side, "format": "json", "maxlag": 5}))
        for pg in d.json().get("query", {}).get("pages", {}).values():
            ii = (pg.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata", {})
            lic = label_text((em.get("LicenseShortName") or {}).get("value"))
            if not lic or re.search(r"fair use|non-free", lic, re.I):
                continue
            desc = label_text((em.get("ImageDescription") or {}).get("value"))
            text = pg["title"] + " " + desc
            poet, poetry = guess_poet(text)
            w, h = ii.get("width") or 0, ii.get("height") or 0
            if min(w, h) < 500:
                continue
            url = ii.get("thumburl") if max(w, h) > args.max_side else ii.get("url")
            rows.append({
                "item_id": "wc_" + safe(pg["title"].split(":", 1)[1])[:90],
                "images": [{"url": url, "canvas_id": ii.get("descriptionurl", ""), "label": pg["title"], "fallbacks": [ii.get("url")]}],
                "title": pg["title"].split(":", 1)[1], "poet": poet, "poetry": poetry, "work": "", "language": "",
                "licence": lic, "rights": label_text((em.get("UsageTerms") or {}).get("value")) or lic,
                "attribution": label_text((em.get("Artist") or {}).get("value"))[:200] + " / " + label_text((em.get("Credit") or {}).get("value"))[:200],
                "url": ii.get("descriptionurl", ""), "est_pages": 1, "category": files[pg["title"]],
                "description": desc[:400], "orig_size": [w, h],
            })
    return rows, f"category walk depth {args.commons_depth} from {COMMONS_ROOTS}; per-file licence"


def openn(net: Polite, args) -> tuple[list[dict], str]:
    """OPenn: LJS / Penn Ms. Codex (0001 Penn Libraries) + Lewis O (0023 FLP?): TEI language check."""
    base = "https://openn.library.upenn.edu"
    rows = []
    for repo in args.openn_repos.split(","):
        r = net.get(f"{base}/Data/{repo}_contents.csv")
        rd = csv.DictReader(io.StringIO(r.text))
        docs = [d for d in rd if (d.get("metadata_type") or "").upper() == "TEI"]
        cand = [d for d in docs if re.search(r"persian|d[iī]v[aā]n|shāhnāmah|sh[aā]hn[aā]m|ḥāfiẓ|sa['ʻʿ]d[iī]|j[aā]m[iī]|ni[zẓ][aā]m|kh[aā]msah|gulist|b[uū]st[aā]n|mas̲navī|masnav|rub[aā]|ghazal|Lewis O|Ms\. Codex|LJS", d.get("title", "") + d.get("path", ""), re.I)]
        print(f"  repo {repo}: {len(docs)} TEI docs; {len(cand)} title-screened")
        for d in cand:
            path = d["path"].strip("/")
            tei_url = f"{base}/Data/{repo}/{path}/data/{path.split('/')[-1]}_TEI.xml"
            try:
                tei = net.get(tei_url).text
            except Blocked:
                raise
            except Exception as e:
                print(f"  {path}: {e}")
                continue
            langs = re.findall(r'<textLang[^>]*mainLang="([^"]+)"', tei)
            if not any(l.startswith(("fa", "per")) for l in langs):
                continue
            title = label_text(re.findall(r"<title[^>]*>([^<]+)</title>", tei)[:1])
            auth = label_text(re.findall(r"<author>(?:<persName[^>]*>)?([^<]+)", tei)[:1])
            lic = "; ".join(set(re.findall(r'<licence target="([^"]+)"', tei)))
            webs = re.findall(r'<graphic url="(web/[^"]+)"', tei)
            labels = re.findall(r'<surface[^>]*n="([^"]+)"', tei)
            folder = f"{base}/Data/{repo}/{path}/data/"
            poet, poetry = guess_poet(title + " " + auth)
            rows.append({
                "item_id": safe(path.split("/")[-1]), "title": title, "poet": poet or auth, "poetry": poetry, "work": title,
                "language": ",".join(langs), "licence": lic or "see TEI", "rights": lic,
                "attribution": "University of Pennsylvania Libraries (OPenn)", "url": f"{base}/Data/{repo}/html/{path.split('/')[-1]}.html",
                "images": [{"url": folder + w, "canvas_id": w, "label": labels[k] if k < len(labels) else ""} for k, w in enumerate(webs)],
                "est_pages": len(webs),
            })
    return rows, "OPenn file tree; 'web' JPEG derivatives (~1800 px long side), TIFF masters not used"


def leiden(net: Polite, args) -> tuple[list[dict], str]:
    base = "https://digitalcollections.universiteitleiden.nl"
    ids = set()
    for q in args.leiden_queries.split(","):
        for page in range(0, 40):
            r = net.get(f"{base}/search/{q}?page={page}")
            found = set(re.findall(r'href="/view/item:(\d+)', r.text))
            if not found - ids:
                break
            ids |= found
    rows = []
    for iid in sorted(ids):
        url = f"{base}/iiif_manifest/item:{iid}/manifest"
        try:
            pm = parse_manifest(net.get(url).json())
        except Blocked:
            raise
        except Exception as e:
            print(f"  item:{iid}: {e}")
            continue
        md = pm["metadata"]
        lang = meta_pick(md, "language")
        text = pm["title"] + " " + " ".join(md.values())
        if not re.search(r"persian|per\b|fas\b|فارسی", lang + " " + pm["title"], re.I):
            continue
        poet, poetry = guess_poet(text)
        rows.append({"item_id": f"leiden_{iid}", "manifest": url, "title": pm["title"], "poet": poet, "poetry": poetry,
                     "language": lang, "licence": pm["rights"] or meta_pick(md, "rights", "licen", "copyright"),
                     "rights": pm["rights"], "attribution": pm["attribution"], "url": f"{base}/view/item:{iid}",
                     "est_pages": len(pm["canvases"])})
    return rows, "Islandora search pages -> IIIF manifests"


def loc(net: Polite, args) -> tuple[list[dict], str]:
    rows = []
    for coll in ("selections-of-arabic-persian-and-ottoman-calligraphy", "persian-language-rare-materials"):
        page = 1
        while True:
            r = net.get(f"https://www.loc.gov/collections/{coll}/?fo=json&c=100&sp={page}", accept="application/json")
            d = r.json()
            for it in d.get("results", []):
                langs = " ".join(it.get("language") or [])
                if coll.startswith("selections") and "persian" not in langs.lower():
                    continue
                text = it.get("title", "") + " " + " ".join(it.get("description") or [])
                poet, poetry = guess_poet(text)
                iid = it.get("id", "").rstrip("/").split("/")[-1]
                rows.append({"item_id": f"loc_{iid}", "manifest": it["id"].rstrip("/") + "/manifest.json", "title": it.get("title"),
                             "poet": poet, "poetry": poetry, "language": langs, "licence": "; ".join(it.get("rights") or [])[:200] or "no known restrictions (LoC)",
                             "rights": "", "attribution": "Library of Congress", "url": it.get("id"), "collection": coll, "est_pages": 0})
            if not (d.get("pagination") or {}).get("next"):
                break
            page += 1
            time.sleep(3)
    return rows, "loc.gov JSON API"


def gallica(net: Polite, args) -> tuple[list[dict], str]:
    q = 'gallica all "persan" and dc.type all "manuscrit" and (dc.title all "divan" or dc.title all "hafiz")'
    net.get("https://gallica.bnf.fr/SRU", accept="application/xml")  # raises Blocked on the Cloudflare 403
    return [], q


def bsb(net: Polite, args) -> tuple[list[dict], str]:
    if not args.ids:
        raise SystemExit("bsb: pass --ids FILE (one bsb000xxxxx id per line); MDZ has no public search API")
    rows = []
    for iid in Path(args.ids).read_text().split():
        url = f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{iid}/manifest"
        pm = parse_manifest(net.get(url).json())
        md = pm["metadata"]
        poet, poetry = guess_poet(pm["title"] + " " + " ".join(md.values()))
        rows.append({"item_id": iid, "manifest": url, "title": pm["title"], "poet": poet, "poetry": poetry,
                     "language": meta_pick(md, "language"), "licence": pm["rights"], "rights": pm["rights"],
                     "attribution": pm["attribution"], "est_pages": len(pm["canvases"])})
    return rows, "manifests from an id list"


SOURCES = {f.__name__: f for f in (chester_beatty, cleveland, smithsonian, commons, openn, leiden, loc, gallica, bsb)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", choices=sorted(SOURCES))
    ap.add_argument("--out-root", type=Path, default=Path("data") / "ext_real")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--commons-depth", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=90, help="per-request read timeout (OPenn is slow: use 600)")
    ap.add_argument("--openn-repos", default="0001")
    ap.add_argument("--leiden-queries", default="persian")
    ap.add_argument("--ids", help="bsb: file with bsb ids")
    args = ap.parse_args(argv)
    for s in args.sources:
        print(f"== {s}", flush=True)
        net = Polite(delay=args.delay, timeout=args.timeout)
        try:
            rows, note = SOURCES[s](net, args)
        except Blocked as e:
            print(f"  BLOCKED: {e}; not working around it")
            write(args.out_root, s, [], note=f"BLOCKED: {e}")
            continue
        except Exception as e:  # e.g. Leiden search resets the connection
            print(f"  FAILED: {type(e).__name__}: {e}")
            write(args.out_root, s, [], note=f"FAILED: {type(e).__name__}: {str(e)[:200]}")
            continue
        write(args.out_root, s, rows, note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
