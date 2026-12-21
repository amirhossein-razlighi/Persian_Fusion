"""Polite harvester for page images of external Persian manuscripts / calligraphy.

Input is a list of items: IIIF manifests (Presentation v2 or v3) or plain
image-URL items (OPenn, Cleveland, Smithsonian, Commons). Usually it is the
``candidates.jsonl`` written by ``scripts/discover_ext_real.py``:

    python scripts/harvest_iiif.py --source chester_beatty \
        --candidates data/ext_real/chester_beatty/candidates.jsonl --max-items 2

or ad hoc manifests:

    python scripts/harvest_iiif.py --source bsb --manifest https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00071146/manifest

Output (``--out-root`` defaults to ``data/ext_real``)::

    <source>/<item_id>/pNNNN.jpg
    <source>/items.jsonl   one row per item (rights/licence/attribution as given)
    <source>/pages.jsonl   one row per downloaded page

Politeness: >= ``--delay`` seconds between requests to the same host
(default 1.0), retries with exponential backoff (honouring Retry-After) on
429/5xx, a generic project User-Agent, and resume (existing files are kept,
already-recorded pages are not duplicated). A 403 stops the run for that host:
we never work around a block.

Candidate row fields (all optional except item_id and manifest|images):
    item_id, manifest, images=[{url, canvas_id?, label?}], title, poet, work,
    language, licence, rights, attribution, url, skip (reason string)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

USER_AGENT = "PersianFusion-research-harvester/0.1"
RESTRICTED_RE = re.compile(
    r"in copyright|all rights reserved|restricted|no reuse|not (be )?reproduc|"
    r"rightsstatements\.org/(vocab|page)/(InC|NoC-CR)",
    re.I,
)
OPEN_RE = re.compile(
    r"public domain|publicdomain|cc0|creativecommons\.org/licenses|no known (copyright )?restrictions|"
    r"rightsstatements\.org/(vocab|page)/NoC-US|CC[ -]BY",
    re.I,
)


# --------------------------------------------------------------------------- pure helpers


def label_text(v) -> str:
    """Flatten a IIIF label/value (v2 string, list, @value dict; v3 language map)."""
    if v is None:
        return ""
    if isinstance(v, str):
        return re.sub(r"<[^>]+>", "", v).strip()
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        parts = [label_text(x) for x in v]
        return "; ".join(p for p in parts if p)
    if isinstance(v, dict):
        if "@value" in v:
            return label_text(v["@value"])
        if "value" in v and "label" not in v:
            return label_text(v["value"])
        # v3 language map: prefer en, then none, then anything
        for k in ("en", "none", "fa", "per"):
            if k in v:
                return label_text(v[k])
        return "; ".join(label_text(x) for x in v.values() if x)
    return str(v)


def manifest_version(m: dict) -> int:
    ctx = m.get("@context", "")
    ctx = " ".join(ctx) if isinstance(ctx, list) else str(ctx)
    if "presentation/3" in ctx or m.get("type") == "Manifest":
        return 3
    return 2


def _service_of(resource: dict) -> tuple[str | None, int]:
    """Return (image service base id, image api version) for a v2/v3 image resource."""
    svc = resource.get("service")
    if isinstance(svc, list):
        svc = svc[0] if svc else None
    if not isinstance(svc, dict):
        return None, 2
    sid = svc.get("@id") or svc.get("id")
    typ = str(svc.get("@type") or svc.get("type") or "")
    ctx = str(svc.get("@context") or "")
    prof = svc.get("profile")
    prof = " ".join(prof) if isinstance(prof, list) and all(isinstance(p, str) for p in prof) else str(prof)
    ver = 3 if ("ImageService3" in typ or "image/3" in ctx or "image/3" in prof) else 2
    return (sid.rstrip("/") if sid else None), ver


def parse_manifest(m: dict) -> dict:
    """Extract item metadata and an ordered canvas list from a v2 or v3 manifest."""
    ver = manifest_version(m)
    meta = {}
    for e in m.get("metadata") or []:
        k, v = label_text(e.get("label")), label_text(e.get("value"))
        if k and v:
            meta[k] = v if k not in meta else meta[k] + "; " + v
    if ver == 3:
        rights = m.get("rights") or ""
        req = label_text((m.get("requiredStatement") or {}).get("value"))
        attribution = req
        canvases_raw = m.get("items") or []
    else:
        rights = label_text(m.get("license"))
        attribution = label_text(m.get("attribution"))
        seqs = m.get("sequences") or []
        canvases_raw = (seqs[0].get("canvases") if seqs else []) or []
    canvases = []
    for c in canvases_raw:
        cid = c.get("@id") or c.get("id")
        res = None
        if ver == 3:
            for page in c.get("items") or []:
                for anno in page.get("items") or []:
                    body = anno.get("body")
                    if isinstance(body, list):
                        body = body[0] if body else None
                    if isinstance(body, dict):
                        if body.get("type") == "Choice":
                            body = (body.get("items") or [None])[0]
                        res = body
                        break
                if res:
                    break
        else:
            imgs = c.get("images") or []
            if imgs:
                res = imgs[0].get("resource")
        if not isinstance(res, dict):
            continue
        sid, sver = _service_of(res)
        canvases.append({
            "canvas_id": cid,
            "label": label_text(c.get("label")),
            "width": c.get("width") or res.get("width"),
            "height": c.get("height") or res.get("height"),
            "service": sid,
            "service_version": sver,
            "resource": res.get("@id") or res.get("id"),
        })
    return {
        "version": ver,
        "id": m.get("@id") or m.get("id"),
        "title": label_text(m.get("label")),
        "metadata": meta,
        "rights": rights if isinstance(rights, str) else label_text(rights),
        "attribution": attribution,
        "canvases": canvases,
    }


def image_urls(canvas: dict, max_side: int = 2400) -> list[str]:
    """Candidate URLs for one canvas, best first: capped IIIF size, then fallbacks.

    The caller downscales locally if a fallback returns a larger image.
    """
    out = []
    sid, ver = canvas.get("service"), canvas.get("service_version", 2)
    if sid:
        out.append(f"{sid}/full/!{max_side},{max_side}/0/default.jpg")
        w, h = canvas.get("width"), canvas.get("height")
        if w and h:
            if max(w, h) <= max_side:
                out.append(f"{sid}/full/{'max' if ver == 3 else 'full'}/0/default.jpg")
            elif w >= h:
                out.append(f"{sid}/full/{max_side},/0/default.jpg")
            else:
                out.append(f"{sid}/full/,{max_side}/0/default.jpg")
        out.append(f"{sid}/full/{'max' if ver == 3 else 'full'}/0/default.jpg")
    if canvas.get("resource") and canvas["resource"] not in out:
        out.append(canvas["resource"])
    seen, uniq = set(), []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def safe_id(s: str, maxlen: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("._")
    return s[:maxlen] or "item"


def rights_ok(*texts: str) -> bool:
    """False if any rights text says restricted / in copyright (and none says open)."""
    joined = " | ".join(t for t in texts if t)
    if not joined:
        return True
    if OPEN_RE.search(joined):
        return True
    return not RESTRICTED_RE.search(joined)


def meta_pick(meta: dict, *keys: str) -> str:
    low = {k.lower(): v for k, v in meta.items()}
    for k in keys:
        for mk, v in low.items():
            if k in mk:
                return v
    return ""


# --------------------------------------------------------------------------- network


class Blocked(RuntimeError):
    """Host-level 403 (WAF / challenge page): stop talking to this host."""


class Restricted(RuntimeError):
    """Item-level 403 with an explicit access-condition message: skip the item only."""


def is_item_restriction(status: int, content_type: str, body: str) -> bool:
    return status == 403 and "json" in (content_type or "") and bool(re.search(r"access condition|restricted", body or "", re.I))


class Polite:
    def __init__(self, delay: float = 1.0, retries: int = 5, timeout: float = 90):
        import requests

        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT + " (+https://github.com/amirhossein-razlighi/Persian_Fusion)"
        self.delay, self.retries, self.timeout = delay, retries, timeout
        self.last: dict[str, float] = {}
        self.blocked: set[str] = set()

    def get(self, url: str, accept: str | None = None):
        host = urlparse(url).netloc
        if host in self.blocked:
            raise Blocked(host)
        backoff = max(self.delay, 2.0)
        for attempt in range(self.retries + 1):
            wait = self.last.get(host, 0) + self.delay - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last[host] = time.time()
            try:
                r = self.s.get(url, timeout=self.timeout, headers={"Accept": accept} if accept else None)
            except Exception as e:  # network error: back off and retry
                if attempt == self.retries:
                    raise
                print(f"  net error {type(e).__name__} {url}; retry in {backoff:.0f}s", flush=True)
                time.sleep(backoff)
                backoff *= 2
                continue
            if is_item_restriction(r.status_code, r.headers.get("Content-Type", ""), r.text[:500]):
                raise Restricted(f"{url}: {r.text[:120]}")
            if r.status_code == 403:
                self.blocked.add(host)
                raise Blocked(f"403 from {host} ({url})")
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.retries:
                    r.raise_for_status()
                ra = r.headers.get("Retry-After")
                pause = float(ra) if ra and ra.isdigit() else backoff
                print(f"  HTTP {r.status_code} {url}; retry in {pause:.0f}s", flush=True)
                time.sleep(min(pause, 600))
                backoff *= 2
                continue
            return r
        raise RuntimeError("unreachable")


def save_image(content: bytes, dest: Path, max_side: int) -> tuple[int, int]:
    from PIL import Image

    im = Image.open(io.BytesIO(content))
    w, h = im.size
    if max(w, h) > max_side * 1.05 or im.format != "JPEG":
        im = im.convert("RGB")
        if max(w, h) > max_side * 1.05:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        tmp = dest.with_suffix(".part")
        im.save(tmp, "JPEG", quality=90)
        tmp.replace(dest)
        return im.size
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return w, h


# --------------------------------------------------------------------------- harvest


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def harvest_item(net: Polite, cand: dict, src_dir: Path, args, done_paths: set, pages_f, budget: dict) -> dict | None:
    item_id = safe_id(cand["item_id"])
    item = {k: cand.get(k, "") for k in ("title", "poet", "work", "language", "licence", "rights", "attribution", "url")}
    item.update(item_id=item_id, source=args.source, manifest=cand.get("manifest", ""))
    if cand.get("manifest"):
        r = net.get(cand["manifest"], accept="application/ld+json, application/json")
        r.raise_for_status()
        pm = parse_manifest(r.json())
        md = pm["metadata"]
        item["title"] = item["title"] or pm["title"]
        item["rights"] = item["rights"] or pm["rights"] or meta_pick(md, "rights", "licen", "copyright", "access condition")
        item["attribution"] = item["attribution"] or pm["attribution"]
        item["language"] = item["language"] or meta_pick(md, "language")
        item["poet"] = item["poet"] or meta_pick(md, "author", "creator")
        item["work"] = item["work"] or meta_pick(md, "uniform title", "work")
        item["manifest_metadata"] = md
        pages = [dict(c, urls=image_urls(c, args.max_side)) for c in pm["canvases"]]
    else:
        pages = [
            {"canvas_id": im.get("canvas_id", im["url"]), "label": im.get("label", ""), "urls": [im["url"]] + im.get("fallbacks", [])}
            for im in cand.get("images", [])
        ]
    item["page_count"] = len(pages)
    if not rights_ok(item.get("rights", ""), item.get("licence", "")):
        item["skipped"] = "restricted rights"
        print(f"  skip {item_id}: rights say restricted: {item['rights'][:100]}")
        return item
    out_dir = src_dir / item_id
    out_dir.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for i, pg in enumerate(pages[: args.max_pages_per_item or None], 1):
        if budget["pages"] <= 0:
            break
        dest = out_dir / f"p{i:04d}.jpg"
        rel = str(dest.relative_to(src_dir))
        if dest.exists() and dest.stat().st_size > 0:
            if rel not in done_paths:
                from PIL import Image

                with Image.open(dest) as im:
                    w, h = im.size
                pages_f.write(json.dumps({"path": rel, "item_id": item_id, "canvas_id": pg["canvas_id"], "label": pg["label"], "image_url": "", "width": w, "height": h}, ensure_ascii=False) + "\n")
                done_paths.add(rel)
            continue
        ok = False
        for u in pg["urls"]:
            try:
                r = net.get(u)
            except (Blocked, Restricted):
                raise
            except Exception as e:
                print(f"  fail {u}: {e}")
                continue
            if r.status_code != 200 or not r.content:
                continue
            try:
                w, h = save_image(r.content, dest, args.max_side)
            except Exception as e:
                print(f"  not an image {u}: {e}")
                continue
            pages_f.write(json.dumps({"path": rel, "item_id": item_id, "canvas_id": pg["canvas_id"], "label": pg["label"], "image_url": u, "width": w, "height": h}, ensure_ascii=False) + "\n")
            pages_f.flush()
            done_paths.add(rel)
            budget["pages"] -= 1
            budget["bytes"] += dest.stat().st_size
            n_new += 1
            ok = True
            break
        if not ok:
            print(f"  page {i} of {item_id}: no URL worked")
    item["pages_downloaded"] = len(list(out_dir.glob("p*.jpg")))
    print(f"  {item_id}: {n_new} new pages ({item['pages_downloaded']}/{len(pages)} on disk)", flush=True)
    return item


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="source name (output subdir)")
    ap.add_argument("--candidates", type=Path, help="candidates.jsonl from discover_ext_real.py")
    ap.add_argument("--manifest", action="append", default=[], help="IIIF manifest URL (repeatable)")
    ap.add_argument("--out-root", type=Path, default=Path("data") / "ext_real")
    ap.add_argument("--max-items", type=int, default=0, help="0 = all")
    ap.add_argument("--max-pages-per-item", type=int, default=0, help="0 = all")
    ap.add_argument("--max-total-pages", type=int, default=0, help="0 = unlimited")
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--delay", type=float, default=1.0, help="min seconds between requests per host")
    ap.add_argument("--poetry-first", action="store_true", help="harvest candidates with poet/work set first")
    ap.add_argument("--only-poetry", action="store_true")
    args = ap.parse_args(argv)

    cands = load_jsonl(args.candidates) if args.candidates else []
    cands += [{"item_id": urlparse(u).path.strip("/").replace("/", "_"), "manifest": u} for u in args.manifest]
    cands = [c for c in cands if not c.get("skip")]
    if args.only_poetry:
        cands = [c for c in cands if c.get("poetry")]
    if args.poetry_first:
        cands.sort(key=lambda c: not c.get("poetry"))
    if args.max_items:
        cands = cands[: args.max_items]
    src_dir = args.out_root / args.source
    src_dir.mkdir(parents=True, exist_ok=True)
    items_p, pages_p = src_dir / "items.jsonl", src_dir / "pages.jsonl"
    items = {r["item_id"]: r for r in load_jsonl(items_p)}
    done_paths = {r["path"] for r in load_jsonl(pages_p)}
    net = Polite(delay=args.delay)
    budget = {"pages": args.max_total_pages or 10**12, "bytes": 0}
    t0 = time.time()
    with pages_p.open("a") as pages_f:
        for k, cand in enumerate(cands, 1):
            if budget["pages"] <= 0:
                break
            print(f"[{k}/{len(cands)}] {cand['item_id']}  {str(cand.get('title', ''))[:70]}", flush=True)
            try:
                item = harvest_item(net, cand, src_dir, args, done_paths, pages_f, budget)
            except Blocked as e:
                print(f"BLOCKED: {e} -- stopping (not working around it)")
                break
            except Restricted as e:
                print(f"  skip (access restricted): {e}")
                items[safe_id(cand["item_id"])] = {"item_id": safe_id(cand["item_id"]), "source": args.source, "manifest": cand.get("manifest", ""), "skipped": "access restricted (403 JSON)"}
                continue
            except Exception as e:
                print(f"  ERROR {cand['item_id']}: {type(e).__name__}: {e}")
                continue
            if item:
                items[item["item_id"]] = item
                items_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items.values()))
    print(f"done: {len(items)} items recorded, {budget['bytes'] / 1e6:.1f} MB new, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
