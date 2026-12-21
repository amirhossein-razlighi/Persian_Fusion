"""Client for the Ganjoor API (api.ganjoor.net): poems and the manuscript museum.

Ganjoor (گنجور) holds a curated, corrected corpus of classical Persian poetry,
plus museum.ganjoor.net: about 150k digitized manuscript and print pages, each
tagged with the poems it contains. Together they give real calligraphy and
painting (نگاره) aligned to exact text.

Responses are cached on disk (``~/.cache/persian_fusion/ganjoor``),
and requests are rate-limited. Please keep it polite: this is a community
service run on donations.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

API = "https://api.ganjoor.net/api"
USER_AGENT = "research-client/0.1 (non-commercial)"

# Ganjoor versePosition values
RIGHT, LEFT, CENTER1, CENTER2, SINGLE, PARAGRAPH = 0, 1, 2, 3, 4, -1


@dataclass
class Couplet:
    index: int
    misras: list[str]  # right half first; one entry for single/centered lines

    @property
    def text(self) -> str:
        return "\n".join(self.misras)


@dataclass
class Poem:
    id: int
    url: str  # e.g. /hafez/ghazal/sh1
    title: str  # full title, e.g. "حافظ » غزلیات » غزل شمارهٔ ۱"
    couplets: list[Couplet]
    source: str = ""  # textual edition Ganjoor follows

    @property
    def poet_slug(self) -> str:
        return self.url.strip("/").split("/")[0]


@dataclass
class PageRef:
    """A museum page image linked to a poem."""

    image_url: str  # normal size (~1000 px tall)
    page_url: str  # museum.ganjoor.net item page
    alt_text: str  # manuscript title, calligrapher, date, page number
    is_text_source: bool  # the edition Ganjoor's text was typed from
    artifact: str = ""
    item: str = ""

    @property
    def original_url(self) -> str:
        """Full-resolution image (``orig`` instead of ``norm``/``thumb``)."""
        return self.image_url.replace("/norm/", "/orig/").replace("/thumb/", "/orig/")


@dataclass
class MuseumItem:
    artifact: str
    item: str
    image_url: str  # full-resolution
    src_url: str  # upstream (e.g. LoC / Bodleian IIIF)
    width: int
    height: int
    poem_links: list[str] = field(default_factory=list)  # ganjoor poem urls
    tags: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Ganjoor:
    def __init__(self, cache_dir: str | Path | None = None, delay: float = 0.35, timeout: float = 60):
        root = cache_dir or Path.home() / ".cache/persian_fusion"
        self.cache = Path(root) / "ganjoor"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.delay, self.timeout = delay, timeout
        self._last = 0.0

    # --- transport --------------------------------------------------------
    def get(self, path: str, refresh: bool = False, **params):
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        url = f"{API}{path}" + (f"?{query}" if query else "")
        key = self.cache / f"{hashlib.sha1(url.encode()).hexdigest()}.json"
        if key.exists() and not refresh:
            return json.loads(key.read_text(encoding="utf-8"))
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except (OSError, json.JSONDecodeError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        self._last = time.monotonic()
        key.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    # --- poems ------------------------------------------------------------
    def poets(self) -> list[dict]:
        return self.get("/ganjoor/poets")

    def category(self, url: str) -> dict:
        """A poet or section by url (e.g. ``/hafez/ghazal``), with its poem list."""
        return self.get("/ganjoor/cat", url=url, poems="true", mainSections="false")

    def poem(self, url: str | None = None, *, id: int | None = None) -> Poem:
        flags = dict(
            catInfo="false", catPoems="false", rhymes="false", recitations="false",
            images="false", songs="false", comments="false", verseDetails="true", navigation="false",
        )
        d = self.get(f"/ganjoor/poem/{id}", **flags) if id is not None else self.get("/ganjoor/poem", url=url, **flags)
        return _parse_poem(d)

    def poem_images(self, poem_id: int) -> list[PageRef]:
        refs = []
        for im in self.get(f"/ganjoor/poem/{poem_id}/images") or []:
            page = im.get("targetPageUrl") or ""
            parts = urllib.parse.urlparse(page).path.strip("/").split("/")  # items/<artifact>/<item>
            img = im.get("thumbnailImageUrl") or ""
            refs.append(
                PageRef(
                    image_url=img.replace("/thumb/", "/norm/"),
                    page_url=page,
                    alt_text=im.get("altText") or "",
                    is_text_source=bool(im.get("isTextOriginalSource")),
                    artifact=parts[1] if len(parts) > 2 else "",
                    item=parts[2] if len(parts) > 2 else "",
                )
            )
        return refs

    def search(self, term: str, poet_id: int | None = None, page_size: int = 20) -> list[dict]:
        return self.get("/ganjoor/poems/search", term=term, poetId=poet_id, PageNumber=1, PageSize=page_size)

    # --- museum -----------------------------------------------------------
    def artifacts(self) -> list[dict]:
        out, page = [], 1
        while True:
            batch = self.get("/artifacts", PageNumber=page, PageSize=200)
            out += batch
            if len(batch) < 200:
                return out
            page += 1

    def artifact(self, friendly_url: str) -> dict:
        return self.get(f"/artifacts/{friendly_url}")

    def illustrated_items(self, friendly_url: str) -> list[dict]:
        """Pages of a manuscript tagged as illustrated (دارای نگاره)."""
        d = self.get(f"/artifacts/{friendly_url}/filteritemsbytag/illustrated")
        return d.get("items") or []

    def item(self, artifact: str, item: str) -> MuseumItem:
        d = self.get(f"/artifacts/{artifact}/{item}")["item"]
        return _parse_item(artifact, d)


def _parse_poem(d: dict) -> Poem:
    by_index: dict[int, list[tuple[int, str]]] = {}
    for v in d.get("verses") or []:
        if v.get("versePosition") == PARAGRAPH:
            continue  # prose
        by_index.setdefault(v["coupletIndex"], []).append((v["vOrder"], v["text"]))
    couplets = [
        Couplet(i, [t for _, t in sorted(vs)]) for i, vs in sorted(by_index.items()) if i is not None
    ]
    return Poem(d["id"], d["fullUrl"], d.get("fullTitle") or d.get("title") or "", couplets, d.get("sourceName") or "")


def _parse_item(artifact: str, d: dict) -> MuseumItem:
    img = (d.get("images") or [{}])[0]
    norm = img.get("externalNormalSizeImageUrl") or ""
    tags: dict[str, list[str]] = {}
    links = []
    for t in d.get("tags") or []:
        name = (t.get("rTag") or {}).get("nameInEnglish") or "?"
        tags.setdefault(name, []).append(t.get("value") or "")
        if name == "Ganjoor Link" and t.get("valueSupplement"):
            links.append(urllib.parse.urlparse(t["valueSupplement"]).path.rstrip("/"))
    return MuseumItem(
        artifact=artifact,
        item=d.get("friendlyUrl") or "",
        image_url=norm.replace("/norm/", "/orig/"),
        src_url=img.get("srcUrl") or "",
        width=img.get("imageWidth") or 0,
        height=img.get("imageHeight") or 0,
        poem_links=links,
        tags=tags,
    )
