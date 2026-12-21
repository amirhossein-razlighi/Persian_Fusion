"""Download the images of a URL manifest (e.g. from build_ganjoor.py).

    python scripts/download_images.py data/ganjoor/illustrated.jsonl --out data/ganjoor/images

Writes ``<out>/manifest.jsonl`` with an ``image`` key (path relative to
``out``) on each record that downloaded. It resumes: existing files are kept.
It falls back from ``image_url`` to ``image_url_norm`` and then ``src_url``.
Requires internet access. It's polite by default:
2 workers.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from persian_fusion import manifest
from persian_fusion.ganjoor import USER_AGENT


def fetch(urls: list[str], dest: Path) -> str | None:
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    for url in urls:
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return url
        except OSError:
            time.sleep(1)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows = list(manifest.read(args.manifest))[: args.limit]

    def job(r: dict):
        rel = f"img/{r['id']}.jpg"
        got = fetch([r.get("image_url"), r.get("image_url_norm"), r.get("src_url")], out / rel)
        return r, rel, got

    ok, failed = [], 0
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (r, rel, got) in enumerate(ex.map(job, rows), 1):
            if got:
                ok.append({**r, "image": rel})
            else:
                failed += 1
                print(f"FAIL {r['id']}", file=sys.stderr)
            if i % 100 == 0:
                print(f"{i}/{len(rows)}", file=sys.stderr)
    manifest.write(out / "manifest.jsonl", ok)
    print(f"{len(ok)} ok, {failed} failed -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
