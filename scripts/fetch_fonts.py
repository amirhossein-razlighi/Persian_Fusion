"""Download the openly licensed (SIL OFL) fonts in the registry into ./fonts.

    uv run python scripts/fetch_fonts.py

Each font's OFL licence text is saved next to it.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from persian_fusion.fonts import FONTS, REPO_ROOT


def strip_aat(path: Path) -> None:
    from fontTools.ttLib import TTFont

    font = TTFont(path)
    for tag in ("morx", "mort", "feat", "prop", "kerx"):
        if tag in font:
            del font[tag]
    font.save(path)


def main() -> int:
    out = REPO_ROOT / "fonts"
    out.mkdir(exist_ok=True)
    failed = 0
    for specs in FONTS.values():
        for spec in specs:
            if not spec.source:
                continue
            dest = out / spec.filename
            if dest.exists():
                print(f"ok    {spec.filename}")
                continue
            try:
                urllib.request.urlretrieve(spec.source, dest)
                if spec.strip_aat:
                    strip_aat(dest)
                if "font-store" in spec.source:  # licence at the repo root, named LICENSE
                    lic_url = spec.source.split("/WebFonts/")[0] + "/LICENSE"
                else:  # google/fonts: OFL.txt next to the font
                    lic_url = spec.source.rsplit("/", 1)[0] + "/OFL.txt"
                lic = out / f"{Path(spec.filename).stem}.OFL.txt"
                try:
                    urllib.request.urlretrieve(lic_url, lic)
                except OSError:
                    print(f"warn  no OFL.txt found for {spec.filename}")
                print(f"got   {spec.filename}")
            except OSError as e:
                failed += 1
                print(f"FAIL  {spec.filename}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
