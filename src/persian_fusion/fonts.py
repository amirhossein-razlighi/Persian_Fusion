"""Font registry: calligraphic style -> font files that can render it.

Fonts are looked up, in order, in the repo's
``fonts/`` directory (filled by ``scripts/fetch_fonts.py``), and system
font folders. Only openly licensed (SIL OFL) fonts are fetched, so
every rendering can be redistributed with the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FontSpec:
    style: str  # e.g. "nastaliq", "naskh"
    filename: str  # file name to search for
    index: int = 0  # face index inside a .ttc collection
    source: str = ""  # download URL (OFL fonts) or "" for system-only fonts
    license: str = "OFL-1.1"
    # Drop Apple AAT tables (morx/feat/prop) after download. HarfBuzz prefers a
    # morx table over GSUB, and some web builds ship a broken one (no joining).
    strip_aat: bool = False


_GF = "https://raw.githubusercontent.com/google/fonts/main/ofl"

# The first available spec of a style is its default.
FONTS: dict[str, list[FontSpec]] = {
    "nastaliq": [
        # Persian Nastaliq (SCICT / Hossein Zahedi; web-optimized build). Unlike
        # Noto Nastaliq Urdu it uses Persian letter forms (e.g. ه, not ہ).
        FontSpec(
            "nastaliq", "IranNastaliq-Web.ttf",
            source="https://raw.githubusercontent.com/font-store/font-IranNastaliq/master/WebFonts/IranNastaliq-Web.ttf",
            strip_aat=True,
        ),
        FontSpec("nastaliq", "NotoNastaliqUrdu[wght].ttf", source=f"{_GF}/notonastaliqurdu/NotoNastaliqUrdu%5Bwght%5D.ttf"),
        FontSpec("nastaliq", "NotoNastaliq.ttc", license="system (macOS)"),
    ],
    "naskh": [
        FontSpec("naskh", "Amiri-Regular.ttf", source=f"{_GF}/amiri/Amiri-Regular.ttf"),
        FontSpec("naskh", "NotoNaskhArabic[wght].ttf", source=f"{_GF}/notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf"),
        FontSpec("naskh", "DecoTypeNaskh.ttc", license="system (macOS)"),
    ],
    # No openly licensed Thuluth font with full Persian coverage is known yet
    # (Apple's Diwan Thuluth / Diwan Kufi lack پ چ ژ ک گ ی), so Thuluth and
    # architectural Kufic come from the real-artwork dataset, not renders.
    "ruqaa": [
        FontSpec("ruqaa", "ArefRuqaa-Regular.ttf", source=f"{_GF}/arefruqaa/ArefRuqaa-Regular.ttf"),
    ],
    "kufi": [
        FontSpec("kufi", "ReemKufi[wght].ttf", source=f"{_GF}/reemkufi/ReemKufi%5Bwght%5D.ttf"),
    ],
    "modern": [
        FontSpec("modern", "Vazirmatn[wght].ttf", source=f"{_GF}/vazirmatn/Vazirmatn%5Bwght%5D.ttf"),
        FontSpec("modern", "Vazirmatn-Regular.ttf", license="OFL-1.1 (user-installed)"),
    ],
    "display": [
        FontSpec("display", "Lalezar-Regular.ttf", source=f"{_GF}/lalezar/Lalezar-Regular.ttf"),
    ],
}


def search_dirs() -> list[Path]:
    dirs = [
        REPO_ROOT / "fonts",
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        Path.home() / "Library/Fonts",
        Path("/usr/share/fonts"),
        Path.home() / ".local/share/fonts",
    ]
    return dirs


def find(spec: FontSpec) -> Path | None:
    for d in search_dirs():
        p = d / spec.filename
        if p.is_file():
            return p
    return None


@dataclass(frozen=True)
class ResolvedFont:
    spec: FontSpec
    path: Path

    @property
    def index(self) -> int:
        return self.spec.index


def resolve(style: str) -> ResolvedFont:
    """Return the first installed font for ``style`` or raise with a fix hint."""
    if style not in FONTS:
        raise KeyError(f"unknown style {style!r}; known: {sorted(FONTS)}")
    for spec in FONTS[style]:
        path = find(spec)
        if path is not None:
            return ResolvedFont(spec, path)
    raise FileNotFoundError(
        f"no font installed for style {style!r}; run `uv run python scripts/fetch_fonts.py`"
    )


def available_styles() -> list[str]:
    out = []
    for style in FONTS:
        try:
            resolve(style)
            out.append(style)
        except FileNotFoundError:
            pass
    return out
