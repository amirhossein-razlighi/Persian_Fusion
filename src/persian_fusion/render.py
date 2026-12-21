"""Correct-by-construction Persian text rendering.

HarfBuzz shapes the text (contextual letter forms, ligatures, Nastaliq's
cascading baseline, mark placement) and FreeType rasterizes the shaped glyphs.
Both come from self-contained wheels, so output is identical on macOS and on
Linux. These renderings are the *correctness* signal: the model
restyles them, and OCR checks that the text survived.

Limitations: lines are shaped as a single right-to-left run, so Latin text or
Western digits inside a line are not bidi-reordered. Persian digits (۰-۹) are
fine. There's no kashida justification yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import freetype
import numpy as np
import uharfbuzz as hb
from PIL import Image

from . import fonts as _fonts
from .text import normalize


@dataclass
class ShapedGlyph:
    gid: int
    cluster: int  # index into the source string
    x: float  # pen position in px (visual order, left to right)
    y: float  # vertical offset in px (positive = up)


@lru_cache(maxsize=32)
def _hb_font(path: str, index: int) -> hb.Font:
    blob = hb.Blob.from_file_path(path)
    return hb.Font(hb.Face(blob, index))


@lru_cache(maxsize=32)
def _ft_face(path: str, index: int) -> freetype.Face:
    return freetype.Face(path, index=index)


def shape(text: str, font: _fonts.ResolvedFont, size: int) -> tuple[list[ShapedGlyph], float]:
    """Shape one line. Returns glyphs in visual order and the total advance in px."""
    hbf = _hb_font(str(font.path), font.index)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.direction = "rtl"
    buf.script = "Arab"
    buf.language = "fa"
    hb.shape(hbf, buf, {"kern": True, "liga": True, "calt": True})
    scale = size / hbf.face.upem
    glyphs, pen = [], 0.0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        glyphs.append(
            ShapedGlyph(info.codepoint, info.cluster, pen + pos.x_offset * scale, pos.y_offset * scale)
        )
        pen += pos.x_advance * scale
    return glyphs, pen


def missing_chars(text: str, font: _fonts.ResolvedFont) -> list[str]:
    """Characters of ``text`` the font can't draw (shaped to .notdef, glyph 0)."""
    text = text.replace("\n", " ")
    glyphs, _ = shape(text, font, 64)
    return sorted({text[g.cluster] for g in glyphs if g.gid == 0 and not text[g.cluster].isspace()})


def _rasterize_line(text: str, font: _fonts.ResolvedFont, size: int) -> tuple[np.ndarray, int]:
    """Render one line to a coverage mask (uint8, 255 = ink). Returns (mask, baseline_row)."""
    glyphs, advance = shape(text, font, size)
    face = _ft_face(str(font.path), font.index)
    face.set_char_size(size * 64)  # 72 dpi: 1 pt == 1 px, matching the HarfBuzz scale
    flags = freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING
    pieces = []
    for g in glyphs:
        face.load_glyph(g.gid, flags)
        bmp = face.glyph.bitmap
        if bmp.width == 0 or bmp.rows == 0:
            continue
        arr = np.array(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.pitch)[:, : bmp.width]
        left = int(round(g.x)) + face.glyph.bitmap_left
        top = int(round(g.y)) + face.glyph.bitmap_top  # height above the baseline
        pieces.append((arr, left, top))
    if not pieces:
        return np.zeros((max(1, size), max(1, int(advance))), np.uint8), size
    x0 = min(0, min(l for _, l, _ in pieces))
    x1 = max(int(np.ceil(advance)), max(l + a.shape[1] for a, l, _ in pieces))
    y_top = max(t for _, _, t in pieces)
    y_bot = min(t - a.shape[0] for a, _, t in pieces)
    mask = np.zeros((y_top - y_bot, x1 - x0), np.uint8)
    for arr, left, top in pieces:
        r, c = y_top - top, left - x0
        region = mask[r : r + arr.shape[0], c : c + arr.shape[1]]
        np.maximum(region, arr, out=region)
    return mask, y_top


def _trim(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return mask
    return mask[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]


def _stack(blocks: list[np.ndarray], gap: int, align: str = "center") -> np.ndarray:
    width = max(b.shape[1] for b in blocks)
    height = sum(b.shape[0] for b in blocks) + gap * (len(blocks) - 1)
    out = np.zeros((height, width), np.uint8)
    y = 0
    for b in blocks:
        x = {"center": (width - b.shape[1]) // 2, "right": width - b.shape[1], "left": 0}[align]
        out[y : y + b.shape[0], x : x + b.shape[1]] = b
        y += b.shape[0] + gap
    return out


def render_mask(
    text: str,
    style: str = "nastaliq",
    *,
    size: int = 128,
    layout: str = "stack",
    line_gap: float = 0.3,
    font: _fonts.ResolvedFont | None = None,
) -> np.ndarray:
    """Render ``text`` to a tight coverage mask.

    ``layout="stack"`` puts each line under the previous one. ``layout="beyt"``
    treats consecutive line pairs as the two halves (مصراع) of a verse and sets
    them side by side, first half on the right, as in classical verse layout.
    """
    font = font or _fonts.resolve(style)
    text = normalize(text)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not lines:
        raise ValueError("empty text")
    masks = [_trim(_rasterize_line(ln, font, size)[0]) for ln in lines]
    gap = int(size * line_gap)
    if layout == "stack":
        return _stack(masks, gap)
    if layout == "beyt":
        col_w = max(m.shape[1] for m in masks)
        rows = []
        for i in range(0, len(masks), 2):
            right = masks[i]
            left = masks[i + 1] if i + 1 < len(masks) else np.zeros((1, 1), np.uint8)
            h = max(right.shape[0], left.shape[0])
            row = np.zeros((h, 2 * col_w + 2 * gap), np.uint8)
            for m, x0 in ((right, col_w + 2 * gap), (left, 0)):
                y, x = (h - m.shape[0]) // 2, x0 + (col_w - m.shape[1]) // 2
                row[y : y + m.shape[0], x : x + m.shape[1]] = m
            rows.append(row)
        return _stack(rows, gap)
    raise ValueError(f"unknown layout {layout!r}")


def fit_to_canvas(
    mask: np.ndarray,
    width: int,
    height: int,
    *,
    margin: float = 0.08,
    ink: tuple[int, int, int] = (0, 0, 0),
    paper: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Scale a mask to fit ``width x height`` (keeping aspect) and composite it."""
    avail_w, avail_h = width * (1 - 2 * margin), height * (1 - 2 * margin)
    s = min(avail_w / mask.shape[1], avail_h / mask.shape[0])
    w, h = max(1, round(mask.shape[1] * s)), max(1, round(mask.shape[0] * s))
    alpha = Image.fromarray(mask).resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), paper)
    canvas.paste(Image.new("RGB", (w, h), ink), ((width - w) // 2, (height - h) // 2), alpha)
    return canvas


def render(
    text: str,
    style: str = "nastaliq",
    *,
    width: int = 1024,
    height: int = 1024,
    layout: str = "stack",
    size: int = 128,
    margin: float = 0.08,
    ink: tuple[int, int, int] = (0, 0, 0),
    paper: tuple[int, int, int] = (255, 255, 255),
    strict: bool = True,
) -> Image.Image:
    """Render ``text`` centred on a ``width x height`` RGB canvas.

    With ``strict=True`` (default) a ``ValueError`` is raised if the font
    lacks any character, so a missing letter never sneaks into training data.
    """
    font = _fonts.resolve(style)
    if strict and (miss := missing_chars(normalize(text), font)):
        raise ValueError(f"font {font.path.name} cannot draw {miss} for style {style!r}")
    mask = render_mask(text, style, size=size, layout=layout, font=font)
    return fit_to_canvas(mask, width, height, margin=margin, ink=ink, paper=paper)


def save(image: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path
