"""Checkpoint B real data, cleaned: one half-line (misra) per image: rows holding a beyt's two halves are split at the
column gap; each piece is trimmed to its own ink band and placed LARGE on a paper-coloured canvas.

    python scripts/make_real_lines.py --run data/real_lines/run1 --out data/realB_lines

Why (first B run): the 1668 block crops showed page furniture and neighbour rows the caption never mentions, and the
text was small in wide strips, so B learned "a manuscript page" instead of spelling. Here:
  * vertical trim: keep the main ink band of the row (partial rows clipped at the top/bottom edge are cut off);
  * canvas: the row fills ~94% of the width of a 2048x512 (rows wider than 6:1) or 1600x640 canvas, centred, on the
    crop's own paper colour with feathered edges, so nothing is cropped by the trainer's buckets;
  * caption names only what is visible: style, paper colour, the number of half-lines and their exact text.
Skips the low-resolution manuscripts (hafez-ghazvinighani ~34 px lines, hafez-w629).
"""

from __future__ import annotations

import argparse
import colorsys
import glob
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SKIP = {"hafez-ghazvinighani", "hafez-w629"}


def ink_mask(a: np.ndarray) -> np.ndarray:
    """Dark-ink pixels: luminance well below the paper (robust to coloured papers)."""
    lum = a @ np.array([0.299, 0.587, 0.114])
    paper = np.median(lum)
    return lum < paper * 0.55


def trim_rows(a: np.ndarray) -> tuple[int, int]:
    """Rows [y0, y1) of the main ink band; drops partial neighbour rows touching the top/bottom edge."""
    m = ink_mask(a)
    prof = m.mean(1)
    if prof.max() == 0:
        return 0, a.shape[0]
    on = prof > 0.15 * prof.max()
    # contiguous runs of "on" rows, gaps up to 4% of height merged (dots, ascenders)
    gap = max(2, int(0.04 * len(on)))
    runs, s, last = [], None, None
    for y, v in enumerate(on):
        if v:
            if s is None:
                s = y
            elif y - last > gap:
                runs.append((s, last + 1)); s = y
            last = y
    if s is not None:
        runs.append((s, last + 1))
    # main band = the run with most ink; extend over neighbouring runs that don't touch the image edge
    ink = [prof[a0:a1].sum() for a0, a1 in runs]
    k = int(np.argmax(ink)); y0, y1 = runs[k]
    for a0, a1 in runs[:k][::-1]:
        if a0 > 0 and y0 - a1 <= gap * 3:
            y0 = a0
    for a0, a1 in runs[k + 1:]:
        if a1 < len(on) and a0 - y1 <= gap * 3:
            y1 = a1
    pad = int(0.06 * a.shape[0])
    return max(0, y0 - pad), min(a.shape[0], y1 + pad)


def text_cols(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column ink fraction with ruling lines (columns dark over most of the height) zeroed; and the ruling mask."""
    m = ink_mask(a)
    col = m.mean(0)
    rule = col > 0.6
    col = np.where(rule, 0, col)
    return col, rule


def x_extent(col: np.ndarray, lo: int = 0, hi: int | None = None) -> tuple[int, int] | None:
    hi = len(col) if hi is None else hi
    on = np.nonzero(col[lo:hi] > 0.02)[0]
    if len(on) == 0:
        return None
    return lo + int(on[0]), lo + int(on[-1]) + 1


def split_halves(a: np.ndarray) -> list[np.ndarray] | None:
    """Two half-lines side by side -> [right half (first misra), left half]; None if no clear gap."""
    col, _ = text_cols(a)
    ext = x_extent(col)
    if ext is None:
        return None
    x0, x1 = ext
    k = max(3, int(0.03 * (x1 - x0)))
    sm = np.convolve(col, np.ones(k) / k, mode="same")
    m0, m1 = x0 + int(0.3 * (x1 - x0)), x0 + int(0.7 * (x1 - x0))
    cut = m0 + int(np.argmin(sm[m0:m1]))
    if sm[cut] > 0.25 * sm[x0:x1].mean():
        return None
    halves = []
    for lo, hi in ((cut, x1), (x0, cut)):  # RTL: right half first
        e = x_extent(col, lo, hi)
        if e is None or e[1] - e[0] < 0.15 * (x1 - x0):
            return None
        pad = int(0.02 * a.shape[1])
        halves.append(a[:, max(0, e[0] - pad):min(a.shape[1], e[1] + pad)])
    return halves


def paper_name(rgb: np.ndarray) -> str:
    h, l, s = colorsys.rgb_to_hls(*(rgb / 255.0))
    if s < 0.25 or l > 0.9:
        return "aged cream"
    deg = h * 360
    for lo, hi, name in ((0, 20, "pink"), (330, 360, "pink"), (20, 45, "aged cream"), (45, 75, "yellow"),
                         (75, 170, "green"), (170, 260, "blue"), (260, 330, "purple")):
        if lo <= deg < hi:
            return name
    return "aged cream"


class PaperBank:
    """Real blank-paper patches (scripts/make_paper_bank.py), picked by nearest mean colour and tinted to match."""

    def __init__(self, root: str | None):
        self.root = Path(root) if root else None
        self.rows = [json.loads(l) for l in open(self.root / "bank.jsonl")] if root else []
        self.means = np.array([r["mean"] for r in self.rows], np.float32) if self.rows else None

    def canvas(self, paper: np.ndarray, W: int, H: int, rng: np.random.Generator) -> Image.Image:
        if self.means is None:  # flat fallback (what round 2 used; the model learned to copy it)
            bg = np.ones((H, W, 3), np.float32) * paper + rng.normal(0, 3.0, (H, W, 1))
            return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        d = np.abs(self.means - paper).sum(1)
        k = int(rng.choice(np.argsort(d)[:8]))  # one of the 8 closest, for variety
        p = Image.open(self.root / self.rows[k]["patch"]).convert("RGB")
        p = p.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else p
        side = max(W, H)
        a = np.asarray(p.resize((side, side), Image.BICUBIC)).astype(np.float32)
        y0 = int(rng.integers(0, side - H + 1)); x0 = int(rng.integers(0, side - W + 1))
        a = a[y0:y0 + H, x0:x0 + W]
        a = a + (paper - a.reshape(-1, 3).mean(0))  # tint to the crop's own paper colour
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def place(a: np.ndarray, rng: np.random.Generator, bank: "PaperBank | None" = None) -> tuple[Image.Image, str]:
    """a: one half-line (float RGB array), already trimmed in y; cropped to its ink in x, placed large."""
    col, _ = text_cols(a)
    e = x_extent(col)
    if e is not None:
        pad = int(0.03 * a.shape[1])
        a = a[:, max(0, e[0] - pad):min(a.shape[1], e[1] + pad)]
    h, w = a.shape[:2]
    W, H = (2048, 512) if w / h > 6 else (1600, 640)
    s = min(0.92 * W / w, 0.6 * H / h)
    row = Image.fromarray(a.astype(np.uint8)).resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    nm = ~ink_mask(a)
    paper = np.median(a[nm], axis=0) if nm.any() else np.median(a.reshape(-1, 3), 0)
    canvas = (bank or PaperBank(None)).canvas(paper, W, H, rng)
    al = Image.new("L", row.size, 0)
    f = max(4, min(row.size) // 12)
    al.paste(255, (f, f, row.size[0] - f, row.size[1] - f))
    al = al.filter(ImageFilter.GaussianBlur(f / 2))
    canvas.paste(row, ((W - row.size[0]) // 2, (H - row.size[1]) // 2), al)
    return canvas, paper_name(paper)


def pieces(crop: Image.Image, text: str) -> list[tuple[np.ndarray, str]]:
    """(half-line image, its text) pieces of one crop; [] if a two-half row can't be split cleanly."""
    a = np.asarray(crop.convert("RGB")).astype(np.float32)
    y0, y1 = trim_rows(a)
    a = a[y0:y1]
    halves = [t.strip() for t in text.split("\n") if t.strip()]
    if len(halves) == 1:
        return [(a, halves[0])]
    if len(halves) == 2:
        sp = split_halves(a)
        return list(zip(sp, halves)) if sp else []
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+", help="real_lines run dir(s) with pairs_shard*.jsonl and crops/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper-bank", default=None, help="paper bank dir (make_paper_bank.py); flat fill if omitted")
    ap.add_argument("--cap", type=int, default=0, help="max half-lines per manuscript (0 = no cap), random subset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bank = PaperBank(args.paper_bank)
    pairs = []
    for rd in args.run:
        run = Path(rd)
        for f in sorted(glob.glob(str(run / "pairs_shard*.jsonl"))):
            if ".partial." in f:
                continue
            pairs += [{**json.loads(l), "_run": str(run)} for l in open(f, encoding="utf-8")]
    pairs = [q for q in pairs if q["artifact"] not in SKIP]
    if args.cap:  # each pair yields ~1-2 half-lines; cap pairs per manuscript at cap/1.6
        by = {}
        for q in pairs:
            by.setdefault(q["artifact"], []).append(q)
        prng = random.Random(args.seed); pairs = []
        for a, qs in sorted(by.items()):
            prng.shuffle(qs); pairs += qs[: max(1, int(args.cap / 1.6))]
    rows, n_art = [], {}
    i = n_skip = 0
    for p in pairs:
        if args.cap and n_art.get(p["artifact"], 0) >= args.cap:
            continue
        ps = pieces(Image.open(Path(p["_run"]) / p["crop"]), p["text"])
        n_skip += not ps
        for a, t in ps:
            img, paper = place(a, rng, bank)
            cap = (f"A line of Persian calligraphy from an old manuscript. The calligraphy is Nastaliq in black ink on "
                   f"{paper} paper, in a single line. It reads exactly, in Persian, as 1 half-lines: «{t}»")
            name = f"{i:06d}"; i += 1
            img.save(out / "img" / f"{name}.png")
            (out / "img" / f"{name}.txt").write_text(cap, encoding="utf-8")
            rows.append({"id": f"rl-{name}", "image": f"img/{name}.png", "caption": cap, "text": t,
                         "artifact": p["artifact"], "page": p["page"], "src": str(Path(p["_run"]) / p["crop"]),
                         "width": img.width, "height": img.height})
            n_art[p["artifact"]] = n_art.get(p["artifact"], 0) + 1
    print(f"skipped {n_skip} crops (two halves not separable, or 3+ lines)")
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} rows from {len(n_art)} manuscripts -> {out}")


if __name__ == "__main__":
    main()
