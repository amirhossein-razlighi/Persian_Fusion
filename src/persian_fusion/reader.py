"""PF-reader inference: a small character-level Persian reader (CNN + BiLSTM + CTC, no language model).

Used to rank several generated attempts by how readable their text is (``Reader.score``). Two checkpoints:
``reader_print`` (v2: print typefaces, for checkpoint A) and ``reader_calligraphy`` (v4: calligraphy fonts plus
real manuscript lines, for checkpoint B). Training lives in ``scripts/pf_reader.py``.
It is a rough ranker, not a judge: it cannot tell beauty, and on unseen manuscript hands its error is high.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from persian_fusion.text import edit_distance, for_scoring

CHARS = list("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآئءؤأإ")
IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 = CTC blank
H = 64
MAXW = 1024
SPLIT_ALL = True  # read word by word (words read far better than whole lines; spaces do not count)


def label(text: str) -> list[int] | None:
    k = for_scoring(text)
    if not k or any(c not in IDX for c in k):
        return None
    return [IDX[c] for c in k]


def _components(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """8-connected components of a boolean mask (iterative flood fill): labels 1..n and their pixel counts."""
    lab = np.zeros(m.shape, np.int32)
    sizes: list[int] = []
    h, w = m.shape
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]:
            continue
        k = len(sizes) + 1
        stack = [(y0, x0)]; lab[y0, x0] = k; n = 0
        while stack:
            y, x = stack.pop(); n += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = k; stack.append((yy, xx))
        sizes.append(n)
    return lab, sizes


def crop_text(img: Image.Image, margin: float = 0.15) -> Image.Image:
    """Grayscale crop around the pixels that differ from the background, ink made dark.

    The background level is the median of the whole image (text covers a small part; the frame border of a paper
    photo can be dark), and regions touching the frame border are ignored."""
    g = np.asarray(img.convert("L"), np.float32)
    bg = float(np.median(g))
    d = np.abs(g - bg)
    m = d > max(40.0, 0.35 * float(d.max()))
    f = 4
    small = m[: m.shape[0] // f * f, : m.shape[1] // f * f].reshape(m.shape[0] // f, f, m.shape[1] // f, f).any(axis=(1, 3))
    lab, sizes = _components(small)
    lab = np.kron(lab, np.ones((f, f), np.int32))
    lab = np.pad(lab, ((0, m.shape[0] - lab.shape[0]), (0, m.shape[1] - lab.shape[1])))
    if not sizes:
        return Image.fromarray(np.full((H, H), 255, np.uint8))
    sizes = np.array(sizes, np.float64)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    for k in edge:
        sizes[k - 1] = 0
        m[lab == k] = False
    if sizes.max() == 0:
        return Image.fromarray(np.full((H, H), 255, np.uint8))
    big = sizes >= max(30, 0.15 * sizes.max())  # letter bodies; paper stains and specks are far smaller
    ys, xs = np.where(np.isin(lab, np.nonzero(big)[0] + 1))
    if ys.size == 0:  # the big components sit outside the (cropped/padded) label grid: treat as no text
        return Image.fromarray(np.full((H, H), 255, np.uint8))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # dots and small marks inside (or just around) the text box belong to it
    pad = int(0.35 * (y1 - y0))
    ys, xs = np.where(m[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad])
    ys, xs = ys + max(0, y0 - pad), xs + max(0, x0 - pad)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = int(margin * (y1 - y0)) + 2
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(g.shape[0], y1 + pad), min(g.shape[1], x1 + pad)
    c = g[y0:y1, x0:x1]
    if bg < 128:  # light ink on dark ground -> dark ink on light ground
        c = 255 - c
    return Image.fromarray(c.clip(0, 255).astype(np.uint8))


def segments(img: Image.Image) -> list[Image.Image]:
    """Split a crop that would be squeezed (wider than MAXW at height H) at inter-word gaps, in reading order
    (right to left). Gaps = ink-free column runs at least 0.22 x the crop height; cuts pick the gap nearest each
    ~equal share so each piece stays under MAXW."""
    w_at_h = img.width * H / img.height
    if w_at_h <= MAXW * 0.9 and not SPLIT_ALL:
        return [img]
    a = 255 - np.asarray(img, np.float32)
    ink = a.max(axis=0) > 0.35 * a.max()
    gaps, run = [], 0
    for x, v in enumerate(ink):
        run = 0 if v else run + 1
        if run == int(0.22 * img.height):
            gaps.append(x - run // 2)
    if SPLIT_ALL:
        cuts = gaps
    else:
        n = int(math.ceil(w_at_h / (MAXW * 0.8)))
        cuts = sorted({min(gaps, key=lambda g: abs(g - k * img.width / n)) for k in range(1, n)}) if gaps else []
    xs = [0] + cuts + [img.width]
    parts = [img.crop((x0, 0, x1, img.height)) for x0, x1 in zip(xs, xs[1:]) if x1 - x0 > 4]
    return parts[::-1]


def to_tensor(img: Image.Image):
    import torch
    w = max(H // 2, min(MAXW, round(img.width * H / img.height)))
    a = np.asarray(img.resize((w, H), Image.Resampling.BILINEAR), np.float32) / 255.0
    return torch.from_numpy(1.0 - a)[None]  # ink = high

def model():
    import torch.nn as nn

    def blk(i, o, pool):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)] + ([nn.MaxPool2d(pool)] if pool else [])

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(*blk(1, 64, 2), *blk(64, 128, 2), *blk(128, 256, None), *blk(256, 256, (2, 1)),
                                     *blk(256, 384, None), *blk(384, 384, (2, 1)), *blk(384, 384, (4, 1)))
            self.rnn = nn.LSTM(384, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.fc = nn.Linear(512, len(CHARS) + 1)

        def forward(self, x):  # x: B,1,64,W -> B, W/4, C
            f = self.cnn(x).squeeze(2).transpose(1, 2)
            return self.fc(self.rnn(f)[0])

    return CRNN()


def decode(logits) -> list[str]:
    out = []
    for seq in logits.argmax(-1).tolist():
        s, prev = [], 0
        for k in seq:
            if k != prev and k != 0:
                s.append(CHARS[k - 1])
            prev = k
        out.append("".join(s))
    return out



class Reader:
    """Load a PF-reader checkpoint once and score images against the text they should show."""

    def __init__(self, ckpt: str, device: str = "cpu"):
        import torch
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if ck["chars"] != CHARS:
            raise ValueError("reader checkpoint was trained on a different alphabet")
        self.device = device
        self.net = model().to(device).eval()
        self.net.load_state_dict(ck["state"])

    def read(self, img: Image.Image) -> str:
        import torch
        out = ""
        for part in segments(crop_text(img)):
            with torch.no_grad():
                out += decode(self.net(to_tensor(part)[None].to(self.device)))[0]
        return out

    def score(self, img: Image.Image, text: str) -> float:
        """Character error rate of the reading against ``text`` (0 = read exactly; lower is better)."""
        ref = for_scoring(text)
        return edit_distance(ref, self.read(img)) / max(1, len(ref))
