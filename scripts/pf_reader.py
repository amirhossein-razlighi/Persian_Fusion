"""PF-reader: a strict character-level Persian reader for stage-0 evaluation (no language model).

    python scripts/pf_reader.py train --out ckpt/pf_reader --minutes 40
    python scripts/pf_reader.py read --ckpt ckpt/pf_reader/best.pt M.jsonl [M2.jsonl ...]

Why: the VLM readers autocorrect a misdrawn word into the intended one and ignore stray marks (stage 0 log,
2026-12-02: «اگاهب» read as «اگاهی»). This reader is a CNN + BiLSTM + CTC trained only on our HarfBuzz renders,
70 % of them random letter strings, so it has no word prior to fall back on and must report the letters it sees.
Labels are ``text.for_scoring`` keys (no spaces, ZWNJ, diacritics), the same key the CER uses.

``read`` crops the text region (pixels that differ from the border colour), resizes it to 64 px high, decodes
greedily and writes ``<manifest>.pfr.jsonl`` with ``pfr`` (reading) and ``pfr_cer`` per row.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from persian_fusion import fonts, render
from persian_fusion.text import edit_distance, for_scoring

from persian_fusion import reader as _r
from persian_fusion.reader import CHARS, H, IDX, MAXW, crop_text, decode, label, model, to_tensor  # noqa: F401
STYLES = ["modern", "naskh", "display", "kufi", "ruqaa"]




class Synth:
    """On-the-fly training renders with augmentation."""

    def __init__(self, vocab: dict, seed: int, real: list | None = None, real_frac: float = 0.0, max_words: int = 4):
        self.rng = random.Random(seed)
        self.max_words = max_words  # v3: up to 7 random "words" so long lines are in range
        self.real, self.real_frac = real or [], real_frac  # (pre-cropped grayscale array, label) pairs
        self.words = [w for w in vocab["words_train"] if label(w)]
        self.phrases = [p for p in vocab["phrases_train"] if label(p)]
        self.lines = [p for p in vocab.get("lines_train", [])[:50000] if label(p)]
        self.fonts = [fonts.ResolvedFont(s, fonts.find(s)) for st in STYLES for s in fonts.FONTS[st] if fonts.find(s)]
        self.styles = {f.spec.filename: st for st in STYLES for f in self.fonts if f.spec in fonts.FONTS[st]}
        assert self.fonts, f"no installed font for styles {STYLES}"

    def text(self) -> str:
        r = self.rng.random()
        if r < 0.7:  # random letter strings: 1-4 "words" of 1-8 letters
            return " ".join("".join(self.rng.choice(CHARS[:32]) for _ in range(self.rng.randint(1, 8)))
                            for _ in range(self.rng.randint(1, self.max_words)))
        if r < 0.82:
            return self.rng.choice(self.words)
        if r < 0.94 or not self.lines:
            return self.rng.choice(self.phrases)
        return self.rng.choice(self.lines)

    def sample(self):
        rng = self.rng
        if self.real and rng.random() < self.real_frac:
            a, y = rng.choice(self.real)
            im = Image.fromarray(a)
            if rng.random() < 0.4:
                im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
            return to_tensor(self._stretch(im)), y
        while True:
            t = self.text(); y = label(t)
            f = rng.choice(self.fonts)
            if y is None or render.missing_chars(t, f):
                continue
            m = render.render_mask(t, self.styles[f.spec.filename], size=rng.choice([48, 64, 96, 128]), font=f)
            break
        a = m.astype(np.float32) / 255.0
        if rng.random() < 0.5:  # stroke weight
            k = rng.choice([3, 5])
            im = Image.fromarray((a * 255).astype(np.uint8))
            im = im.filter(ImageFilter.MaxFilter(k) if rng.random() < 0.5 else ImageFilter.MinFilter(3))
            a = np.asarray(im, np.float32) / 255.0
        pad = rng.randint(4, 24)
        a = np.pad(a, pad)
        ink, paper = rng.uniform(0, 90), rng.uniform(170, 255)
        g = paper * (1 - a) + ink * a
        g += rng.uniform(0, 12) * np.random.default_rng(rng.randrange(1 << 30)).standard_normal(g.shape)
        im = Image.fromarray(g.clip(0, 255).astype(np.uint8))
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))
        if rng.random() < 0.4:  # mild shear / rotation
            im = im.rotate(rng.uniform(-3, 3), expand=True, fillcolor=int(paper))
        if rng.random() < 0.3:  # downscale-upscale (VAE-like softness)
            s = rng.uniform(0.35, 0.7)
            im = im.resize((max(8, int(im.width * s)), max(8, int(im.height * s)))).resize(im.size)
        return to_tensor(self._stretch(im)), y

    def _stretch(self, im: Image.Image) -> Image.Image:
        """Horizontal stretch: generated letters are wider/narrower than the fonts (doubled-letter artefact)."""
        if self.rng.random() < 0.6:
            im = im.resize((max(8, int(im.width * self.rng.uniform(0.7, 1.6))), im.height))
        return im


def collate(batch):
    import torch
    w = max(x.shape[-1] for x, _ in batch)
    xs = torch.zeros(len(batch), 1, H, w)
    for i, (x, _) in enumerate(batch):
        xs[i, :, :, : x.shape[-1]] = x
    ys = [torch.tensor(y) for _, y in batch]
    return xs, ys, [x.shape[-1] for x, _ in batch]


def _precrop(path: str) -> np.ndarray:
    c = crop_text(Image.open(path))
    return np.asarray(c.resize((max(8, round(c.width * 96 / c.height)), 96), Image.Resampling.BILINEAR))


def train(args) -> None:
    import torch
    from torch.utils.data import DataLoader, IterableDataset

    vocab = json.loads(Path(args.vocab).read_text())

    real = []
    if args.real:
        # real training renders (paper textures, layouts the synth lacks), pre-cropped once; never the G0 check set
        excl = {json.loads(l)["id"] for f in args.exclude for l in open(f, encoding="utf-8")}
        rows, paths = [], []
        for src in map(Path, args.real):  # v3: several real sets (e.g. random layout + centred)
            rs = [r for r in map(json.loads, open(src, encoding="utf-8")) if r["id"] not in excl and label(r["text"])]
            rs = random.Random(0).sample(rs, min(args.real_n, len(rs)))
            rows += rs; paths += [str(src.parent / r["image"]) for r in rs]
        from multiprocessing import Pool
        with Pool(args.workers + 1) as pool:
            crops = pool.map(_precrop, paths, chunksize=32)
        real = [(c, label(r["text"])) for c, r in zip(crops, rows)]
        print(f"real crops ready: {len(real)} (excluded {len(excl)})", flush=True)

    class DS(IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            s = Synth(vocab, seed=args.seed * 1000 + (info.id if info else 0) + int(time.time()) % 1000,
                      real=real, real_frac=args.real_frac, max_words=args.max_words)
            while True:
                yield s.sample()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    net = model().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    dl = DataLoader(DS(), batch_size=args.batch, num_workers=args.workers, collate_fn=collate, prefetch_factor=4)
    vs = Synth(vocab, seed=999, max_words=args.max_words)  # one generator: building one filters ~550k texts (~4 s)
    val = [vs.sample() for _ in range(512)]
    print(f"validation set ready ({len(val)})", flush=True)
    t0, step, best = time.time(), 0, 1e9
    log = open(out / "train_log.jsonl", "a")
    for xs, ys, ws in dl:
        # cosine over wall time (the step rate depends on the node; a step-count guess ended at lr 0 early)
        frac = min(1.0, (time.time() - t0) / (args.minutes * 60))
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        net.train()
        lp = net(xs.to(dev)).log_softmax(-1).transpose(0, 1)  # T,B,C
        tl = torch.tensor([lp.shape[0]] * len(ys))
        il = torch.tensor([max(1, w // 4) for w in ws]).clamp(max=lp.shape[0])
        loss = ctc(lp, torch.cat(ys).to(dev), il, torch.tensor([len(y) for y in ys]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        step += 1
        if step % 500 == 0 or time.time() - t0 > args.minutes * 60:
            net.eval()
            with torch.no_grad():
                errs = n = 0
                for i in range(0, len(val), 64):
                    xb, yb, _ = collate(val[i:i + 64])
                    for hyp, y in zip(decode(net(xb.to(dev))), yb):
                        ref = "".join(CHARS[k - 1] for k in y.tolist())
                        errs += edit_distance(ref, hyp); n += len(ref)
            vcer = errs / n
            rec = {"step": step, "loss": round(loss.item(), 4), "val_cer": round(vcer, 4), "lr": lr,
                   "min": round((time.time() - t0) / 60, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
            if vcer < best:
                best = vcer
                torch.save({"state": net.state_dict(), "chars": CHARS, "step": step, "val_cer": vcer}, out / "best.pt")
            if time.time() - t0 > args.minutes * 60:
                break
    print(f"done: best synthetic val CER {best:.4f}")


def read(args) -> None:
    import torch
    _r.SPLIT_ALL = args.split == "words"
    dev = args.device
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    assert ck["chars"] == CHARS
    net = model().to(dev).eval(); net.load_state_dict(ck["state"])
    for mpath in args.manifests:
        src = Path(mpath)
        rows = [json.loads(l) for l in open(src, encoding="utf-8")]
        for r in rows:
            hyp = ""
            for part in _r.segments(crop_text(Image.open(src.parent / r["image"]))):
                with torch.no_grad():
                    hyp += decode(net(to_tensor(part)[None].to(dev)))[0]
            ref = for_scoring(r["text"])
            r["pfr"] = hyp
            r["pfr_cer"] = round(edit_distance(ref, hyp) / max(1, len(ref)), 4)
        dst = src.with_name(src.name.replace(".jsonl", f".{args.tag}.jsonl"))
        dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        ex = sum(r["pfr_cer"] == 0 for r in rows) / len(rows)
        print(f"{src}: exact {ex:.0%}  mean CER {sum(min(1, r['pfr_cer']) for r in rows) / len(rows):.3f} -> {dst}")


def main() -> None:
    global STYLES
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--vocab", required=True); t.add_argument("--out", required=True)
    t.add_argument("--minutes", type=float, default=40); t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--workers", type=int, default=7)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--device", default="cuda")
    t.add_argument("--real", nargs="*", default=[], help="train.jsonl files of real renders to mix in (exact labels)")
    t.add_argument("--max-words", type=int, default=4, help="max random words per synthetic sample")
    t.add_argument("--real-n", type=int, default=8000); t.add_argument("--real-frac", type=float, default=0.3)
    t.add_argument("--exclude", nargs="*", default=[], help="jsonl files whose ids are never trained on")
    t.add_argument("--styles", nargs="*", default=None,
                   help="font styles for synthetic samples (default: modern naskh display kufi ruqaa; the Nastaliq "
                        "reader for checkpoint B uses nastaliq naskh)")
    r = sp.add_parser("read"); r.add_argument("--ckpt", required=True); r.add_argument("manifests", nargs="+")
    r.add_argument("--device", default="cuda")
    r.add_argument("--split", choices=["words", "long"], default="words",
                   help="read word by word (default) or whole crops (split only if too wide)")
    r.add_argument("--tag", default="pfr", help="output suffix: <manifest>.<tag>.jsonl")
    args = ap.parse_args()
    if getattr(args, "styles", None):
        STYLES = list(args.styles)  # module global, inherited by forked DataLoader workers
    {"train": train, "read": read}[args.cmd](args)


if __name__ == "__main__":
    main()
