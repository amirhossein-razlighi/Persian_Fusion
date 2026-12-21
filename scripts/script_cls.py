"""Script classifier (Nastaliq / other script / no text): ConvNeXt-T from ImageNet, fine-tuned.

Replaces the VLM script check, which could not tell scripts apart (2026-12-01: Qwen3-VL-8B said
Nastaliq for 198/200 control renders). Three steps:

    python scripts/script_cls.py build --out data/script_cls      # crops + manifests (CPU)
    python scripts/script_cls.py train --data data/script_cls --out ckpt/script_cls
    python scripts/script_cls.py predict --ckpt ckpt/script_cls/best.pt M1.jsonl [M2.jsonl ...]

build
  * synth composites (synth_v1/train.jsonl): label from the font style (nastaliq -> nastaliq, every other
    style -> other); whole images.
  * held-out fonts for validation: composites rendered with NotoNastaliqUrdu / NotoNaskhArabic
    (``--val-synth``; synth_v1 only uses IranNastaliq / Amiri).
  * real pages (Ganjoor, Stage 4 artifact kinds): handwritten artifacts labelled per manuscript
    (``--other-mss``: Naskh codices; the rest Nastaliq); typeset artifacts are "other" (printed Naskh type).
    Random square crops, kept only if they look like ink on paper (``_crop_kind``: dark-pixel fraction 3-30 %,
    under 8 % strongly coloured pixels, so paintings and illuminated margins are skipped). Whole artifacts are
    held out for validation (``--val-arts``).
  * no text: text-free backgrounds (bg manifests with cer == 0) and blank crops.
train
  ConvNeXt-T (torchvision, IMAGENET1K_V1), 512 px, AdamW, label smoothing, class-balanced sampling; heavy
  augmentation (random resized crop, colour jitter, blur, JPEG, small rotation); no horizontal flip (a mirrored
  script is not the same script). Keeps the epoch with the best validation balanced accuracy.
predict
  Whole image resized to 512 (as synth composites are seen in training). Writes ``*.scriptcls.jsonl``
  with ``script_cls`` and the three probabilities.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["nastaliq", "other", "notext"]
SIZE = 512


def _crop_kind(crop: Image.Image) -> str:
    """'text' (ink on paper), 'blank' (paper or painting, no writing) or 'mixed' (skip).

    Ink is dark and nearly colourless; paint is coloured. Thresholds were set by eye on 16 page crops
    (2026-12-01): painting-dominated crops had 0.13-0.24 strongly coloured pixels, clean text 0.002-0.05.
    """
    g = np.asarray(crop.convert("L"), np.float32) / 255.0
    dark = (g < 0.6 * np.median(g)).mean()
    hsv = np.asarray(crop.convert("HSV"), np.float32) / 255.0
    colored = ((hsv[..., 1] > 0.45) & (hsv[..., 2] > 0.25)).mean()
    if 0.03 <= dark <= 0.30 and colored < 0.08:
        return "text"
    if dark < 0.012 or colored > 0.30:
        return "blank"
    return "mixed"


def _page_crops(path: Path, n: int, rng: random.Random, text: bool) -> list[Image.Image]:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((2400, 2400))
        w, h = im.size
        out, tries = [], 0
        while len(out) < n and tries < 12 * n:
            tries += 1
            s = int(min(w, h) * rng.uniform(0.3, 0.6))
            x, y = rng.randint(int(0.05 * w), max(int(0.05 * w), int(0.95 * w) - s)), \
                rng.randint(int(0.05 * h), max(int(0.05 * h), int(0.95 * h) - s))
            c = im.crop((x, y, x + s, y + s)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            if _crop_kind(c) == ("text" if text else "blank"):
                out.append(c)
        return out


def build(args) -> None:
    rng = random.Random(0)
    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows = []

    def add(img: Image.Image, label: str, split: str, src: str) -> None:
        name = f"img/{len(rows):06d}.jpg"
        img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(out / name, quality=92)
        rows.append({"image": name, "label": label, "split": split, "src": src})

    # synth composites (train) and held-out-font composites (val)
    for mpath, split in ((args.synth, "train"), (args.val_synth, "val")):
        if not mpath:
            continue
        mp = Path(mpath)
        for l in open(mp, encoding="utf-8"):
            r = json.loads(l)
            add(Image.open(mp.parent / r["image"]), "nastaliq" if r["font_style"] == "nastaliq" else "other",
                split, f"synth:{r.get('font', r['font_style'])}")
    # real pages
    kinds = {json.loads(l)["artifact"]: json.loads(l)["kind"] for l in open(args.artifact_kinds)}
    other_mss, val_arts = set(args.other_mss), set(args.val_arts)
    pages: dict[str, list[Path]] = {}
    for m in args.pages:
        mp = Path(m)
        for l in open(mp, encoding="utf-8"):
            r = json.loads(l)
            if kinds.get(r.get("artifact")) in ("handwritten", "typeset"):
                pages.setdefault(r["artifact"], []).append(mp.parent / r["image"])
    for art, ps in sorted(pages.items()):
        label = "other" if kinds[art] == "typeset" or art in other_mss else "nastaliq"
        split = "val" if art in val_arts else "train"
        per = args.pages_per_art_other if label == "other" else args.pages_per_art
        for p in rng.sample(ps, min(per, len(ps))):
            for c in _page_crops(p, args.crops_per_page, rng, text=True):
                add(c, label, split, f"page:{art}")
            for c in _page_crops(p, 1, rng, text=False)[: 1 if rng.random() < 0.25 else 0]:
                add(c, "notext", split, f"blank:{art}")
    # no text: text-free backgrounds
    for m in args.backgrounds:
        mp = Path(m)
        for l in open(mp, encoding="utf-8"):
            r = json.loads(l)
            if r.get("cer", 1) == 0:
                add(Image.open(mp.parent / r["image"]), "notext", "val" if rng.random() < 0.15 else "train",
                    f"bg:{r.get('style')}")
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    c = Counter((r["split"], r["label"]) for r in rows)
    print(f"{len(rows)} crops -> {out}:", dict(sorted(c.items())))


def _tf(train: bool):
    from torchvision.transforms import v2 as T
    import torch
    norm = [T.ToImage(), T.ToDtype(torch.float32, scale=True),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if not train:
        return T.Compose([T.Resize((SIZE, SIZE))] + norm)
    return T.Compose([
        T.RandomResizedCrop(SIZE, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        T.RandomApply([T.RandomRotation(6, fill=255)], p=0.3),
        T.ColorJitter(0.4, 0.4, 0.4, 0.08),
        T.RandomGrayscale(0.15),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.2, 2.0))], p=0.4),
        T.RandomApply([T.JPEG((30, 90))], p=0.4),
    ] + norm)


class _DS:
    def __init__(self, root: Path, rows: list[dict], train: bool):
        self.root, self.rows, self.tf = root, rows, _tf(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(self.root / r["image"]).convert("RGB")), CLASSES.index(r["label"])


def _model(pretrained: bool):
    import torch
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[2] = torch.nn.Linear(m.classifier[2].in_features, len(CLASSES))
    return m


def _balanced_acc(y, p) -> tuple[float, dict]:
    per = {}
    for k, name in enumerate(CLASSES):
        idx = [i for i, t in enumerate(y) if t == k]
        if idx:
            per[name] = sum(p[i] == k for i in idx) / len(idx)
    return sum(per.values()) / max(1, len(per)), per


def train(args) -> None:
    import time
    import torch
    root = Path(args.data)
    rows = [json.loads(l) for l in open(root / "manifest.jsonl")]
    tr, va = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]
    cnt = Counter(r["label"] for r in tr)
    w = torch.tensor([1.0 / cnt[r["label"]] for r in tr])
    dl = torch.utils.data.DataLoader(_DS(root, tr, True), batch_size=args.bs, num_workers=args.workers,
                                     sampler=torch.utils.data.WeightedRandomSampler(w, len(tr), replacement=True),
                                     drop_last=True, persistent_workers=True)
    dv = torch.utils.data.DataLoader(_DS(root, va, False), batch_size=64, num_workers=args.workers)
    model = _model(True).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train {len(tr)} {dict(cnt)} | val {len(va)} {dict(Counter(r['label'] for r in va))}")
    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in dl:
            x, y = x.cuda(non_blocking=True).to(memory_format=torch.channels_last), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        model.eval(); ys, ps, srcs = [], [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y in dv:
                ps += model(x.cuda().to(memory_format=torch.channels_last)).argmax(1).tolist(); ys += y.tolist()
        ba, per = _balanced_acc(ys, ps)
        by_src = Counter(); ok_src = Counter()
        for r, y, p in zip(va, ys, ps):
            k = r["src"].split(":")[0] + ":" + r["label"]; by_src[k] += 1; ok_src[k] += y == p
        print(f"epoch {ep} loss {tot / len(dl):.3f} val bal-acc {ba:.3f} {({k: round(v, 3) for k, v in per.items()})} "
              f"by source {({k: f'{ok_src[k]}/{n}' for k, n in sorted(by_src.items())})} {time.time() - t0:.0f}s", flush=True)
        if ba > best:
            best = ba
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "size": SIZE, "epoch": ep,
                        "val_bal_acc": ba}, out / "best.pt")
    print(f"best val balanced accuracy {best:.3f} -> {out / 'best.pt'}")


def predict(args) -> None:
    import torch
    ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    model = _model(False).cuda(); model.load_state_dict(ck["state_dict"]); model.eval()
    tf = _tf(False)
    for m in args.manifests:
        src = Path(m)
        rows = [json.loads(l) for l in open(src, encoding="utf-8")]
        with torch.no_grad():
            for r in rows:
                x = tf(Image.open(src.parent / r["image"]).convert("RGB"))[None].cuda()
                pr = model(x).float().softmax(1)[0].tolist()
                r["script_cls"] = CLASSES[int(np.argmax(pr))]
                r["script_prob"] = {c: round(p, 3) for c, p in zip(CLASSES, pr)}
        dest = src.with_name(src.name.replace(".jsonl", ".scriptcls.jsonl"))
        dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{dest}: {dict(Counter(r['script_cls'] for r in rows))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--synth", required=True, help="synth train.jsonl (font_style per row)")
    b.add_argument("--val-synth", default=None, help="held-out-font synth train.jsonl")
    b.add_argument("--artifact-kinds", required=True)
    b.add_argument("--pages", nargs="+", required=True, help="page manifests (image, artifact)")
    b.add_argument("--other-mss", nargs="*", default=[], help="handwritten artifacts NOT in Nastaliq")
    b.add_argument("--val-arts", nargs="*", default=[], help="artifacts held out for validation")
    b.add_argument("--backgrounds", nargs="*", default=[], help="scored bg manifests (cer == 0 -> notext)")
    b.add_argument("--pages-per-art", type=int, default=25)
    b.add_argument("--pages-per-art-other", type=int, default=120)
    b.add_argument("--crops-per-page", type=int, default=3)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--workers", type=int, default=7)
    p = sp.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("manifests", nargs="+")
    a = ap.parse_args()
    {"build": build, "train": train, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    main()
