"""Checkpoint A training mix: large centred renders + reader-filtered self-generated scene images.

    python scripts/make_ckA_mix.py --scenes data/stage0/scene_train/gen --renders data/stage0/train_v2_centered \
        --scene-share 0.3 --out data/stage0/train_ckA_mix

Scene images (D-60k ck6000 + E1 captions, `make_stage0.py scenetrain`) are kept only when BOTH VLM readers read the
requested text exactly (`cer_by` all 0 in `manifest.scored.pair.jsonl`); their caption is the generation prompt.
Renders are sampled so the kept scenes make up `--scene-share` of the mix; words/phrases keep the E1 caption
(`.pf.txt`), lines use the plain caption (`.txt`; the long-line probe showed letter shapes hurt lines).
Writes `img/<name>.png` (symlinks) + `img/<name>.cap.txt` (train with `--caption_ext .cap.txt`), `train.jsonl`, and a
per-template pass-rate table on stdout.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True, help="dir with s*/manifest.scored.pair.jsonl")
    ap.add_argument("--prompts", default=None, help="dir with scene_train_*.pf.jsonl (for template ids)")
    ap.add_argument("--renders", required=True, help="render set with train.jsonl, img/*.png, .txt and .pf.txt")
    ap.add_argument("--scene-share", type=float, default=0.3)
    ap.add_argument("--n-render", type=int, default=None, help="number of renders (overrides the share; needed with --scene-share 0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tmpl = {}
    if args.prompts:
        for f in glob.glob(f"{args.prompts}/scene_train_*.pf.jsonl"):
            for r in map(json.loads, open(f, encoding="utf-8")):
                tmpl[r["id"]] = r["template"]
    kept, seen = [], defaultdict(Counter)
    for f in sorted(glob.glob(f"{args.scenes}/s*/manifest.scored.pair.jsonl")) if args.scene_share > 0 else []:
        d = Path(f).parent
        for r in map(json.loads, open(f, encoding="utf-8")):
            ok = all(v == 0 for v in r["cer_by"].values())
            seen[tmpl.get(r["prompt_id"], -1)][ok] += 1
            if ok:
                kept.append((d / r["image"], r))
    out = Path(args.out); (out / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (img, r) in enumerate(kept):
        name = f"sc{i:05d}"
        dst = out / "img" / f"{name}.png"
        if not dst.exists():
            os.symlink(img.resolve(), dst)
        (out / "img" / f"{name}.cap.txt").write_text(r["prompt"], encoding="utf-8")
        rows.append({"id": name, "image": f"img/{name}.png", "text": r["text"], "kind": "scene",
                     "tier": r.get("style", "SC"), "src": str(img), "caption": r["prompt"]})
    n_scene = len(rows)
    n_render = args.n_render if args.n_render is not None else int(round(n_scene * (1 - args.scene_share) / args.scene_share))
    rr = [json.loads(l) for l in open(Path(args.renders) / "train.jsonl", encoding="utf-8")]
    pick = random.Random(args.seed).sample(rr, min(n_render, len(rr)))
    for r in pick:
        src = Path(args.renders) / r["image"]
        name = f"rd{Path(r['image']).stem}"
        dst = out / "img" / f"{name}.png"
        if not dst.exists():
            os.symlink(src.resolve(), dst)
        cap = src.with_suffix(".txt" if r["tier"] == "line" else ".pf.txt").read_text(encoding="utf-8")
        (out / "img" / f"{name}.cap.txt").write_text(cap, encoding="utf-8")
        rows.append({"id": name, "image": f"img/{name}.png", "text": r["text"], "kind": "render", "tier": r["tier"],
                     "src": str(src), "caption": cap})
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tot = sum(sum(c.values()) for c in seen.values())
    print(f"scenes kept {n_scene}/{tot} ({n_scene / max(1, tot):.0%}); renders {len(pick)}; mix {len(rows)} -> {out}")
    print("pass rate per template (both readers exact):")
    for t in sorted(seen):
        c = seen[t]; n = c[True] + c[False]
        print(f"  template {t:2d}: {c[True]:3d}/{n:3d} ({c[True] / max(1, n):.0%})")
    print("render tiers:", dict(Counter(r["tier"] for r in rows if r["kind"] == "render")))


if __name__ == "__main__":
    main()
