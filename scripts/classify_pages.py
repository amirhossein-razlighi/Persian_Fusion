"""Stage 4: classify manuscript-page scans by kind with a VLM (one closed question per page).

    python scripts/classify_pages.py pages_sample/manifest.jsonl --per-artifact 3 --out page_kinds.jsonl

Kinds: ``handwritten`` (calligraphy by hand, incl. lithographed hand-written editions), ``typeset`` (printed with
movable type / a digital font), ``illustration`` (mostly painting, little text), ``blank`` (empty page,
cover, binding, flyleaf, colour chart or ruler only). ``--per-artifact N`` classifies only N pages per artifact,
spread evenly, which is enough to label an artifact; 0 = every page. Writes one row per classified page
(id, artifact, kind, raw answer) and prints a per-artifact majority table.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from persian_fusion import manifest
from persian_fusion.ocr import VLMOCR

KINDS = ["handwritten", "typeset", "illustration", "blank"]
QUESTION = (
    "Look at this page scan. Answer with exactly one word:\n"
    "handwritten - the text is written by hand (calligraphy or handwriting, including hand-written books that "
    "were printed by lithography);\n"
    "typeset - the text is printed with movable type or a computer font (uniform machine letters);\n"
    "illustration - the page is mostly a painting or picture with little or no text;\n"
    "blank - an empty page, a cover, binding, flyleaf, or only a colour chart or ruler.\n"
    "Answer:"
)


def to_kind(answer: str) -> str:
    a = answer.strip().lower()
    for k in KINDS:
        if re.search(rf"\b{k}", a):
            return k
    if "print" in a or "type" in a:
        return "typeset"
    if "hand" in a or "callig" in a or "manuscript" in a:
        return "handwritten"
    return "blank" if "empty" in a or "cover" in a else "handwritten"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--per-artifact", type=int, default=3)
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--max-side", type=int, default=1280, help="downscale pages so the long side is at most this")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = Path(args.manifest)
    rows = list(manifest.read(src))
    by_art = defaultdict(list)
    for r in rows:
        by_art[r.get("artifact", "-")].append(r)
    todo = []
    for art, rs in sorted(by_art.items()):
        rs = sorted(rs, key=lambda r: r.get("item", r["id"]))
        n = args.per_artifact
        todo += rs if n <= 0 or len(rs) <= n else [rs[round(i * (len(rs) - 1) / (n - 1))] for i in range(n)]
    print(f"{len(rows)} pages, {len(by_art)} artifacts, classifying {len(todo)}")

    vlm = VLMOCR(model_id=args.model_id, prompt=QUESTION, max_new_tokens=6)
    out = []
    for r in todo:
        with Image.open(src.parent / r["image"]) as im:
            im = im.convert("RGB")
            im.thumbnail((args.max_side, args.max_side))
            ans = vlm(im)
        out.append({"id": r["id"], "artifact": r.get("artifact"), "image": r["image"], "kind": to_kind(ans),
                    "answer": ans, "hand": r.get("hand")})
    manifest.write(Path(args.out), out)

    votes = defaultdict(Counter)
    for o in out:
        votes[o["artifact"]][o["kind"]] += 1
    print(f"\n{'artifact':<46}{'majority':<14}votes")
    for art, c in sorted(votes.items()):
        print(f"{art:<46}{c.most_common(1)[0][0]:<14}{dict(c)}")
    print("\nartifacts by majority kind:", dict(Counter(c.most_common(1)[0][0] for c in votes.values())))


if __name__ == "__main__":
    main()
