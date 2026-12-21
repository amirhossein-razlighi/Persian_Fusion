"""Sample an evaluation text set from a Ganjoor texts manifest, with controls.

    python scripts/make_eval_texts.py data/ganjoor/texts.jsonl --n 100 --out data/eval_texts.jsonl

For each sampled couplet it writes two records:

* ``kind="real"``: the couplet as written.
* ``kind="shuffled"``: the same words, shuffled within each misra. That's still
  real Persian words in the same letters and length, but no reader can
  complete it from memory.

If OCR CER on ``real`` renders or generations is much lower than on
``shuffled``, the reader is completing verses from memory, and CER is
underestimating errors. The famous seed verses (``data/seed_texts.jsonl``)
can be added as a third group with ``--famous``.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

from persian_fusion import manifest
from persian_fusion.fonts import REPO_ROOT
from persian_fusion.text import normalize


def shuffle_words(text: str, rng: random.Random) -> str:
    out = []
    for line in text.split("\n"):
        words = line.split()
        if len(words) > 1:
            orig = list(words)
            for _ in range(10):  # make sure the order actually changes
                rng.shuffle(words)
                if words != orig:
                    break
        out.append(" ".join(words))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", help="texts.jsonl from build_ganjoor.py texts")
    ap.add_argument("--n", type=int, default=100, help="couplets to sample (balanced across poets)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--famous", action="store_true", help="also add data/seed_texts.jsonl as kind=famous")
    ap.add_argument("--out", default=str(REPO_ROOT / "data/eval_texts.jsonl"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_poet = defaultdict(list)
    for r in manifest.read(args.texts):
        t = normalize(r["text"], keep_diacritics=False)
        if t.count("\n") == 1 and 12 <= len(t) <= 90:  # two misras, typical length
            by_poet[r["poet"]].append({**r, "text": t})
    poets = sorted(by_poet)
    picks = []
    for i in range(args.n):  # round-robin over poets for balance
        pool = by_poet[poets[i % len(poets)]]
        picks.append(pool.pop(rng.randrange(len(pool))))

    rows = []
    for r in picks:
        rows.append({"id": f"real-{r['id']}", "kind": "real", "text": r["text"], "poet": r["poet"],
                     "poem_url": r["poem_url"]})
        rows.append({"id": f"shuf-{r['id']}", "kind": "shuffled", "text": shuffle_words(r["text"], rng),
                     "poet": r["poet"], "poem_url": r["poem_url"]})
    if args.famous:
        for r in manifest.read(REPO_ROOT / "data/seed_texts.jsonl"):
            if "\n" in r["text"]:
                rows.append({"id": f"famous-{r['id']}", "kind": "famous", "text": r["text"], "poet": r["poet"]})
    manifest.write(args.out, rows)
    print(f"wrote {len(rows)} texts ({len(picks)} couplets x real/shuffled"
          f"{' + famous' if args.famous else ''}) from {len(poets)} poets -> {args.out}")


if __name__ == "__main__":
    main()
