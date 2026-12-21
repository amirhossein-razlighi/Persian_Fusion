"""Prompt set for the checkpoint-B showcase.

    python scripts/make_showcase_prompts.py --texts data/ganjoor/texts.jsonl --train data/B3/BL/train.jsonl \
        --n-lines 60 --n-verses 30 --out data/stage0/eval/showcase.jsonl

Texts are Ganjoor misras / couplets of several poets that never appear in the training mix. Prompts use the round-3
training caption wording (the only wording B knows), with varied paper colour, script and layout. Each prompt is meant
to be generated with several seeds and ranked by the Nastaliq reader (best-of-N); review the final selection by eye.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from persian_fusion.text import normalize

PAPERS = ["aged cream", "aged cream", "aged cream", "pink", "yellow", "blue", "green"]
SCRIPTS = ["Nastaliq"] * 5 + ["Shekasteh"]
POETS = ["hafez", "saadi", "moulavi", "ferdousi", "nezami", "khayyam"]


def line_prompt(t: str, paper: str, script: str) -> str:
    return (f"A line of Persian calligraphy from an old manuscript. The calligraphy is {script} in black ink on {paper} "
            f"paper, in a single line. It reads exactly, in Persian, as 1 half-lines: «{t}»")


def verse_prompt(a: str, b: str, script: str) -> str:
    return (f"A line of Persian calligraphy from an old manuscript, on aged paper. The calligraphy is {script} in black "
            f"ink, as one verse, its two half-lines side by side. It reads exactly, in Persian, as two half-lines: «{a}» «{b}»")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--train", nargs="+", required=True, help="training jsonl files whose texts must not be reused")
    ap.add_argument("--n-lines", type=int, default=60)
    ap.add_argument("--n-verses", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seen = set()
    for f in args.train:
        for l in open(f, encoding="utf-8"):
            t = json.loads(l).get("text") or ""
            seen |= {h.strip() for h in t.split("\n")}
    by_poet: dict[str, list[list[str]]] = {p: [] for p in POETS}
    for l in open(args.texts, encoding="utf-8"):
        r = json.loads(l)
        if r.get("poet") not in by_poet:
            continue
        h = [x.strip() for x in normalize(r["text"], keep_diacritics=False).split("\n") if x.strip()]
        if len(h) == 2 and all(14 <= len(x) <= 32 for x in h) and not (set(h) & seen) and not re.search(r"[A-Za-z0-9]", "".join(h)):
            by_poet[r["poet"]].append(h)
    rng = random.Random(args.seed)
    rows = []
    for i in range(args.n_lines):
        poet = POETS[i % len(POETS)]
        a, b = rng.choice(by_poet[poet]); t = rng.choice([a, b])
        paper, script = rng.choice(PAPERS), rng.choice(SCRIPTS)
        rows.append({"id": f"sl-{i:03d}", "family": "SL", "tier": "line", "text": t, "poet": poet, "paper": paper,
                     "script": script, "width": 1600, "height": 640, "prompt": line_prompt(t, paper, script)})
    for i in range(args.n_verses):
        poet = POETS[i % len(POETS)]
        a, b = rng.choice(by_poet[poet]); script = rng.choice(SCRIPTS)
        rows.append({"id": f"sv-{i:03d}", "family": "SV", "tier": "verse", "text": f"{a}\n{b}", "poet": poet,
                     "script": script, "width": 1344, "height": 768, "prompt": verse_prompt(a, b, script)})
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(len(rows), "prompts ->", args.out, {p: len(v) for p, v in by_poet.items()})


if __name__ == "__main__":
    main()
