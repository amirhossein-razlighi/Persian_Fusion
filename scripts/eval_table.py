"""CER table across checkpoints: one row per (run, group), mean / median / capped CER.

    python scripts/eval_table.py outputs/lora_pilot_v1 --runs step0 step1000 step2000 \
        --sets bench eval eval1024 [--tag pair] [--md]

Reads ``<root>/<run>/<set>/manifest.scored.<tag>.jsonl`` and groups by ``style``
(bench: family A-D; eval: script). ``capped`` caps each image's CER at 1.0
before averaging, so one hallucinated paragraph cannot dominate the mean.
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from persian_fusion import manifest


def stats(v: list[float]) -> str:
    return f"{statistics.mean(v):.3f} / {statistics.median(v):.3f} / {statistics.mean(min(1.0, x) for x in v):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["bench", "eval", "eval1024"])
    ap.add_argument("--tag", default="pair")
    ap.add_argument("--md", action="store_true", help="markdown table")
    args = ap.parse_args()

    for s in args.sets:
        table: dict[str, dict[str, list[float]]] = {}
        groups: set[str] = set()
        for run in args.runs:
            f = Path(args.root) / run / s / f"manifest.scored.{args.tag}.jsonl"
            if not f.exists():
                continue
            by = defaultdict(list)
            for r in manifest.read(f):
                by[r.get("style", "-")].append(r["cer"])
                by["ALL"].append(r["cer"])
            table[run] = by
            groups |= set(by)
        if not table:
            continue
        order = sorted(g for g in groups if g != "ALL") + ["ALL"]
        print(f"\n### {s}  (mean / median / capped CER; n per group)\n")
        if args.md:
            print("| group | n | " + " | ".join(table) + " |")
            print("|---|---|" + "---|" * len(table))
        for g in order:
            n = max(len(table[r].get(g, [])) for r in table)
            cells = [stats(table[r][g]) if table[r].get(g) else "-" for r in table]
            print(f"| {g} | {n} | " + " | ".join(cells) + " |" if args.md else f"{g:<10}{n:>4}  " + "   ".join(cells))


if __name__ == "__main__":
    main()
