"""Stage 0 results table: one row per (run, tier) from scored manifests.

    python scripts/stage0_report.py base=outputs/base/eval/manifest.scored.pair.jsonl \
        a250=outputs/pilot_a/ck250/manifest.scored.pair.jsonl [--md docs/stage0/results.md]

Per tier (T1 letters/words, T2 phrases, T3 lines, T0 pseudo-words): n, and for both a LENIENT reading (the better of
the two OCR readers, what ``score.py`` calls ``cer``) and a STRICT one (the worse reader; both must read it):
exact-match share (CER = 0), share with CER < 0.10 (T3: < 0.15), mean CER (capped at 1), plus the invented-text rate
(the lenient reading is > 1.5x the requested length, or has a word that is not in the request). Bar from
docs/stage0/PLAN.md. A lenient number that the strict one doesn't follow means one reader is guessing.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from persian_fusion.text import for_scoring, normalize

BAR = {"T1": "exact >= 80%", "T2": "CER<0.10 >= 70%, exact >= 40%", "T3": "CER<0.15 >= 60%", "T0": "(probe)"}


def invented(text: str, reading: str) -> bool:
    ref, hyp = for_scoring(text), for_scoring(reading)
    if len(hyp) > 1.5 * max(1, len(ref)):
        return True
    want = set(normalize(text).replace("‌", " ").split())
    got = normalize(reading).replace("‌", " ").split()
    return any(w not in want for w in got) and len(got) > len(want)


def table(name: str, path: str, invalid: set[str]) -> list[dict]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [r for r in rows if r.get("prompt_id", r["id"]) not in invalid]
    # PF-reader (strict, no language model) readings, if present next to the generation manifest
    d = Path(path).parent
    pfr, pfr_ins = {}, {}
    for cand in (d / "manifest.pfrl.jsonl", d / "manifest.pfr.jsonl"):
        if cand.exists():
            for r in map(json.loads, open(cand, encoding="utf-8")):
                pfr[r["id"]] = r["pfr_cer"]
                pfr_ins[r["id"]] = len(r["pfr"]) > len(for_scoring(r["text"]))  # reads more letters than asked
            break
    by = defaultdict(list)
    for r in rows:
        by[r.get("style", "-")].append(r)
    out = []
    for tier in sorted(by):
        v = by[tier]
        thr = 0.15 if tier == "T3" else 0.10
        len_ = [min(1.0, r["cer"]) for r in v]
        strict = [min(1.0, max(r["cer_by"].values())) for r in v]
        out.append({
            "run": name, "tier": tier, "n": len(v),
            "exact": sum(c == 0 for c in len_) / len(v), "exact_strict": sum(c == 0 for c in strict) / len(v),
            "under": sum(c < thr for c in len_) / len(v), "under_strict": sum(c < thr for c in strict) / len(v),
            "mean_cer": statistics.mean(len_), "mean_cer_strict": statistics.mean(strict),
            "invented": sum(invented(r["text"], r["ocr"]) for r in v) / len(v), "thr": thr,
            "pfr_exact": (sum(pfr[r["id"]] == 0 for r in v if r["id"] in pfr) / len(v)) if pfr else None,
            "both_exact": (sum(r["cer"] == 0 and pfr.get(r["id"]) == 0 for r in v) / len(v)) if pfr else None,
            "pfr_insert": (sum(pfr_ins.get(r["id"], False) for r in v) / len(v)) if pfr else None,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/manifest.scored.pair.jsonl")
    ap.add_argument("--md", default=None, help="also write the table as Markdown here")
    ap.add_argument("--floor", nargs="*", default=[],
                    help="scored floor manifests (perfect renders): prompts the readers cannot read exactly even "
                    "there, and all single letters, are left out of every row (the metric cannot judge them)")
    args = ap.parse_args()
    invalid: set[str] = set()
    for f in args.floor:
        for r in map(json.loads, open(f, encoding="utf-8")):
            if r["cer"] > 0 or len(r["text"].strip()) == 1:
                invalid.add(r["id"])
    if args.floor:
        print(f"excluded by the render floor: {len(invalid)} prompts {sorted(invalid)}")
    rows = []
    for spec in args.runs:
        name, path = spec.split("=", 1)
        if not Path(path).exists():
            print(f"(missing {path})")
            continue
        rows += table(name, path, invalid)
    hdr = ("| run | tier | n | VLM exact (both VLMs) | PF-reader exact | VLM & PF exact | CER<thr (both VLMs) | "
           "mean CER | invented | PF extra letters | bar |")
    lines = [hdr, "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.0%}"  # noqa: E731
    for r in rows:
        lines.append(f"| {r['run']} | {r['tier']} | {r['n']} | {r['exact']:.0%} ({r['exact_strict']:.0%}) | "
                     f"{f(r['pfr_exact'])} | {f(r['both_exact'])} | {r['under']:.0%} ({r['under_strict']:.0%}) "
                     f"<{r['thr']} | {r['mean_cer']:.3f} | {r['invented']:.0%} | {f(r['pfr_insert'])} | {BAR.get(r['tier'], '')} |")
    print("\n".join(lines))
    if args.md:
        Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
