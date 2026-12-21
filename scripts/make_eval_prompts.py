"""Held-out eval prompts in the synthetic caption format (for LoRA evaluation).

    python scripts/make_eval_prompts.py data/eval/eval_texts.jsonl --n 50 --out data/eval/eval_prompts.jsonl

Takes the ``kind == "real"`` couplets of ``eval_texts.jsonl`` (poems held out of
``make_synth.py`` training data) and writes ``generate.py`` prompts whose
wording is exactly ``make_synth.caption`` (same scenes, scripts, inks and
layout phrases), so the eval asks for what the LoRA was trained on, but on
unseen verses. Background kind, script and ink follow make_synth's weights
(seeded); the layout is one of the two-line ones (beyt, stack, chalipa), since
each text is a full couplet. ``family`` is the script, so ``score.py`` reports
CER per script (generate.py copies ``family`` into ``style``); ``bg_kind`` is the background.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_synth as ms  # noqa: E402

from persian_fusion import manifest  # noqa: E402
from persian_fusion.text import normalize  # noqa: E402

SIZES = {"plain": (1024, 1024), "marbled": (1024, 1024), "frame": (1024, 1024), "tile": (1152, 768),
         "dark": (768, 1152)}
TWO_LINE = {"beyt": 0.4, "stack": 0.3, "chalipa": 0.3}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_texts")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    real = [r for r in manifest.read(args.eval_texts) if r.get("kind") == "real"]
    real = [r for r in real if normalize(r["text"], keep_diacritics=False).count("\n") == 1]
    picked = rng.sample(real, min(args.n, len(real)))
    kinds = {"plain": 0.3, "marbled": 0.2, "frame": 0.2, "tile": 0.15, "dark": 0.15}
    rows = []
    for r in picked:
        text = normalize(r["text"], keep_diacritics=False)
        kind, script, layout = ms.pick(rng, kinds), ms.pick(rng, ms.STYLE_WEIGHTS), ms.pick(rng, TWO_LINE)
        if kind == "tile" and layout != "beyt":
            layout = "beyt"  # tile panels are wide bands
        ink = rng.choice(ms.KINDS[kind]["inks"])
        w, h = SIZES[kind]
        rows.append({"id": f"ev-{r["id"]}", "family": script, "bg_kind": kind, "layout": layout, "ink": ink,
                     "width": w, "height": h, "text": text, "poem_url": r.get("poem_url"),
                     "prompt": ms.caption(kind, script, ink, layout, text)})
    manifest.write(Path(args.out), rows)
    by = {}
    for x in rows:
        by[x["family"]] = by.get(x["family"], 0) + 1
    print(f"wrote {len(rows)} prompts to {args.out}; scripts {by}")


if __name__ == "__main__":
    main()
