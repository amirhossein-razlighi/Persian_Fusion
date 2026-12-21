"""Command line: ``persian-fusion generate`` and ``persian-fusion app``.

    persian-fusion generate -c A "نان تازه" --seeds 6 --out outputs/nan
    persian-fusion generate -c A "کافه بهار" --scene shop_sign --seeds 6
    persian-fusion generate -c B "بیا که ما سپر انداختیم اگر جنگ است" --seeds 8 --paper blue
    persian-fusion generate -c B "چو ماه نو ره نظارگان بیچاره | زند به گوشه‌ی ابرو و در نقاب رود" --seeds 12
    persian-fusion generate -c B --file my_lines.txt --seeds 8      # one text per line ('|' splits a verse)
    persian-fusion app                                               # local web UI (needs the 'app' extra)

Images are saved most-readable first (``rank01_seed5.png`` ...) with ``results.json`` next to them.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from persian_fusion.prompts import INKS, PAPERS_A, PAPERS_B, SCENES, SCRIPTS_B, TYPEFACES


def _slug(text: str, i: int) -> str:
    clean = re.sub(r"[|/\\:*?\"<>]+", " ", text).strip()  # no path separators or shell-hostile characters
    return f"{i:02d}_" + re.sub(r"\s+", "_", clean)[:40]


def cmd_generate(a: argparse.Namespace) -> None:
    from persian_fusion.pipeline import PersianFusion

    texts = list(a.text)
    if a.file:
        texts += [l.strip() for l in open(a.file, encoding="utf-8") if l.strip()]
    if not texts:
        raise SystemExit("give a text, or --file with one text per line")
    pf = PersianFusion(a.checkpoint, weights=a.weights, offload=a.offload)
    opts = ({"paper": a.paper or "aged cream", "script": a.script} if a.checkpoint == "B" else
            {"kind": a.kind, "typeface": a.typeface, "ink": a.ink, "paper": a.paper or "white paper",
             "scene": a.scene})
    out = Path(a.out)
    for i, text in enumerate(texts):
        d = out / _slug(text, i) if len(texts) > 1 else out
        d.mkdir(parents=True, exist_ok=True)
        res = pf.generate(text, seeds=a.seeds, seed=a.seed, strength=a.strength, steps=a.steps,
                          rank=not a.no_rank,
                          progress=lambda k, n: print(f"  [{k}/{n}]", end="\r", flush=True), **opts)
        rows = []
        for k, r in enumerate(res, 1):
            name = f"rank{k:02d}_seed{r.seed}.png" if not a.no_rank else f"seed{r.seed}.png"
            r.image.save(d / name)
            rows.append({"file": name, "seed": r.seed, "reader_cer": r.score, "text": r.text, "prompt": r.prompt,
                         **r.meta})
        (d / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        best = f"best reader score {res[0].score}" if res and res[0].score is not None else ""
        print(f"{text}: {len(res)} images -> {d}  {best}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="persian-fusion", description="Persian text and calligraphy image generation")
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generate", help="generate images for one or more texts")
    g.add_argument("text", nargs="*", help="text(s); for a verse use 'half 1 | half 2'")
    g.add_argument("--file", help="text file, one text per line")
    g.add_argument("-c", "--checkpoint", choices=["A", "B"], default="A",
                   help="A = everyday Persian (paper, signs, scenes); B = calligraphy of Persian poetry")
    g.add_argument("--seeds", type=int, default=6, help="attempts per text (more = better best pick)")
    g.add_argument("--seed", type=int, default=0, help="first seed")
    g.add_argument("--strength", type=float, default=None, help="LoRA strength (default: A 1.0, B 0.5)")
    g.add_argument("--steps", type=int, default=40)
    g.add_argument("--out", default="outputs/persian_fusion")
    g.add_argument("--no-rank", action="store_true", help="skip the reader ranking")
    g.add_argument("--weights", default=None, help="local weights dir (default: download from Hugging Face)")
    g.add_argument("--offload", action="store_true", help="CPU offload for small GPUs (slower)")
    g.add_argument("--paper", default=None, help=f"A: {PAPERS_A}; B: {PAPERS_B}")
    g.add_argument("--kind", default="auto", choices=["auto", "word", "phrase", "line"], help="A only")
    g.add_argument("--typeface", default="modern", choices=list(TYPEFACES), help="A only")
    g.add_argument("--ink", default="black", choices=INKS, help="A only")
    g.add_argument("--scene", default=None, choices=list(SCENES), help="A only: put the text in a scene")
    g.add_argument("--script", default="calligraphy", choices=list(SCRIPTS_B), help="B only: calligraphy (classic manuscript hand) or Shekasteh (weak)")
    g.set_defaults(func=cmd_generate)
    w = sp.add_parser("app", help="start the local web UI")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=7860)
    w.add_argument("--weights", default=None)
    w.add_argument("--share", action="store_true", help="public Gradio link (off by default)")
    w.set_defaults(func=lambda a: __import__("persian_fusion.app", fromlist=["launch"]).launch(
        host=a.host, port=a.port, weights=a.weights, share=a.share))
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
