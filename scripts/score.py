"""OCR every image in a manifest and report character error rate (CER).

    python scripts/score.py outputs/renders/manifest.jsonl --ocr tesseract
    python scripts/score.py M.jsonl --ocr vlm --model-id Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen2.5-VL-7B-Instruct --prompt v3
    python scripts/score.py M.scored.X.jsonl --reuse-ocr          # rescore, no model

With several ``--model-id`` readers, every image is read by each one and the
primary ``cer`` is the best reader's ("can a good reader read it?"). VLM
readers fail differently: Qwen2.5-VL swaps and reverses, Qwen3-VL
hallucinates on scripts it can't read. A reader can't produce the exact
reference by chance, but it *can* complete a famous verse from memory, so
measure that bias with the shuffled controls of ``make_eval_texts.py``.

``cer`` ignores misra order (``text.cer_any_order``); ``cer_ordered`` is
strict. Summaries also show the mean of ``min(cer, 1)``, so one runaway
output doesn't dominate the average.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from persian_fusion import manifest, ocr
from persian_fusion.text import cer, cer_any_order, cer_reading, for_scoring


# Selected (84 clean renders, prompt v3): best-reader CER mean 0.117,
# nastaliq 0.245. That's better than Qwen3-VL-32B alone on nastaliq (0.351) and
# cheaper (32 GB peak, ~1.7 s/img for both).
DEFAULT_READERS = ["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"]


def token_budget(reference: str) -> int:
    """Generous output cap from the reference length: kills repetition loops."""
    return max(48, int(len(for_scoring(reference)) * 1.5) + 24)


def _gpu_peak_gb() -> float | None:
    try:
        import torch

        return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    except ImportError:
        return None


def summarize(rows: list[dict], key: str = "cer", okey: str = "cer_ordered") -> None:
    by_style = defaultdict(list)
    for r in rows:
        by_style[r.get("style", "-")].append(r)
    print(f"\n{'style':<12}{'n':>4}{'mean':>8}{'median':>8}{'capped':>8}{'ordered':>9}")
    for style, v in sorted(by_style.items()) + [("ALL", rows)]:
        c = [r[key] for r in v]
        print(f"{style:<12}{len(v):>4}{statistics.mean(c):>8.3f}{statistics.median(c):>8.3f}"
              f"{statistics.mean(min(x, 1.0) for x in c):>8.3f}{statistics.mean(r[okey] for r in v):>9.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--ocr", default="tesseract", help="tesseract | vlm")
    ap.add_argument("--model-id", nargs="+", default=None,
                    help=f"one or more VLM checkpoints (readers); vlm default: {' '.join(DEFAULT_READERS)}")
    ap.add_argument("--prompt", default="v3", choices=sorted(ocr.PROMPTS), help="VLM OCR prompt version")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--no-budget", action="store_true", help="don't cap output tokens by reference length")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None, help="output file tag (default: derived from readers)")
    ap.add_argument("--reuse-ocr", action="store_true",
                    help="rescore an already-scored manifest from its 'ocr'/'ocr_by' fields (no model)")
    args = ap.parse_args()

    src = Path(args.manifest)
    records = list(manifest.read(src))[: args.limit]

    readers: dict[str, ocr.OCR] = {}
    load_s: dict[str, float] = {}
    if not args.reuse_ocr:
        model_ids = args.model_id or (DEFAULT_READERS if args.ocr in ("vlm", "qwen-vl", "qwen") else [None])
        for mid in model_ids:
            kwargs = {}
            if args.ocr != "tesseract":
                kwargs = {"prompt": args.prompt, "repetition_penalty": args.repetition_penalty}
                if mid:
                    kwargs["model_id"] = mid
            t = time.perf_counter()
            eng = ocr.get(args.ocr, **kwargs)
            load_s[eng.name] = time.perf_counter() - t
            readers[eng.name] = eng
            print(f"loaded {eng.name} in {load_s[eng.name]:.1f}s")

    calls: dict[str, list[float]] = defaultdict(list)
    rows = []
    for r in records:
        if args.reuse_ocr:
            ocr_by = r.get("ocr_by") or {r.get("ocr_engine") or "ocr": r["ocr"]}
        else:
            img = Image.open(src.parent / r["image"])
            budget = None if args.no_budget else token_budget(r["text"])
            ocr_by = {}
            for name, eng in readers.items():
                t = time.perf_counter()
                ocr_by[name] = eng(img, max_new_tokens=budget)
                calls[name].append(time.perf_counter() - t)
        cer_by = {n: round(cer_reading(r["text"], h), 4) for n, h in ocr_by.items()}
        best = min(cer_by, key=cer_by.get)
        rows.append({
            **{k: v for k, v in r.items() if not k.startswith(("cer", "ocr", "best_reader"))},
            "ocr_by": ocr_by, "cer_by": cer_by,
            "cer_ordered_by": {n: round(cer(r["text"], h), 4) for n, h in ocr_by.items()},
            "best_reader": best, "ocr": ocr_by[best], "ocr_engine": best,
            "cer": cer_by[best], "cer_ordered": round(cer(r["text"], ocr_by[best]), 4),
        })
        print(f"{rows[-1]['cer']:.3f}  {r.get('style', '')}/{r['id']}  "
              + "  ".join(f"{n}={c:.3f}" for n, c in cer_by.items()))

    if args.reuse_ocr:
        dest = src.with_name(src.name.replace(".jsonl", ".rescored.jsonl"))
    else:
        tag = args.tag or "+".join(n.replace(":", "-") for n in readers)
        dest = src.with_suffix(f".scored.{tag}.jsonl")
    manifest.write(dest, rows)

    names = list(rows[0]["cer_by"]) if rows else []
    if len(names) > 1:
        for n in names:
            print(f"\n== reader {n}")
            summarize([{**r, "_c": r["cer_by"][n], "_o": r["cer_ordered_by"][n]} for r in rows], "_c", "_o")
        wins = defaultdict(int)
        for r in rows:
            wins[r["best_reader"]] += 1
        print("\nbest-reader wins:", dict(wins))
    print("\n== best reader" if len(names) > 1 else "")
    summarize(rows)
    for n, c in calls.items():
        steady = c[1:] or c
        print(f"TIMING {n} load_s={load_s[n]:.1f} first_s={c[0]:.2f} "
              f"steady_mean_s={statistics.mean(steady):.3f} steady_median_s={statistics.median(steady):.3f}")
    if (peak := _gpu_peak_gb()) is not None:
        print(f"TIMING peak_gpu_gb={peak:.2f}")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
